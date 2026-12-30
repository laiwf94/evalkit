"""The console foundation (``evalkit.console``): templates that escape
everything, the pinned htmx file, the security headers, CSRF and origin
checks, sign-in sessions, project pages and HTML errors."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlsplit

import httpx2
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from evalkit import authz, console
from evalkit.api import _declared_routes, create_app
from evalkit.authz import Permission
from evalkit.config import Settings
from evalkit.console import assets
from evalkit.console.security import (
    CONTENT_SECURITY_POLICY,
    CSRF_COOKIE,
    SECURITY_HEADERS,
    csrf_token,
    csrf_valid,
    same_origin,
)
from evalkit.db.models import AuditEntry, Membership, WebSession
from evalkit.db.scoped import ALL_PROJECTS, using
from evalkit.oidc import SESSION_COOKIE
from evalkit.projects import create_project
from tests.fake_anthropic import FakeAnthropic
from tests.fake_oidc import FakeProvider, Person
from tests.test_oidc import ORIGIN, api, browser_sign_in, config

HOSTILE = "<script>alert('x')</script>&\"quoted\""
OPERATOR = "operator-token-0123456789"


@asynccontextmanager
async def loopback(
    sessions: sessionmaker[Session], **env: str
) -> AsyncIterator[httpx2.AsyncClient]:
    """A server without sign-in: on loopback without tokens the browser is the operator."""
    settings = Settings.from_env({"EVALKIT_MAX_ACTIVE_RUNS": "0", **env})
    app = create_app(settings, sessions=sessions, claude=FakeAnthropic().client())
    transport = httpx2.ASGITransport(app=app, raise_app_exceptions=False)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://127.0.0.1:8080") as c,
    ):
        yield c


class _Page(HTMLParser):
    """What a page loads and links to, and the text of its script elements."""

    def __init__(self) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict[str, str | None]]] = []
        self.inline_script = ""
        self._in_script = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, dict(attrs)))
        self._in_script = tag == "script"

    def handle_endtag(self, tag: str) -> None:
        self._in_script = False

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self.inline_script += data

    def all(self, tag: str) -> list[dict[str, str | None]]:
        return [a for t, a in self.tags if t == tag]


def parse(html: str) -> _Page:
    page = _Page()
    page.feed(html)
    return page


def assert_hardened(r: httpx2.Response) -> None:
    for name, value in SECURITY_HEADERS.items():
        assert r.headers[name] == value, name


def assert_safe_page(r: httpx2.Response) -> _Page:
    """A console page: hardened, uncached, and nothing in it the policy would
    block: no inline script, style or event handler, and every script and
    stylesheet from evalkit with an integrity digest."""
    assert_hardened(r)
    assert r.headers["content-type"].startswith("text/html")
    assert r.headers["cache-control"] == "no-store"
    page = parse(r.text)
    assert page.inline_script.strip() == ""
    assert not page.all("style")
    for _, attrs in page.tags:
        assert "style" not in attrs
        assert not any(name.startswith("on") for name in attrs)
        assert not any(name.startswith("hx-on") for name in attrs)
    for script in page.all("script"):
        assert (script["src"] or "").startswith("/console/static/")
        assert (script["integrity"] or "").startswith("sha384-")
    for link in page.all("link"):
        assert (link["href"] or "").startswith("/console/static/")
        assert (link["integrity"] or "").startswith("sha384-")
    return page


def form_token(r: httpx2.Response) -> str:
    page = parse(r.text)
    found = [i["value"] for i in page.all("input") if i.get("name") == "csrf_token"]
    assert found, "no CSRF field on the page"
    value = found[0]
    assert value is not None
    body = next(a for t, a in page.tags if t == "body")
    assert json.loads(body["hx-headers"] or "") == {"X-CSRF-Token": value}
    return value


def set_cookies(r: httpx2.Response) -> list[str]:
    return r.headers.get_list("set-cookie")


# The pinned htmx file and the static route -----------------------------------


def test_the_vendored_htmx_is_the_pinned_release() -> None:
    body = (assets.STATIC_DIR / assets.HTMX_FILE).read_bytes()
    digest = base64.b64encode(hashlib.sha384(body).digest()).decode()
    assert assets.HTMX_FILE == "htmx-2.0.11.min.js"
    assert f"sha384-{digest}" == assets.HTMX_SHA384
    assert assets.HTMX_SHA384 == (
        "sha384-2OatzQy1H+Zd/IIrjr1TcuDGqLXeHhbooAyJY1KdQMKnr4LZ22k31GBLdYKHmVjg"
    )
    assert body.startswith(b"var htmx=function(){")
    license_text = (assets.STATIC_DIR / "htmx-LICENSE.txt").read_text()
    assert "Zero-Clause BSD" in license_text


def test_only_listed_files_are_static_and_each_has_its_digest() -> None:
    on_disk = {p.name for p in assets.STATIC_DIR.iterdir()}
    assert set(assets.FILES) == on_disk
    for name, asset in assets.FILES.items():
        assert asset.body == (assets.STATIC_DIR / name).read_bytes()
        assert asset.version == hashlib.sha256(asset.body).hexdigest()[:16]
        assert asset.url == f"/console/static/{name}?v={asset.version}"


@pytest.mark.anyio
async def test_static_files_are_cached_by_digest_and_nothing_else_is_served(
    sessions: sessionmaker[Session],
) -> None:
    htmx = assets.FILES[assets.HTMX_FILE]
    async with loopback(sessions) as c:
        r = await c.get(htmx.url)
        assert r.status_code == 200
        assert r.content == htmx.body
        assert r.headers["content-type"] == "text/javascript; charset=utf-8"
        assert r.headers["cache-control"] == "public, max-age=31536000, immutable"
        assert r.headers["etag"] == htmx.etag
        assert_hardened(r)
        # An old or missing digest is served, but not kept for a year.
        r = await c.get(f"/console/static/{assets.HTMX_FILE}?v=0000")
        assert r.status_code == 200
        assert r.headers["cache-control"] == "no-cache"
        r = await c.get(htmx.url, headers={"If-None-Match": htmx.etag})
        assert r.status_code == 304
        assert r.content == b""
        css = await c.get(assets.FILES["console.css"].url)
        assert css.headers["content-type"] == "text/css; charset=utf-8"
        for path in (
            "/console/static/nope.js",
            "/console/static/..%2F__init__.py",
            "/console/static/%2E%2E%2Fsecurity.py",
            "/console/static/templates%2Fbase.html",
        ):
            r = await c.get(path)
            assert r.status_code == 404, path
            assert "Not found" in r.text
            assert "def " not in r.text


# Pages as the loopback operator ----------------------------------------------


@pytest.mark.anyio
async def test_the_operator_sees_every_project_and_text_is_escaped(
    sessions: sessionmaker[Session],
) -> None:
    with sessions() as s:
        create_project(s, "beta", HOSTILE)
        s.commit()
    async with loopback(sessions) as c:
        r = await c.get("/console")
        assert r.status_code == 200
        page = assert_safe_page(r)
        assert HOSTILE not in r.text
        assert "&lt;script&gt;alert(&#39;x&#39;)&lt;/script&gt;&amp;&#34;quoted&#34;" in r.text
        links = [a["href"] for a in page.all("a")]
        assert "/console/p/beta" in links
        assert "/console/p/default" in links
        assert "Every project on this server." in r.text
        # The page carries the htmx configuration the policy needs.
        meta = next(m for m in page.all("meta") if m.get("name") == "htmx-config")
        assert json.loads(meta["content"] or "") == dict(console.HTMX_CONFIG)
        # No session: the CSRF secret is a cookie of the console's own.
        cookie = next(h for h in set_cookies(r) if h.startswith(CSRF_COOKIE + "="))
        for attribute in ("HttpOnly", "Path=/console", "SameSite=strict"):
            assert attribute.lower() in cookie.lower()
        secret = cookie.split(";")[0].split("=", 1)[1]
        assert form_token_or_header(r) == csrf_token(secret)
        # The same browser keeps its secret.
        again = await c.get("/console")
        assert not any(h.startswith(CSRF_COOKIE) for h in set_cookies(again))
        assert form_token_or_header(again) == csrf_token(secret)
        # Without sign-in there is nothing to sign out of.
        assert "Sign out" not in r.text
        assert (await c.post("/console/sign-out")).status_code == 404

        r = await c.get("/console/p/beta")
        assert r.status_code == 200
        assert_safe_page(r)
        assert HOSTILE not in r.text
        assert "operator" in r.text
        for permission in Permission:
            assert f"<code>{permission}</code>" in r.text


def form_token_or_header(r: httpx2.Response) -> str:
    body = next(a for t, a in parse(r.text).tags if t == "body")
    return str(json.loads(body["hx-headers"] or "")["X-CSRF-Token"])


@pytest.mark.anyio
async def test_the_overview_counts_what_the_project_holds_and_nothing_of_others(
    sessions: sessionmaker[Session],
) -> None:
    with sessions() as s:
        create_project(s, "beta")
        s.commit()
    cases = "\n".join(json.dumps({"id": f"c{i}", "input": {"q": i}, "expected": i}) for i in (1, 2))
    run = {
        "label": "r",
        "dataset": {"name": "qa"},
        "target": {"type": "fake"},
        "scorers": [{"type": "exact"}],
    }
    async with loopback(sessions) as c:
        for project in ("default", "beta"):
            h = {"Evalkit-Project": project}
            assert (await c.post("/v1/datasets/qa", content=cases, headers=h)).status_code == 201
            assert (await c.post("/v1/runs", json=run, headers=h)).status_code < 300
        h = {"Evalkit-Project": "beta"}
        more = cases + "\n" + json.dumps({"id": "c3", "input": {"q": 3}, "expected": 3})
        assert (await c.post("/v1/datasets/qa", content=more, headers=h)).status_code == 201
        assert (await c.post("/v1/datasets/other", content=cases, headers=h)).status_code == 201
        prompt = {"template": "Hello {{ name }}"}
        r = await c.post("/v1/prompts/greet/versions", json=prompt, headers=h)
        assert r.status_code == 201

        with using("beta"), sessions() as s:
            counts = console.overview(s, "beta")
        assert counts == console.Overview(
            datasets=2,
            dataset_versions=3,
            runs=1,
            active_runs=1,
            prompts=1,
            queues=0,
            traces=0,
        )
        with using("default"), sessions() as s:
            counts = console.overview(s, "default")
        assert (counts.datasets, counts.dataset_versions, counts.runs, counts.prompts) == (
            1,
            1,
            1,
            0,
        )
        r = await c.get("/console/p/beta")
        numbers = re.findall(r'<span class="n">(\d+)</span>', r.text)
        assert numbers == ["2", "1", "1", "0", "0"]
        assert "(3 versions)" in r.text
        assert "(1 active)" in r.text


@pytest.mark.anyio
async def test_errors_under_console_are_pages_and_elsewhere_stay_json(
    sessions: sessionmaker[Session],
) -> None:
    async with loopback(sessions) as c:
        for path, status in (
            ("/console/p/nowhere", 404),
            ("/console/p/" + "x" * 65, 404),
            ("/console/nothing-here", 404),
        ):
            r = await c.get(path)
            assert r.status_code == status, path
            assert_safe_page(r)
            assert 'role="alert"' in r.text
            assert r.headers["x-request-id"] in r.text
        r = await c.get("/console/p/%3Cb%3Ex%3C")
        assert r.status_code == 404
        assert "<b>x<" not in r.text
        assert "&#39;&lt;b&gt;x&lt;&#39;" in r.text
        r = await c.delete("/console")
        assert r.status_code == 405
        assert_safe_page(r)
        r = await c.get("/v1/runs/nope")
        assert r.status_code == 404
        assert r.json()["error"]["code"] == "not_found"


@pytest.mark.anyio
async def test_with_tokens_but_no_sign_in_the_console_says_how_to_turn_it_on(
    sessions: sessionmaker[Session],
) -> None:
    async with loopback(sessions, EVALKIT_API_TOKENS=OPERATOR) as c:
        r = await c.get("/console")
        assert r.status_code == 401
        assert_safe_page(r)
        assert "EVALKIT_OIDC_FILE" in r.text
        assert "/auth/login" not in r.text
        r = await c.get("/console/p/default", headers={"Authorization": f"Bearer {OPERATOR}"})
        assert r.status_code == 401
        # The API is unchanged.
        r = await c.get("/v1/me", headers={"Authorization": f"Bearer {OPERATOR}"})
        assert r.json()["kind"] == "operator"


# Signed-in browsers ------------------------------------------------------------

ANN = Person("sub-ann", "ann@example.com", name="Ann <i>Admin</i>", groups=["ml-admins"])
VIC = Person("sub-vic", "vic@example.com", name="Vic", groups=["readers"])


@pytest.mark.anyio
async def test_a_browser_without_a_session_is_sent_to_sign_in_and_comes_back(
    sessions: sessionmaker[Session],
) -> None:
    idp = FakeProvider()
    async with api(sessions, idp) as c:
        r = await c.get("/console/p/default?tab=a%26b")
        assert r.status_code == 303
        assert_hardened(r)
        location = urlsplit(r.headers["location"])
        assert location.path == "/auth/login"
        assert parse_qs(location.query) == {"next": ["/console/p/default?tab=a%26b"]}
        # htmx cannot follow a redirect to the provider: it is told to navigate.
        r = await c.get("/console", headers={"HX-Request": "true"})
        assert r.status_code == 401
        assert r.headers["hx-redirect"] == "/auth/login?next=%2Fconsole"
        # A forged or ended cookie is the same as none.
        r = await c.get("/console", headers={"Cookie": f"{SESSION_COOKIE}=es_forged"})
        assert r.status_code == 303

        r = await browser_sign_in(c, idp, ANN, next_path="/console/p/default")
        assert r.status_code == 303
        assert r.headers["location"] == "/console/p/default"
        r = await c.get("/console/p/default")
        assert r.status_code == 200
        assert_safe_page(r)
        assert "Ann &lt;i&gt;Admin&lt;/i&gt; · admin" in r.text
        assert "Sign out" in r.text
        # The session cookie is the CSRF secret: no second cookie is set.
        assert not any(h.startswith(CSRF_COOKIE) for h in set_cookies(r))
        token = c.cookies[SESSION_COOKIE]
        assert form_token(r) == csrf_token(token)
        # An error page while signed in still sends nobody to sign in.
        r = await c.get("/console/p/nowhere")
        assert r.status_code == 404
        assert "Sign in" not in r.text


@pytest.mark.anyio
async def test_a_signed_in_user_sees_only_their_projects_with_their_role(
    sessions: sessionmaker[Session],
) -> None:
    with sessions() as s:
        create_project(s, "other", "Other team")
        create_project(s, "third")
        s.commit()
    cfg = config(
        roles=[
            {"group": "readers", "project": "default", "role": "viewer"},
            {"group": "readers", "project": "third", "role": "editor"},
        ]
    )
    idp = FakeProvider()
    async with api(sessions, idp, cfg) as c:
        assert (await browser_sign_in(c, idp, VIC)).status_code == 303
        r = await c.get("/console")
        assert r.status_code == 200
        links = [a["href"] for a in parse(r.text).all("a")]
        assert "/console/p/default" in links
        assert "/console/p/third" in links
        assert "/console/p/other" not in links
        assert "Other team" not in r.text
        assert "The projects you are a member of." in r.text

        r = await c.get("/console/p/default")
        assert r.status_code == 200
        assert "Vic · viewer" in r.text
        viewer_grants = sorted(str(p) for p in authz.ROLE_PERMISSIONS[authz.Role.VIEWER])
        shown = re.findall(r"<li><code>([a-z:]+)</code></li>", r.text)
        assert shown == viewer_grants
        assert "<code>runs:write</code>" not in r.text
        r = await c.get("/console/p/third")
        assert "Vic · editor" in r.text
        # Another project, by slug or by name, is the same as no project at all.
        for ref in ("other", "nowhere"):
            r = await c.get(f"/console/p/{ref}")
            assert r.status_code == 404
            assert f"There is no project &#39;{ref}&#39; you can see." in r.text
            assert "Other team" not in r.text


@pytest.mark.anyio
async def test_a_member_of_no_project_sees_an_empty_list(sessions: sessionmaker[Session]) -> None:
    idp = FakeProvider()
    with sessions() as s:
        create_project(s, "other")
        s.commit()
    cfg = config(roles=[{"group": "readers", "project": "other", "role": "viewer"}])
    async with api(sessions, idp, cfg) as c:
        assert (await browser_sign_in(c, idp, VIC)).status_code == 303
        # The membership goes away after sign-in; the session stays valid.
        with using("other"), sessions() as s:
            for m in s.scalars(select(Membership)):
                s.delete(m)
            s.commit()
        r = await c.get("/console")
        assert r.status_code == 200
        assert "not a member of any project" in r.text
        assert (await c.get("/console/p/other")).status_code == 404


@pytest.mark.anyio
async def test_a_role_without_the_pages_permission_is_refused(
    sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each page checks the permission in ``authz.CONSOLE_ROUTES``: with a
    table that asks more of the overview, a viewer is refused it."""
    idp = FakeProvider()
    async with api(sessions, idp) as c:
        assert (await browser_sign_in(c, idp, VIC)).status_code == 303
        stricter = {("GET", "/console/p/{project}"): Permission.RUNS_WRITE}
        monkeypatch.setattr(authz, "CONSOLE_ROUTES", stricter)
        r = await c.get("/console/p/default")
        assert r.status_code == 403
        assert_safe_page(r)
        assert "Your role in default, viewer, cannot open this page." in r.text


@pytest.mark.anyio
async def test_sign_out_needs_the_token_and_evalkits_origin(
    sessions: sessionmaker[Session],
) -> None:
    idp = FakeProvider()
    async with api(sessions, idp) as c:
        assert (await browser_sign_in(c, idp, ANN)).status_code == 303
        token = form_token(await c.get("/console"))
        same = {"Origin": ORIGIN}
        form = {"Content-Type": "application/x-www-form-urlencoded"}
        refused: list[tuple[dict[str, str], str]] = [
            ({**same, **form}, ""),
            ({**same, **form}, "csrf_token=wrong"),
            ({**same, **form}, "csrf_token=" + csrf_token("another browser's secret")),
            ({**same, **form}, "csrf_token=" + "a" * 200),
            ({"Origin": "https://evil.test", **form}, f"csrf_token={token}"),
            ({"Origin": "null", **form}, f"csrf_token={token}"),
            ({**same, **form, "Sec-Fetch-Site": "cross-site"}, f"csrf_token={token}"),
            ({**same, **form, "Sec-Fetch-Site": "same-site"}, f"csrf_token={token}"),
            ({**same, "X-CSRF-Token": "wrong"}, ""),
        ]
        for headers, body in refused:
            r = await c.post("/console/sign-out", content=body, headers=headers)
            assert r.status_code == 403, (headers, body)
            assert_safe_page(r)
        # Bodies that are not a small web form.
        r = await c.post(
            "/console/sign-out",
            content=f"csrf_token={token}",
            headers={**same, "Content-Type": "text/plain"},
        )
        assert r.status_code == 415
        r = await c.post("/console/sign-out", content=b"csrf_token=\xff", headers={**same, **form})
        assert r.status_code == 400
        r = await c.post("/console/sign-out", content="x" * (65 * 1024), headers={**same, **form})
        assert r.status_code == 413
        assert (await c.get("/console")).status_code == 200  # still signed in

        # htmx sends the token as a header, same-origin by Fetch Metadata.
        session_cookie = c.cookies[SESSION_COOKIE]
        r = await c.post(
            "/console/sign-out",
            headers={**same, "X-CSRF-Token": token, "Sec-Fetch-Site": "same-origin"},
        )
        assert r.status_code == 200
        assert_safe_page(r)
        assert "You are signed out" in r.text
        assert any(h.startswith(f'{SESSION_COOKIE}=""') for h in set_cookies(r))
        with using(ALL_PROJECTS), sessions() as s:
            row = s.scalars(select(WebSession)).one()
            assert row.revoked_at is not None
            entry = s.scalars(
                select(AuditEntry).where(AuditEntry.action == "sign out in the console")
            ).one()
            assert entry.via == "sign-in"
        # The old cookie, replayed, opens nothing.
        c.cookies.clear()
        r = await c.get("/console", headers={"Cookie": f"{SESSION_COOKIE}={session_cookie}"})
        assert r.status_code == 303


@pytest.mark.anyio
async def test_a_form_sign_out_without_a_session_uses_the_console_cookie(
    sessions: sessionmaker[Session],
) -> None:
    idp = FakeProvider()
    async with api(sessions, idp) as c:
        r = await c.get("/console/static/nope")  # any console page sets the cookie
        secret = c.cookies[CSRF_COOKIE]
        assert form_token_or_header(r) == csrf_token(secret)
        r = await c.post(
            "/console/sign-out",
            content=f"csrf_token={csrf_token(secret)}",
            headers={"Origin": ORIGIN, "Content-Type": "application/x-www-form-urlencoded"},
        )
        assert r.status_code == 200
        assert "This browser was not signed in." in r.text
        # Without the token the change is refused.
        r = await c.post("/console/sign-out")
        assert r.status_code == 403


# The route table ---------------------------------------------------------------


def test_console_routes_are_in_the_permission_tables(sessions: sessionmaker[Session]) -> None:
    settings = Settings.from_env({"EVALKIT_MAX_ACTIVE_RUNS": "0"})
    app = create_app(settings, sessions=sessions, claude=FakeAnthropic().client())
    declared = {r for r in _declared_routes(app) if r[1].startswith("/console")}
    assert declared == {
        ("GET", "/console"),
        ("GET", "/console/p/{project}"),
        ("GET", "/console/p/{project}/runs"),
        ("GET", "/console/p/{project}/runs/{run_id}"),
        ("GET", "/console/p/{project}/compare"),
        ("GET", "/console/p/{project}/datasets"),
        ("GET", "/console/p/{project}/datasets/{name}"),
        ("GET", "/console/p/{project}/datasets/{name}/versions/{version}"),
        ("GET", "/console/p/{project}/datasets/{name}/diff"),
        ("GET", "/console/p/{project}/queues"),
        ("GET", "/console/p/{project}/queues/{queue}"),
        ("GET", "/console/p/{project}/queues/{queue}/label"),
        ("POST", "/console/p/{project}/queues/{queue}/label"),
        ("POST", "/console/p/{project}/queues/{queue}/adjudicate"),
        ("GET", "/console/p/{project}/generations"),
        ("GET", "/console/p/{project}/generations/{generation_id}"),
        ("POST", "/console/p/{project}/generations/{generation_id}/review"),
        ("GET", "/console/p/{project}/traces"),
        ("GET", "/console/p/{project}/traces/{trace_id}"),
        ("GET", "/console/p/{project}/drift"),
        ("GET", "/console/p/{project}/drift/{monitor}"),
        ("GET", "/console/p/{project}/promote"),
        ("POST", "/console/p/{project}/promote"),
        ("GET", "/console/p/{project}/playground"),
        ("GET", "/console/p/{project}/playground/{name}"),
        ("POST", "/console/p/{project}/playground/{name}"),
        ("GET", "/console/p/{project}/playground/{name}/trials/{base}/{edit}"),
        ("GET", "/console/p/{project}/playground/{name}/trials/{base}/{edit}/events"),
        ("POST", "/console/p/{project}/playground/{name}/trials/{base}/{edit}/promote"),
        ("GET", "/console/static/{name}"),
    }
    signed = settings.model_copy(update={"oidc": config()})
    app = create_app(signed, sessions=sessions, claude=FakeAnthropic().client())
    assert ("POST", "/console/sign-out") in _declared_routes(app)
    assert set(authz.CONSOLE_ROUTES) | authz.CONSOLE_SIGNED_IN | authz.CONSOLE_PUBLIC == (
        declared | {("POST", "/console/sign-out")}
    )
    assert authz.console_permission_for("get", "/console/p/{project}") == Permission.PROJECT_READ
    assert authz.console_permission_for("GET", "/v1/runs") is None


def test_an_unlisted_console_route_stops_the_app(sessions: sessionmaker[Session]) -> None:
    settings = Settings.from_env({"EVALKIT_MAX_ACTIVE_RUNS": "0"})
    app = create_app(settings, sessions=sessions, claude=FakeAnthropic().client())

    async def page() -> None:
        return None

    app.add_api_route("/console/p/{project}/secret", page, methods=["GET"])
    with pytest.raises(RuntimeError, match="without a permission"):
        authz.check_routes(_declared_routes(app))
    with pytest.raises(RuntimeError, match="does not have"):
        authz.check_routes([("GET", "/console")])


# The pieces ---------------------------------------------------------------------


def test_csrf_tokens_belong_to_one_secret() -> None:
    token = csrf_token("secret-one")
    assert csrf_valid("secret-one", token)
    assert not csrf_valid("secret-two", token)
    assert not csrf_valid("secret-one", token[:-1])
    assert not csrf_valid(None, token)
    assert not csrf_valid("secret-one", None)
    assert not csrf_valid("secret-one", "")
    assert not csrf_valid("secret-one", "\u2603" * 10)
    assert not csrf_valid("secret-one", token + "x" * 200)
    assert len(token) == 43
    assert csrf_token("secret-one") == token


@pytest.mark.parametrize(
    ("headers", "ok"),
    [
        ({}, True),
        ({"origin": "https://evalkit.test"}, True),
        ({"origin": " HTTPS://EVALKIT.TEST "}, True),
        ({"origin": "https://evalkit.test", "sec-fetch-site": "same-origin"}, True),
        ({"sec-fetch-site": "none"}, True),
        ({"origin": "https://evalkit.test:8443"}, False),
        ({"origin": "http://evalkit.test"}, False),
        ({"origin": "null"}, False),
        ({"origin": "https://evalkit.test", "sec-fetch-site": "cross-site"}, False),
        ({"sec-fetch-site": "same-site"}, False),
    ],
)
def test_same_origin(headers: dict[str, str], ok: bool) -> None:
    assert same_origin(headers, "https://evalkit.test") is ok


def test_the_policy_allows_nothing_inline_or_foreign() -> None:
    directives = dict(d.split(" ", 1) for d in CONTENT_SECURITY_POLICY.split("; "))
    assert directives["default-src"] == "'none'"
    assert directives["script-src"] == "'self'"
    assert directives["style-src"] == "'self'"
    assert directives["frame-ancestors"] == "'none'"
    assert directives["base-uri"] == "'none'"
    assert directives["form-action"] == "'self'"
    assert "unsafe" not in CONTENT_SECURITY_POLICY


def test_every_template_escapes_and_renders_only_known_names() -> None:
    assert console.env.autoescape is True
    names = sorted(p.name for p in console.TEMPLATES.iterdir())
    assert names == [
        "_case.html",
        "_charts.html",
        "_pager.html",
        "base.html",
        "compare.html",
        "dataset.html",
        "dataset_diff.html",
        "dataset_version.html",
        "datasets.html",
        "drift.html",
        "drift_monitor.html",
        "error.html",
        "generation.html",
        "generations.html",
        "home.html",
        "label.html",
        "playground.html",
        "playground_prompt.html",
        "playground_trial.html",
        "project.html",
        "promote.html",
        "queue.html",
        "queues.html",
        "run.html",
        "runs.html",
        "signed_out.html",
        "trace.html",
        "traces.html",
    ]
    for name in names:
        source = (console.TEMPLATES / name).read_text()
        assert "|safe" not in source.replace(" ", "")
        assert "autoescape false" not in source
        assert "<script>" not in source
        assert "style=" not in source


def test_viewer_display_names() -> None:
    from datetime import UTC, datetime

    from evalkit.accounts import UserInfo

    now = datetime.now(UTC)
    assert console.Viewer(None).display == "operator"
    assert console.Viewer(None).operator
    named = UserInfo("u1", "person", "a@example.com", "Ann", None, now, None)
    assert console.Viewer(named).display == "Ann"
    unnamed = UserInfo("u2", "person", "b@example.com", "", None, now, None)
    assert console.Viewer(unnamed).display == "b@example.com"
    bare = UserInfo("u3", "service", None, "", "default", now, None)
    assert console.Viewer(bare).display == "u3"
    assert not console.Viewer(bare).operator
