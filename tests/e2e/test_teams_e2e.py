"""Teams end to end: two projects, people signing in through a real identity
provider in a container, role changes, revocation and a budget pause.

The identity provider is Keycloak, started from its published image with a
realm made through its admin API: a confidential client ``evalkit`` that must
use PKCE (S256), a mapper that puts group names in the ID token's ``groups``
claim, and three people who sign in through Keycloak's own login form, the way
a browser does (each person is an ``httpx2.Client`` with its own cookie jar).
evalkit runs as ``evalkit serve`` in a subprocess on a PostgreSQL database of
its own, with ``EVALKIT_OIDC_FILE`` mapping ``search-admins`` to admin and
``search-team`` to editor in project ``search``. Project ``support`` is named
by no group, so its members are managed in evalkit. The model provider is a
fake OpenAI-compatible server in this process, priced through
``EVALKIT_PRICES_FILE``, that counts the calls it answers.

One test, in phases, checks what an operator would check by hand:

1. **Sign-in.** Ann (``search-admins``), Bob (``search-team``) and Carol (no
   group, made an admin of ``support`` by email before she ever signs in) sign
   in. Each gets the role their groups, or evalkit, give them, sees only their
   own projects, and is refused in projects they are not a member of. A
   callback replayed, or carried to another browser, opens no session. A write
   with the session cookie but without evalkit's ``Origin`` is refused.
2. **Two projects.** Bob's dataset in ``search`` is invisible from ``support``
   under the same name and version, and Carol's dataset of the same name in
   ``support`` is a different one.
3. **Roles.** An editor cannot set the budget; an admin can.
4. **Budget pause.** Ann sets a monthly limit far below what Bob's 40-case run
   needs. The run stops as ``paused_budget`` without the provider being
   called past the limit, with exactly one stored result per paid call. Ann
   removes the limit and Bob resumes the run, which finishes with no case
   called twice.
5. **Role changes.** Carol adds Bob to ``support`` as a viewer: his existing
   session reads there and cannot write, then can once Carol makes him an
   editor. Ann demotes Bob in ``search``, which applies from his next request
   and lasts until his next sign-in brings it back in line with his groups.
   The Keycloak admin then takes Bob out of ``search-team``: at his next
   sign-in he leaves ``search`` and keeps ``support``.
6. **Revocation.** Bob's own API key works after he signs out, while his
   cookie does not; it stops when Carol removes him from ``support``.
   Disabling Ann with ``evalkit user disable`` ends her session at once.
7. **Audit.** Every change above has its entry in its own project's log, with
   the person who made it, and nothing from one project appears in the other's.
"""

from __future__ import annotations

import html
import http.cookiejar
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx2
import pytest
from sqlalchemy import Engine, text
from sqlalchemy.engine import make_url

from evalkit.db import make_engine
from tests.e2e.conftest import docker_available, evalkit_env, free_port

pytestmark = pytest.mark.e2e

KEYCLOAK_IMAGE = "quay.io/keycloak/keycloak:26.4.2"
REALM = "evalkit-e2e"
KC_ADMIN, KC_ADMIN_PASSWORD = "kc-admin", "kc-admin-password-0123"
CLIENT_SECRET = "evalkit-client-secret-0123456789abcdef"
OPERATOR = "teams-operator-token-0123456789"
PASSWORDS = {"ann": "ann-password-1", "bob": "bob-password-1", "carol": "carol-password-1"}
GROUPS = {"ann": ["search-admins"], "bob": ["search-team"], "carol": []}

MODEL = "m1"
# USD per million tokens: a call of 10 tokens in and 2 out costs $0.012.
PRICE = 1000.0
CASES = 40
MONTHLY_USD = 0.1


def until(check: Any, seconds: float, what: str) -> Any:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        found = check()
        if found:
            return found
        time.sleep(0.1)
    raise AssertionError(f"timed out waiting for {what}")


# --- the identity provider ----------------------------------------------------


@dataclass
class Keycloak:
    base: str
    admin: httpx2.Client

    @property
    def issuer(self) -> str:
        return f"{self.base}/realms/{REALM}"

    def api(self, path: str) -> str:
        return f"{self.base}/admin/realms/{REALM}{path}"

    def user_id(self, username: str) -> str:
        found = self.admin.get(self.api("/users"), params={"username": username, "exact": "true"})
        found.raise_for_status()
        return str(found.json()[0]["id"])

    def group_id(self, name: str) -> str:
        found = self.admin.get(self.api("/groups"), params={"search": name, "exact": "true"})
        found.raise_for_status()
        return str(next(g["id"] for g in found.json() if g["name"] == name))

    def leave_group(self, username: str, group: str) -> None:
        path = f"/users/{self.user_id(username)}/groups/{self.group_id(group)}"
        self.admin.delete(self.api(path)).raise_for_status()


def realm(redirect_uri: str) -> dict[str, Any]:
    def person(name: str) -> dict[str, Any]:
        return {
            "username": name,
            "enabled": True,
            "email": f"{name}@example.com",
            "emailVerified": True,
            "firstName": name.title(),
            "lastName": "Example",
            "credentials": [{"type": "password", "value": PASSWORDS[name], "temporary": False}],
            "groups": [f"/{g}" for g in GROUPS[name]],
        }

    return {
        "realm": REALM,
        "enabled": True,
        "sslRequired": "none",
        "groups": [{"name": "search-admins"}, {"name": "search-team"}],
        "clients": [
            {
                "clientId": "evalkit",
                "enabled": True,
                "publicClient": False,
                "clientAuthenticatorType": "client-secret",
                "secret": CLIENT_SECRET,
                "redirectUris": [redirect_uri],
                "standardFlowEnabled": True,
                "directAccessGrantsEnabled": False,
                "attributes": {"pkce.code.challenge.method": "S256"},
                "protocolMappers": [
                    {
                        "name": "groups",
                        "protocol": "openid-connect",
                        "protocolMapper": "oidc-group-membership-mapper",
                        "config": {
                            "claim.name": "groups",
                            "full.path": "false",
                            "id.token.claim": "true",
                            "access.token.claim": "false",
                            "userinfo.token.claim": "false",
                        },
                    }
                ],
            }
        ],
        "users": [person(name) for name in PASSWORDS],
    }


@pytest.fixture(scope="module")
def evalkit_port() -> int:
    return free_port()


@pytest.fixture(scope="module")
def keycloak(evalkit_port: int) -> Iterator[Keycloak]:
    if not docker_available():
        pytest.skip("Docker is not available")
    os.environ.setdefault("TESTCONTAINERS_RYUK_DISABLED", "true")
    from testcontainers.core.container import DockerContainer

    container = (
        DockerContainer(KEYCLOAK_IMAGE)
        .with_env("KC_BOOTSTRAP_ADMIN_USERNAME", KC_ADMIN)
        .with_env("KC_BOOTSTRAP_ADMIN_PASSWORD", KC_ADMIN_PASSWORD)
        .with_command(["start-dev", "--http-port=8080"])
        .with_exposed_ports(8080)
    )
    with container:
        host = container.get_container_host_ip()
        host = "127.0.0.1" if host == "localhost" else host
        base = f"http://{host}:{container.get_exposed_port(8080)}"

        def ready() -> bool:
            try:
                return httpx2.get(f"{base}/realms/master", timeout=2).status_code == 200
            except httpx2.TransportError:
                return False

        try:
            until(ready, 180, "Keycloak to start")
        except AssertionError:
            out, err = container.get_logs()
            raise AssertionError((out + err).decode(errors="replace")[-4000:]) from None
        token = httpx2.post(
            f"{base}/realms/master/protocol/openid-connect/token",
            data={
                "grant_type": "password",
                "client_id": "admin-cli",
                "username": KC_ADMIN,
                "password": KC_ADMIN_PASSWORD,
            },
            timeout=30,
        )
        token.raise_for_status()
        admin = httpx2.Client(
            headers={"Authorization": f"Bearer {token.json()['access_token']}"}, timeout=30
        )
        made = admin.post(
            f"{base}/admin/realms",
            json=realm(f"http://127.0.0.1:{evalkit_port}/auth/callback"),
        )
        assert made.status_code == 201, made.text
        try:
            yield Keycloak(base, admin)
        finally:
            admin.close()


# --- the model provider -------------------------------------------------------


@dataclass
class ModelServer:
    url: str = ""
    calls: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def count(self) -> int:
        with self.lock:
            return self.calls


@pytest.fixture(scope="module")
def model_server() -> Iterator[ModelServer]:
    """Answers every chat completion with the last word of the prompt, for 10
    tokens in and 2 out."""
    state = ModelServer()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with state.lock:
                state.calls += 1
            words = str(body["messages"][-1]["content"]).split()
            payload = json.dumps(
                {
                    "id": "chatcmpl-teams",
                    "object": "chat.completion",
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": words[-1]},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    yield state
    server.shutdown()
    server.server_close()


# --- evalkit ------------------------------------------------------------------


@dataclass
class Evalkit:
    base: str
    env: dict[str, str]

    def cli(self, *args: str) -> str:
        done = subprocess.run(
            [sys.executable, "-m", "evalkit", *args],
            env=self.env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert done.returncode == 0, done.stdout + done.stderr
        return done.stdout


@pytest.fixture(scope="module")
def database(postgres_url: str) -> Iterator[str]:
    """A database of its own on the test server: this test starts a server
    whose embedded worker must not take other modules' runs."""
    name = f"evalkit_teams_{uuid.uuid4().hex[:12]}"
    admin: Engine = make_engine(postgres_url).execution_options(isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{name}"'))
    try:
        yield make_url(postgres_url).set(database=name).render_as_string(False)
    finally:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE "{name}" WITH (FORCE)'))
        admin.dispose()


@pytest.fixture(scope="module")
def evalkit(
    database: str,
    keycloak: Keycloak,
    model_server: ModelServer,
    evalkit_port: int,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[Evalkit]:
    workdir = tmp_path_factory.mktemp("teams")
    base = f"http://127.0.0.1:{evalkit_port}"
    oidc = workdir / "oidc.toml"
    oidc.write_text(
        f"""[oidc]
issuer = "{keycloak.issuer}"
client_id = "evalkit"
client_secret_env = "EVALKIT_OIDC_CLIENT_SECRET"
redirect_uri = "{base}/auth/callback"
allow_insecure_http = true

[[oidc.roles]]
group = "search-admins"
project = "search"
role = "admin"

[[oidc.roles]]
group = "search-team"
project = "search"
role = "editor"
"""
    )
    providers = workdir / "providers.toml"
    providers.write_text(
        f'[providers.fakeai]\nkind = "openai_compat"\nbase_url = "{model_server.url}"\n'
        'output_limit_field = "max_tokens"\n'
    )
    prices = workdir / "prices.toml"
    prices.write_text(f"[prices.fakeai.{MODEL}]\ninput = {PRICE}\noutput = {PRICE}\n")
    env = evalkit_env(
        database,
        EVALKIT_API_TOKENS=OPERATOR,
        EVALKIT_PORT=str(evalkit_port),
        EVALKIT_OIDC_FILE=str(oidc),
        EVALKIT_OIDC_CLIENT_SECRET=CLIENT_SECRET,
        EVALKIT_PROVIDERS_FILE=str(providers),
        EVALKIT_PRICES_FILE=str(prices),
    )
    kit = Evalkit(base, env)
    kit.cli("db", "upgrade")
    kit.cli("project", "create", "search", "--name", "Search")
    kit.cli("project", "create", "support", "--name", "Support")
    # Carol is known by email before she ever signs in.
    kit.cli("--project", "support", "member", "set", "carol@example.com", "admin")

    log = (workdir / "server.log").open("w")
    proc = subprocess.Popen(
        [sys.executable, "-m", "evalkit", "serve"], env=env, stdout=log, stderr=log
    )

    def healthy() -> bool:
        try:
            return httpx2.get(f"{base}/healthz", timeout=1).status_code == 200
        except httpx2.TransportError:
            return False

    try:
        until(healthy, 60, "evalkit to start")
    except AssertionError:
        proc.kill()
        raise AssertionError(Path(log.name).read_text()) from None
    try:
        yield kit
    finally:
        proc.terminate()
        proc.wait(timeout=30)
        log.close()
        server_log = Path(log.name).read_text()
        assert CLIENT_SECRET not in server_log
        assert not re.search(r"es_[0-9a-f]{16}_", server_log)  # no session cookie


# --- a browser ----------------------------------------------------------------


def visible_text(page: str) -> str:
    """A page's words without its markup, for an assertion message."""
    page = re.sub(r"(?s)<(script|style)\b.*?</\1>", " ", page)
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", page)).split())[:1000]


_FORM = re.compile(r'<form[^>]*id="kc-form-login"[^>]*action="([^"]+)"', re.S)


class LoopbackCookies(http.cookiejar.DefaultCookiePolicy):
    """What a browser does on a loopback address: ``http://127.0.0.1`` is a
    secure context, so cookies marked ``Secure`` (Keycloak marks every one,
    with SameSite=None) are sent back over http there. Keycloak also writes
    ``Version=1``, which the standard library would otherwise hold back."""

    def return_ok_version(self, cookie: http.cookiejar.Cookie, request: Any) -> bool:
        return True

    def return_ok_secure(self, cookie: http.cookiejar.Cookie, request: Any) -> bool:
        return urlsplit(request.get_full_url()).hostname in ("127.0.0.1", "localhost")


class Browser:
    """One person's browser: a cookie jar, evalkit's Origin on every request
    that changes something, and a project chosen per request. Redirects are
    followed by hand, so each hop is checked."""

    def __init__(self, kit: Evalkit, keycloak: Keycloak, username: str) -> None:
        self.kit = kit
        self.keycloak = keycloak
        self.username = username
        self.last_callback = ""
        self.http = httpx2.Client(timeout=30)
        # httpx copies a client's jar for every request, which would drop the
        # policy, so the browser keeps its own jar and applies it to each request.
        self.cookies = httpx2.Cookies()
        self.cookies.jar.set_policy(LoopbackCookies())

    def close(self) -> None:
        self.http.close()

    def send(self, method: str, url: str, **kw: Any) -> httpx2.Response:
        request = self.http.build_request(method, url, **kw)
        # The client's own jar would set a Cookie header first; only ours counts.
        self.http.cookies.clear()
        request.headers.pop("cookie", None)
        self.cookies.set_cookie_header(request)
        response = self.http.send(request)
        self.cookies.extract_cookies(response)
        return response

    def sign_in(self) -> httpx2.Response:
        """Through Keycloak's login form, as a person would; the response is
        evalkit's answer at the end of the redirects."""
        start = self.send("GET", f"{self.kit.base}/auth/login", params={"next": "/v1/me"})
        assert start.status_code == 302, start.text
        location = start.headers["location"]
        assert location.startswith(f"{self.keycloak.issuer}/protocol/openid-connect/auth?")
        query = parse_qs(urlsplit(location).query)
        assert query["code_challenge_method"] == ["S256"]
        assert query["nonce"]
        assert query["state"]
        page = self.send("GET", location)
        if page.status_code == 200:  # no Keycloak session yet: fill the form
            form = _FORM.search(page.text)
            assert form, visible_text(page.text)
            page = self.send(
                "POST",
                html.unescape(form.group(1)),
                data={"username": self.username, "password": PASSWORDS[self.username]},
            )
        assert page.status_code == 302, visible_text(page.text)
        back = page.headers["location"]
        assert back.startswith(f"{self.kit.base}/auth/callback?"), back
        self.last_callback = back
        return self.send("GET", back)

    def headers(self, project: str | None, method: str) -> dict[str, str]:
        out = {} if project is None else {"Evalkit-Project": project}
        if method not in ("GET", "HEAD"):
            out["Origin"] = self.kit.base
        return out

    def call(
        self, method: str, path: str, project: str | None = None, **kw: Any
    ) -> httpx2.Response:
        headers = {**self.headers(project, method), **kw.pop("headers", {})}
        return self.send(method, f"{self.kit.base}{path}", headers=headers, **kw)


@pytest.fixture
def browsers(evalkit: Evalkit, keycloak: Keycloak) -> Iterator[dict[str, Browser]]:
    made = {name: Browser(evalkit, keycloak, name) for name in PASSWORDS}
    yield made
    for b in made.values():
        b.close()


def dataset(*answers: str) -> str:
    return "\n".join(
        json.dumps({"id": f"c{i:02d}", "input": {"q": f"say {a}"}, "expected": a})
        for i, a in enumerate(answers)
    )


def run_config() -> dict[str, Any]:
    return {
        "label": "budgeted",
        "dataset": {"name": "words"},
        "target": {
            "type": "prompt",
            "provider": "fakeai",
            "model": MODEL,
            "template": "Repeat the last word: {{ q }}",
            "max_tokens": 4,
        },
        "scorers": [{"type": "exact"}],
        # One case at a time: the run pauses only when no further call fits.
        "options": {"concurrency": 1},
    }


def wait_run(b: Browser, run_id: str, project: str, statuses: tuple[str, ...]) -> dict[str, Any]:
    def done() -> dict[str, Any] | None:
        body: dict[str, Any] = b.call("GET", f"/v1/runs/{run_id}", project).json()
        return body if body["status"] in statuses else None

    found: dict[str, Any] = until(done, 120, f"run {run_id} to reach {statuses}")
    return found


def results(b: Browser, run_id: str, project: str) -> list[dict[str, Any]]:
    page = b.call("GET", f"/v1/runs/{run_id}/results", project, params={"limit": 500})
    assert page.status_code == 200, page.text
    return list(page.json()["results"])


@dataclass
class Team:
    """Everything the phases share: the servers, the three browsers, and what
    one phase leaves for the next."""

    evalkit: Evalkit
    keycloak: Keycloak
    model: ModelServer
    ann: Browser
    bob: Browser
    carol: Browser
    version: int = 0
    bob_id: str = ""

    def me(self, b: Browser, project: str) -> httpx2.Response:
        return b.call("GET", "/v1/me", project)

    def projects(self, b: Browser, asked_in: str = "search") -> list[str]:
        got = b.call("GET", "/v1/projects", asked_in)
        assert got.status_code == 200, got.text
        return [p["slug"] for p in got.json()["projects"]]

    def operator(self, method: str, path: str, project: str | None = None) -> httpx2.Response:
        headers = {"Authorization": f"Bearer {OPERATOR}"}
        if project is not None:
            headers["Evalkit-Project"] = project
        return httpx2.request(method, f"{self.evalkit.base}{path}", headers=headers)

    def with_key(self, token: str) -> httpx2.Response:
        return httpx2.get(
            f"{self.evalkit.base}/v1/me", headers={"Authorization": f"Bearer {token}"}
        )


def sign_in_phase(t: Team) -> None:
    ann, bob, carol = t.ann, t.bob, t.carol
    for b in (ann, bob, carol):
        landed = b.sign_in()
        assert landed.status_code == 303, landed.text
        assert landed.headers["location"] == "/v1/me"
        cookie = landed.headers["set-cookie"]
        assert "evalkit_session=es_" in cookie
        assert "httponly" in cookie.lower()
        assert "samesite=lax" in cookie.lower()

    # A callback is good once, and only in the browser that started the login.
    replayed = bob.send("GET", bob.last_callback)
    assert replayed.status_code == 401
    assert replayed.json()["error"]["code"] == "unauthenticated"
    started = carol.send("GET", f"{t.evalkit.base}/auth/login")
    assert started.status_code == 302
    page = carol.send("GET", started.headers["location"])
    assert page.status_code == 302  # Keycloak remembers Carol
    stolen = bob.send("GET", page.headers["location"])
    assert stolen.status_code == 401
    assert "evalkit_session" not in stolen.headers.get("set-cookie", "")

    assert t.me(ann, "search").json()["role"] == "admin"
    assert t.me(ann, "search").json()["user"]["email"] == "ann@example.com"
    assert t.me(ann, "search").json()["session"]["issuer"] == t.keycloak.issuer
    assert t.me(bob, "search").json()["role"] == "editor"
    assert t.me(carol, "support").json()["role"] == "admin"
    for b, outside in ((ann, "support"), (bob, "support"), (carol, "search"), (bob, "default")):
        refused = t.me(b, outside)
        assert refused.status_code == 403, (b.username, outside, refused.text)
        assert refused.json()["error"]["code"] == "permission_denied"
    assert t.projects(ann) == ["search"]
    assert t.projects(bob) == ["search"]

    # The operator sees every project; Carol, linked by her verified email,
    # is the same person the operator added before she signed in.
    every = t.operator("GET", "/v1/projects").json()["projects"]
    assert sorted(p["slug"] for p in every) == ["default", "search", "support"]
    members = t.operator("GET", "/v1/members", "support").json()["members"]
    assert [(m["user"]["email"], m["role"]) for m in members] == [("carol@example.com", "admin")]
    assert members[0]["user"]["id"] == t.me(carol, "support").json()["user"]["id"]

    # A write with the cookie but not from evalkit's own pages.
    forged = bob.call(
        "POST",
        "/v1/datasets/words",
        "search",
        content=dataset("x"),
        headers={"Origin": "https://elsewhere.example"},
    )
    assert forged.status_code == 403
    no_origin = bob.send(
        "POST",
        f"{t.evalkit.base}/v1/datasets/words",
        content=dataset("x"),
        headers={"Evalkit-Project": "search"},
    )
    assert no_origin.status_code == 403


def two_projects_phase(t: Team) -> None:
    bob, carol = t.bob, t.carol
    words = [f"w{i}" for i in range(CASES)]
    imported = bob.call("POST", "/v1/datasets/words", "search", content=dataset(*words))
    assert imported.status_code == 201, imported.text
    t.version = version = imported.json()["version"]
    assert bob.call("GET", f"/v1/datasets/words/versions/{version}", "search").status_code == 200
    hidden = carol.call("GET", f"/v1/datasets/words/versions/{version}", "support")
    assert hidden.status_code == 404
    assert carol.call("GET", "/v1/datasets", "support").json()["datasets"] == []
    # The same name in support is a dataset of its own, with its own numbering.
    own = carol.call("POST", "/v1/datasets/words", "support", content=dataset("other"))
    assert own.status_code == 201
    assert own.json()["version"] == version
    assert own.json()["content_hash"] != imported.json()["content_hash"]

    def words_in(b: Browser, project: str) -> int:
        got = b.call("GET", f"/v1/datasets/words/versions/{version}", project)
        return int(got.json()["case_count"])

    assert words_in(bob, "search") == CASES
    assert words_in(carol, "support") == 1


def roles_phase(t: Team) -> None:
    denied = t.bob.call("PUT", "/v1/budget", "search", json={"monthly_usd": 100})
    assert denied.status_code == 403
    assert denied.json()["error"]["message"] == "budget:admin is not granted to editor"
    set_limit = t.ann.call("PUT", "/v1/budget", "search", json={"monthly_usd": MONTHLY_USD})
    assert set_limit.status_code == 200, set_limit.text
    assert set_limit.json()["limits"]["monthly_usd"] == MONTHLY_USD


def budget_phase(t: Team) -> None:
    ann, bob, carol = t.ann, t.bob, t.carol
    started = bob.call("POST", "/v1/runs", "search", json=run_config())
    assert started.status_code == 202, started.text
    run_id = started.json()["run_id"]
    paused = wait_run(bob, run_id, "search", ("paused_budget", "completed", "failed"))
    assert paused["status"] == "paused_budget", paused
    assert "budget" in (paused.get("error") or "")
    paid = t.model.count()
    assert 0 < paid < CASES
    assert len(results(bob, run_id, "search")) == paid  # one result per paid call
    month = bob.call("GET", "/v1/budget", "search").json()["month"]
    assert month["spent_usd"] <= MONTHLY_USD
    assert month["reserved_usd"] == 0
    assert month["calls"] == paid
    assert month["refused"] >= 1
    # Support's budget is its own.
    assert carol.call("GET", "/v1/budget", "support").json()["month"]["calls"] == 0
    assert carol.call("GET", f"/v1/runs/{run_id}", "support").status_code == 404

    # Resuming with the budget still spent pauses again before any call.
    again = bob.call("POST", f"/v1/runs/{run_id}/resume", "search")
    assert again.status_code == 202, again.text
    repaused = wait_run(bob, run_id, "search", ("paused_budget", "completed"))
    assert repaused["status"] == "paused_budget"
    assert t.model.count() == paid

    assert ann.call("PUT", "/v1/budget", "search", json={"monthly_usd": None}).status_code == 200
    resumed = bob.call("POST", f"/v1/runs/{run_id}/resume", "search")
    assert resumed.status_code == 202, resumed.text
    finished = wait_run(bob, run_id, "search", ("completed", "failed", "paused_budget"))
    assert finished["status"] == "completed", finished
    assert t.model.count() == CASES  # no case was called twice
    assert len(results(bob, run_id, "search")) == CASES
    assert finished["metrics"][0]["mean"] == 1.0
    assert bob.call("GET", "/v1/budget", "search").json()["month"]["calls"] == CASES


def role_changes_phase(t: Team) -> None:
    ann, bob, carol = t.ann, t.bob, t.carol
    t.bob_id = bob_id = t.me(bob, "search").json()["user"]["id"]
    added = carol.call(
        "POST", "/v1/members", "support", json={"email": "bob@example.com", "role": "viewer"}
    )
    assert added.status_code == 201, added.text
    assert added.json()["user"]["id"] == bob_id  # the person who signed in, not a new one
    assert t.me(bob, "support").json()["role"] == "viewer"
    assert bob.call("GET", "/v1/datasets", "support").status_code == 200
    note = dataset("n")
    assert bob.call("POST", "/v1/datasets/notes", "support", content=note).status_code == 403
    promoted = carol.call("PUT", f"/v1/members/{bob_id}", "support", json={"role": "editor"})
    assert promoted.status_code == 200
    assert bob.call("POST", "/v1/datasets/notes", "support", content=note).status_code == 201
    assert sorted(t.projects(bob)) == ["search", "support"]

    # In a project the provider manages, an admin's change lasts until the
    # person's next sign-in, which follows their groups again.
    demoted = ann.call("PUT", f"/v1/members/{bob_id}", "search", json={"role": "viewer"})
    assert demoted.status_code == 200
    assert t.me(bob, "search").json()["role"] == "viewer"
    assert bob.call("POST", "/v1/datasets/more", "search", content=note).status_code == 403
    assert bob.sign_in().status_code == 303  # Keycloak remembers him: no form this time
    assert t.me(bob, "search").json()["role"] == "editor"

    # The provider's admin takes Bob out of search-team.
    t.keycloak.leave_group("bob", "search-team")
    assert t.me(bob, "search").json()["role"] == "editor"  # until he signs in again
    assert bob.sign_in().status_code == 303
    assert t.me(bob, "search").status_code == 403
    assert t.me(bob, "support").json()["role"] == "editor"  # evalkit's own, kept
    assert t.projects(bob, "support") == ["support"]


def revocation_phase(t: Team) -> None:
    ann, bob, carol = t.ann, t.bob, t.carol
    issued = bob.call("POST", "/v1/keys", "support", json={"name": "laptop", "days": 1})
    assert issued.status_code == 201, issued.text
    token = issued.json()["token"]
    assert t.with_key(token).json()["role"] == "editor"
    signed_out = bob.call("POST", "/auth/logout")
    assert signed_out.json() == {"signed_out": True}
    assert t.me(bob, "support").status_code == 401
    assert t.with_key(token).status_code == 200
    removed = carol.call("DELETE", f"/v1/members/{t.bob_id}", "support")
    assert removed.status_code == 200, removed.text
    assert t.with_key(token).status_code == 401

    t.evalkit.cli("user", "disable", "ann@example.com")
    assert t.me(ann, "search").status_code == 401
    t.evalkit.cli("user", "enable", "ann@example.com")
    assert t.me(ann, "search").status_code == 401  # a session ended stays ended
    assert ann.sign_in().status_code == 303
    assert t.me(ann, "search").json()["role"] == "admin"


def audit_phase(t: Team) -> None:
    def log(b: Browser, project: str) -> list[dict[str, Any]]:
        got = b.call("GET", "/v1/audit", project, params={"limit": 500})
        assert got.status_code == 200, got.text
        return list(got.json()["entries"])

    search_log = log(t.ann, "search")
    support_log = log(t.carol, "support")
    assert {e["project"] for e in search_log} == {t.me(t.ann, "search").json()["project"]}
    assert {e["project"] for e in support_log} == {t.me(t.carol, "support").json()["project"]}

    def done(entries: list[dict[str, Any]], who: str, action: str) -> int:
        return sum(1 for e in entries if e["actor"]["name"] == who and e["action"] == action)

    assert done(search_log, "ann@example.com", "PUT /v1/budget") == 2
    assert done(search_log, "bob@example.com", "POST /v1/datasets/{name}") == 1
    assert done(search_log, "bob@example.com", "POST /v1/runs") == 1
    assert done(search_log, "bob@example.com", "POST /v1/runs/{run_id}/resume") == 2
    assert done(search_log, "ann@example.com", "PUT /v1/members/{user_id}") == 1
    # Sign-ins that changed Bob's role in search: back to editor, then out.
    sign_ins = [
        e for e in search_log if e["via"] == "sign-in" and e["actor"]["name"] == "bob@example.com"
    ]
    assert len(sign_ins) >= 3  # joining, the role restored, and leaving
    assert any(
        "memberships" in e["changes"] and e["changes"]["memberships"]["delete"] for e in sign_ins
    )
    assert done(support_log, "carol@example.com", "POST /v1/members") == 1
    assert done(support_log, "carol@example.com", "PUT /v1/members/{user_id}") == 1
    assert done(support_log, "carol@example.com", "DELETE /v1/members/{user_id}") == 1
    assert done(support_log, "bob@example.com", "POST /v1/keys") == 1
    assert done(support_log, "bob@example.com", "POST /v1/datasets/{name}") == 1
    # Nothing done in one project is in the other's log.
    assert done(support_log, "ann@example.com", "PUT /v1/budget") == 0
    assert done(search_log, "carol@example.com", "POST /v1/members") == 0
    # Reads are never audited.
    assert not [e for e in search_log + support_log if e["action"].startswith("GET ")]


def test_two_projects_sign_in_roles_revocation_and_a_budget_pause(
    evalkit: Evalkit, keycloak: Keycloak, model_server: ModelServer, browsers: dict[str, Browser]
) -> None:
    team = Team(
        evalkit, keycloak, model_server, browsers["ann"], browsers["bob"], browsers["carol"]
    )
    sign_in_phase(team)
    two_projects_phase(team)
    roles_phase(team)
    budget_phase(team)
    role_changes_phase(team)
    revocation_phase(team)
    audit_phase(team)
