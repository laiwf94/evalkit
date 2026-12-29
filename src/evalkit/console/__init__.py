"""The web console: evalkit in a browser, under ``/console``.

Pages are rendered on the server from Jinja2 templates
(``evalkit/console/templates``) with autoescaping on for every template, so
text from datasets, prompts, traces or an identity provider is always shown
as text. Every page works without JavaScript: links navigate and forms
submit. The vendored htmx (``evalkit.console.assets``) only makes that
smoother, by swapping the page body in place instead of reloading
(``hx-boost``).

**Who.** With sign-in configured (``EVALKIT_OIDC_FILE``) a browser uses its
sign-in session (``evalkit.oidc``); a browser without one is sent to
``/auth/login`` and comes back to the page it asked for. Without
authentication (a loopback server with no tokens) the browser is the
operator, as an API request without a token is. A server with API tokens but
no sign-in has no way to know a browser, so the console answers 401 there.

**Projects.** A page about one project names it in its path,
``/console/p/<slug or id>/...``, because a plain link cannot send a header.
A project the caller is not a member of is "not found", exactly as it is for
the API; the operator sees every project. The permission each page needs is
in ``evalkit.authz.CONSOLE_ROUTES``.

**Safety.** ``evalkit.console.security``: a strict Content Security Policy
on every response, and a CSRF token plus same-origin checks on every change.
Errors under ``/console`` are pages, not JSON (:func:`error_page`).
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast
from urllib.parse import parse_qs, urlencode

from fastapi import Request, Response
from fastapi.responses import HTMLResponse, RedirectResponse
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from sqlalchemy import distinct, func, select
from sqlalchemy.orm import Session

from evalkit import audit
from evalkit.accounts import UserInfo
from evalkit.annotation import ANNOTATOR_PATTERN
from evalkit.authz import (
    OPERATOR_PERMISSIONS,
    ROLE_PERMISSIONS,
    Permission,
    Role,
    console_permission_for,
)
from evalkit.console import charts, diffs
from evalkit.console.assets import FILES, HTMX_FILE, SCRIPT_FILE, Asset
from evalkit.console.security import (
    CSRF_COOKIE,
    CSRF_FIELD,
    CSRF_HEADER,
    SECURITY_HEADERS,
    csrf_token,
    csrf_valid,
    new_secret,
    origin_of,
    same_origin,
)
from evalkit.db.models import (
    AnnotationQueue,
    Dataset,
    Membership,
    Project,
    Prompt,
    Run,
    Trace,
)
from evalkit.db.scoped import ALL_PROJECTS, find_project, using
from evalkit.oidc import SESSION_COOKIE, authenticate_session, revoke_session

if TYPE_CHECKING:
    from evalkit.api import Services

PREFIX: Final = "/console"
TEMPLATES: Final = Path(__file__).parent / "templates"
# A console form is a few fields; anything larger is not one of ours.
MAX_FORM_BYTES: Final = 64 * 1024
# Statuses a run is still working in, for the overview's "active" count.
ACTIVE_RUN_STATUSES: Final = ("pending", "queued", "running")

_STATUS_TITLES: Final[Mapping[int, str]] = {
    400: "That request is not valid",
    401: "Sign-in needed",
    403: "Not allowed",
    404: "Not found",
    405: "Not allowed here",
    409: "Conflict",
    412: "Not possible right now",
    413: "Too large",
    415: "Unsupported",
    500: "Something went wrong",
    503: "Unavailable",
}

# Pages may want htmx to do nothing the Content Security Policy forbids:
# no eval (hx-on, js: values), no injected <style> for indicators, no
# <script> tags in swapped content, and requests to evalkit only.
HTMX_CONFIG: Final[Mapping[str, Any]] = {
    "allowEval": False,
    "allowScriptTags": False,
    "includeIndicatorStyles": False,
    "selfRequestsOnly": True,
    "historyCacheSize": 0,
    "refreshOnHistoryMiss": True,
    # A 4xx or 5xx page is still a page: swap it in, as a browser without
    # htmx would show it, rather than leave the old page looking current.
    "responseHandling": [
        {"code": "204", "swap": False},
        {"code": "[23]..", "swap": True},
        {"code": "[45]..", "swap": True, "error": True},
    ],
}

env = Environment(
    loader=FileSystemLoader(TEMPLATES),
    autoescape=True,
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
    auto_reload=False,
)
env.globals["assets"] = FILES
env.globals["htmx"] = FILES[HTMX_FILE]
env.globals["script"] = FILES[SCRIPT_FILE]
env.globals["htmx_config"] = HTMX_CONFIG
env.globals["charts"] = charts
env.globals["diff_limit"] = diffs.MAX_CHARS


@dataclass(frozen=True)
class Viewer:
    """Who is looking: the operator (``user`` None) or a signed-in user, with
    the session cookie that proves it (the browser's CSRF secret)."""

    user: UserInfo | None
    session_token: str | None = None

    @property
    def operator(self) -> bool:
        return self.user is None

    @property
    def display(self) -> str:
        if self.user is None:
            return "operator"
        return self.user.name or self.user.email or self.user.id


@dataclass(frozen=True)
class ProjectView:
    id: str
    slug: str
    name: str
    role: str  # "operator" for the operator

    @property
    def url(self) -> str:
        return f"{PREFIX}/p/{self.slug}"


class _Page(Exception):  # noqa: N818 - control flow, not an error
    """Stop handling and answer with ``response``."""

    def __init__(self, response: Response) -> None:
        super().__init__("page")
        self.response = response


def _services(request: Request) -> Services:
    return cast("Services", request.app.state.services)


def harden(response: Response) -> Response:
    for name, value in SECURITY_HEADERS.items():
        response.headers[name] = value
    return response


def wants_page(request: Request) -> bool:
    """Whether an error for this request should be a console page."""
    path = request.url.path
    return path == PREFIX or path.startswith(PREFIX + "/")


def _own_origin(svc: Services, request: Request) -> str:
    config = svc.settings.oidc
    return config.origin if config is not None else origin_of(str(request.base_url))


def _csrf_secret(request: Request, viewer: Viewer | None) -> tuple[str, bool]:
    """The browser's CSRF secret, and whether it is new (and must be set)."""
    if viewer is not None and viewer.session_token:
        return viewer.session_token, False
    existing = request.cookies.get(CSRF_COOKIE)
    if existing and 20 <= len(existing) <= 128:
        return existing, False
    return new_secret(), True


def render(
    request: Request,
    template: str,
    context: Mapping[str, Any],
    *,
    viewer: Viewer | None,
    status: int = 200,
) -> HTMLResponse:
    svc = _services(request)
    secret, fresh = _csrf_secret(request, viewer)
    body = env.get_template(template).render(
        {
            "viewer": viewer,
            "project": None,
            "page": None,
            "csrf": csrf_token(secret),
            "csrf_field": CSRF_FIELD,
            "can_sign_out": viewer is not None and viewer.session_token is not None,
            "request_id": str(getattr(request.state, "request_id", "")),
            **context,
        }
    )
    response = HTMLResponse(body, status_code=status)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Vary"] = "Cookie, HX-Request"
    if fresh:
        config = svc.settings.oidc
        response.set_cookie(
            CSRF_COOKIE,
            secret,
            path=PREFIX,
            httponly=True,
            samesite="strict",
            secure=config.secure_cookies if config is not None else request.url.scheme == "https",
        )
    return cast(HTMLResponse, harden(response))


def error_page(request: Request, status: int, message: str) -> Response:
    """An error under ``/console``, as a page. A 401 offers sign-in when it
    is configured."""
    sign_in = None
    if status == 401 and _services(request).oidc is not None:
        sign_in = _login_url(request)
    return render(
        request,
        "error.html",
        {
            "status": status,
            "title": _STATUS_TITLES.get(status, "Error"),
            "message": message,
            "sign_in": sign_in,
        },
        viewer=None,
        status=status,
    )


def _login_url(request: Request) -> str:
    path = request.url.path
    if request.method == "GET" and request.url.query:
        path += "?" + request.url.query
    if not wants_page(request) or request.method != "GET":
        path = PREFIX
    return "/auth/login?" + urlencode({"next": path})


def _sign_in_needed(request: Request) -> Response:
    """Send a browser without a session to sign in. An htmx request cannot
    follow a redirect to the identity provider, so it is told to load the
    sign-in page itself."""
    url = _login_url(request)
    if request.headers.get("hx-request") == "true":
        response = Response(status_code=401, headers={"HX-Redirect": url})
        return harden(response)
    if request.method != "GET":
        return error_page(request, 401, "Your session has ended. Sign in again.")
    response = RedirectResponse(url, status_code=303)
    response.headers["Cache-Control"] = "no-store"
    return harden(response)


async def viewer_of(request: Request) -> Viewer:
    """The browser's viewer, or a :class:`_Page` that signs it in."""
    svc = _services(request)
    config = svc.settings.oidc
    if config is None:
        if svc.settings.auth_enabled:
            raise _Page(
                error_page(
                    request,
                    401,
                    "The console needs sign-in, and this server has none configured. "
                    "An operator can set EVALKIT_OIDC_FILE to turn it on.",
                )
            )
        return Viewer(None)
    cookie = request.cookies.get(SESSION_COOKIE)
    if not cookie:
        raise _Page(_sign_in_needed(request))

    def check() -> UserInfo | None:
        with using(ALL_PROJECTS), svc.sessions() as session:
            found = authenticate_session(session, cookie, config)
            session.commit()
            return None if found is None else found[0]

    user = await asyncio.to_thread(check)
    if user is None:
        raise _Page(_sign_in_needed(request))
    return Viewer(user, cookie)


def _project_view(session: Session, viewer: Viewer, ref: str) -> ProjectView | None:
    """The project ``ref`` names, if the viewer may see it."""
    if len(ref) > 64:
        return None
    found = find_project(session, ref)
    if found is None:
        return None
    if viewer.user is None:
        return ProjectView(found.id, found.slug, found.name, "operator")
    member = session.get(Membership, (found.id, viewer.user.id))
    if member is None:
        return None
    return ProjectView(found.id, found.slug, found.name, member.role)


def _permissions(project: ProjectView) -> frozenset[Permission]:
    if project.role == "operator":
        return OPERATOR_PERMISSIONS
    return ROLE_PERMISSIONS[Role(project.role)]


def can(project: ProjectView, permission: Permission) -> bool:
    """Whether the viewer's role in ``project`` grants ``permission``: what a
    page uses to decide which forms to offer. The route still checks."""
    return permission in _permissions(project)


def annotator_of(viewer: Viewer) -> str:
    """The name the viewer's labels are recorded under: the operator is
    ``operator``, a person their e-mail address (the name they would give the
    API), or ``user-<id>`` when they have no address an annotator name allows."""
    if viewer.user is None:
        return "operator"
    email = viewer.user.email or ""
    if ANNOTATOR_PATTERN.fullmatch(email):
        return email
    return f"user-{viewer.user.id}"[:128]


def actor_of(viewer: Viewer) -> audit.Actor:
    if viewer.user is None:
        return audit.OPERATOR
    user = viewer.user
    return audit.Actor(user.kind, user.email or user.name, user.id)


@contextmanager
def changing(request: Request, viewer: Viewer) -> Iterator[None]:
    """Audit every transaction committed inside as the viewer's, made in the
    console by this route."""
    route = getattr(request.scope.get("route"), "path", request.url.path)
    context = audit.Context(
        actor_of(viewer),
        "console",
        f"{request.method} {route}",
        str(getattr(request.state, "request_id", "")),
    )
    with audit.acting(context):
        yield


def see_other(url: str) -> Response:
    """After a change, send the browser to the page that shows it (303), so a
    reload or the back button never repeats the change."""
    response = RedirectResponse(url, status_code=303)
    response.headers["Cache-Control"] = "no-store"
    return harden(response)


async def open_project(request: Request, viewer: Viewer, ref: str) -> ProjectView:
    """The project in the page's path, checked against the route's permission.
    Unknown, and not a member, are both 404: a page never says whether a
    project the viewer cannot see exists."""
    svc = _services(request)

    def find() -> ProjectView | None:
        with using(ALL_PROJECTS), svc.sessions() as session:
            return _project_view(session, viewer, ref)

    project = await asyncio.to_thread(find)
    if project is None:
        raise _Page(error_page(request, 404, f"There is no project {ref!r} you can see."))
    route = getattr(request.scope.get("route"), "path", "")
    permission = console_permission_for(request.method, route)
    if permission is None or permission not in _permissions(project):
        raise _Page(
            error_page(
                request,
                403,
                f"Your role in {project.slug}, {project.role}, cannot open this page.",
            )
        )
    return project


async def read_form(request: Request, viewer: Viewer) -> dict[str, str]:
    """The fields of a change, after the CSRF and origin checks. Each field
    keeps its first value."""
    return {name: values[0] for name, values in (await read_form_lists(request, viewer)).items()}


async def read_form_lists(request: Request, viewer: Viewer) -> dict[str, list[str]]:
    """The fields of a change, after the CSRF and origin checks, with every
    value of a field that repeats (a list of checkboxes)."""
    svc = _services(request)
    if not same_origin(request.headers, _own_origin(svc, request)):
        raise _Page(error_page(request, 403, "This change did not come from evalkit's own pages."))
    body = await request.body()
    if len(body) > MAX_FORM_BYTES:
        raise _Page(error_page(request, 413, "This form is larger than any console form."))
    fields: dict[str, list[str]] = {}
    if body:
        kind = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if kind != "application/x-www-form-urlencoded":
            raise _Page(error_page(request, 415, "Send this form as a web form."))
        try:
            parsed = parse_qs(
                body.decode("utf-8"), keep_blank_values=True, strict_parsing=True, max_num_fields=64
            )
        except (UnicodeDecodeError, ValueError):
            raise _Page(error_page(request, 400, "This form could not be read.")) from None
        fields = dict(parsed)
    secret, _ = _csrf_secret(request, viewer)
    given = fields.pop(CSRF_FIELD, None)
    token = (given[0] if given else None) or request.headers.get(CSRF_HEADER)
    if not csrf_valid(secret, token):
        raise _Page(
            error_page(
                request, 403, "This form has expired or did not come from evalkit. Reload the page."
            )
        )
    return fields


# Pages -----------------------------------------------------------------------


async def home(request: Request) -> Response:
    """The caller's projects."""
    try:
        viewer = await viewer_of(request)
    except _Page as page:
        return page.response
    svc = _services(request)

    def load() -> list[ProjectView]:
        with using(ALL_PROJECTS), svc.sessions() as session:
            if viewer.user is None:
                rows = session.scalars(select(Project).order_by(Project.slug))
                return [ProjectView(p.id, p.slug, p.name, "operator") for p in rows]
            pairs = session.execute(
                select(Project, Membership.role)
                .join(Membership, Membership.project_id == Project.id)
                .where(Membership.user_id == viewer.user.id)
                .order_by(Project.slug)
            )
            return [ProjectView(p.id, p.slug, p.name, role) for p, role in pairs]

    projects = await asyncio.to_thread(load)
    return render(request, "home.html", {"projects": projects}, viewer=viewer)


@dataclass(frozen=True)
class Overview:
    datasets: int
    dataset_versions: int
    runs: int
    active_runs: int
    prompts: int
    queues: int
    traces: int


def overview(session: Session, project_id: str) -> Overview:
    """Counts of what the project holds. ``session`` is scoped to it; the
    explicit filters say the same again."""

    def count(*columns: Any, where: Any = None) -> int:
        statement = select(*columns)
        if where is not None:
            statement = statement.where(where)
        return int(session.scalar(statement) or 0)

    return Overview(
        datasets=count(func.count(distinct(Dataset.name)), where=Dataset.project_id == project_id),
        dataset_versions=count(func.count(Dataset.id), where=Dataset.project_id == project_id),
        runs=count(func.count(Run.id), where=Run.project_id == project_id),
        active_runs=count(
            func.count(Run.id),
            where=(Run.project_id == project_id) & Run.status.in_(ACTIVE_RUN_STATUSES),
        ),
        prompts=count(func.count(Prompt.id), where=Prompt.project_id == project_id),
        queues=count(
            func.count(AnnotationQueue.id), where=AnnotationQueue.project_id == project_id
        ),
        traces=count(func.count(distinct(Trace.trace_id)), where=Trace.project_id == project_id),
    )


async def project_page(request: Request, project: str) -> Response:
    """A project's overview: what it holds, and what the viewer's role may do."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
    except _Page as page:
        return page.response
    svc = _services(request)

    def load() -> Overview:
        with using(found.id), svc.sessions() as session:
            return overview(session, found.id)

    counts = await asyncio.to_thread(load)
    return render(
        request,
        "project.html",
        {
            "project": found,
            "page": "overview",
            "counts": counts,
            "permissions": sorted(str(p) for p in _permissions(found)),
        },
        viewer=viewer,
    )


async def sign_out(request: Request) -> Response:
    """End this browser's session, after the CSRF check, and say so."""
    svc = _services(request)
    config = svc.settings.oidc
    cookie = request.cookies.get(SESSION_COOKIE)
    viewer = Viewer(None, cookie or None)
    try:
        await read_form(request, viewer)
    except _Page as page:
        return page.response
    ended = False
    if cookie:

        def end() -> bool:
            with using(ALL_PROJECTS), svc.sessions() as session:
                done = revoke_session(session, cookie)
                session.commit()
                return done

        context = audit.Context(
            audit.Actor("person", "session holder"),
            "sign-in",
            "sign out in the console",
            str(getattr(request.state, "request_id", "")),
        )
        with audit.acting(context):
            ended = await asyncio.to_thread(end)
    response = render(request, "signed_out.html", {"ended": ended}, viewer=None)
    if config is not None:
        response.delete_cookie(
            SESSION_COOKIE, path="/", httponly=True, secure=config.secure_cookies, samesite="lax"
        )
    return response


async def static_file(request: Request, name: str) -> Response:
    asset: Asset | None = FILES.get(name)
    if asset is None:
        return error_page(request, 404, "There is no such file.")
    current = request.query_params.get("v") == asset.version
    headers = {
        "ETag": asset.etag,
        "Cache-Control": "public, max-age=31536000, immutable" if current else "no-cache",
    }
    if request.headers.get("if-none-match") == asset.etag:
        return harden(Response(status_code=304, headers=headers))
    return harden(Response(asset.body, media_type=asset.content_type, headers=headers))


__all__ = [
    "HTMX_CONFIG",
    "PREFIX",
    "Overview",
    "ProjectView",
    "Viewer",
    "actor_of",
    "annotator_of",
    "can",
    "changing",
    "error_page",
    "harden",
    "overview",
    "read_form",
    "read_form_lists",
    "render",
    "see_other",
    "viewer_of",
    "wants_page",
]
