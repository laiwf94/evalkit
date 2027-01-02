"""HTTP API: datasets, prompts, runs and comparisons for a team sharing one
evaluation store.

Every ``/v1`` route takes ``Authorization: Bearer <token>``: an operator token
from ``EVALKIT_API_TOKENS``, or a user's API key (``evalkit.accounts``), which
acts in its own project with its user's role there. With ``EVALKIT_OIDC_FILE``
a browser signs in at ``/auth/login`` (``evalkit.oidc``) and its session
cookie acts as its user, in the request's project, with their role there; a
cookie request that changes something must come from evalkit's own origin.
``POST /auth/logout`` ends the session. Each route needs one
permission (``evalkit.authz``), and a role that lacks it gets
``permission_denied``. Without tokens or ``EVALKIT_REQUIRE_AUTH`` the server
refuses to listen on anything but a loopback address, and a request without a
key acts as the operator. Errors have one shape with stable codes:

    {"error": {"code": "invalid_argument", "message": "...", "request_id": "..."}}

invalid_argument 400, unauthenticated 401, permission_denied 403, not_found
404, conflict 409, failed_precondition 412, payload_too_large 413,
unsupported_media_type 415, internal 500, unavailable 503.

Every ``/v1`` request works in one project (``evalkit.db.scoped``), named by
slug or id in the ``Evalkit-Project`` header (the ``default`` project when it
is absent; an unknown project is ``not_found``). An API key carries its
project, so a request with a key needs no header, and a header naming another
project is ``permission_denied``. Ids of another project's datasets, runs,
prompts and queues are simply not found.

``POST /v1/traces`` is an OTLP/HTTP trace receiver for JSON bodies
(``evalkit.otlp``, ``evalkit.traces``); point an OpenTelemetry exporter's
traces endpoint at it with the same bearer token.

Submitted runs go into the run queue as ``queued``. Worker daemons
(``evalkit worker``) execute them, and so does a worker inside this process
with ``EVALKIT_MAX_ACTIVE_RUNS`` slots (0 makes this process only accept runs).
On shutdown the embedded worker drains: its runs save their finished cases and
go back to the queue, where another worker, or this one after a restart, picks
them up.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import re
import time
import uuid
import zlib
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Annotated, Any, Literal, cast

import uvicorn
from fastapi import APIRouter, Depends, FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.routing import APIRoute
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, StrictStr
from sqlalchemy import Engine, and_, or_, select, text
from sqlalchemy.orm import Session, sessionmaker
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from evalkit import audit, budget, console, metrics, runqueue
from evalkit.accounts import (
    DEFAULT_KEY_DAYS,
    MAX_KEY_DAYS,
    SERVICE,
    Identity,
    KeyInfo,
    MemberInfo,
    UserInfo,
    add_person,
    change_role,
    create_service_account,
    find_user,
    get_key,
    issue_key,
    list_keys,
    list_members,
    looks_like_key,
    remove_member,
    revoke_key,
    role_of,
)
from evalkit.accounts import authenticate as authenticate_key
from evalkit.alerts import Dispatcher
from evalkit.annotation import STATUSES as TASK_STATUSES
from evalkit.annotation import (
    QueueSpec,
    adjudicate,
    agreement,
    claim_next,
    create_queue,
    export_labels,
    list_queues,
    list_tasks,
    queue_summary,
    skip,
    submit,
)
from evalkit.authz import Permission, Role, allows, check_routes, permission_for
from evalkit.config import ConfigError, GateRules, Settings
from evalkit.console import routes as console_routes
from evalkit.dataset_edits import (
    DatasetEdit,
    VersionInfo,
    apply_edit,
    dataset_log,
    diff_versions,
    lineage,
)
from evalkit.datasets import (
    get_dataset,
    import_dataset,
    list_datasets,
    load_cases,
    parse_jsonl,
    to_jsonl,
    validate_name,
)
from evalkit.db import make_engine, make_session_factory, upgrade
from evalkit.db.models import (
    DEFAULT_PROJECT,
    Dataset,
    Membership,
    Result,
    ResultStage,
    ResultStep,
    ResultTurn,
    Run,
    as_utc,
    utcnow,
)
from evalkit.db.scoped import ALL_PROJECTS, enter, using
from evalkit.drift import DriftWatcher
from evalkit.errors import EvalkitError, InvalidInputError, NotFoundError, PermissionDeniedError
from evalkit.frontier import matrix_report
from evalkit.generate import (
    STATUSES,
    approve,
    generation_info,
    list_drafts,
    list_generations,
    reject,
)
from evalkit.logs import configure_logging, log_context, scrubber
from evalkit.oidc import (
    LOGIN_COOKIE,
    SESSION_COOKIE,
    Claims,
    OidcClient,
    OidcConfig,
    OidcError,
    PendingLogin,
    SessionInfo,
    StartedLogin,
    authenticate_session,
    revoke_session,
    sign_in,
    start_login,
    take_login,
)
from evalkit.online import OnlineScorer
from evalkit.otlp import OtlpError, parse_export
from evalkit.power import DEFAULT_POWER, DEFAULT_SIMULATIONS
from evalkit.projects import ProjectInfo, list_projects
from evalkit.projects import resolve as resolve_project
from evalkit.promote import PromoteSpec, PromotionReport, preview, promote
from evalkit.prompts import (
    Resolved,
    diff,
    get_prompt,
    labels_of,
    list_prompts,
    move_label,
    push_version,
    resolve,
    validate_prompt_name,
    versions_of,
)
from evalkit.providers.anthropic import ClaudeClient
from evalkit.providers.registry import ANTHROPIC, ProviderRegistry
from evalkit.redaction import Redactor
from evalkit.report import compare_runs, plan_runs, samples_report, summarize
from evalkit.runner import Runner
from evalkit.runspec import RunConfig, RunOptions
from evalkit.traces import Ingestor
from evalkit.worker import Worker, listen_url

log = logging.getLogger("evalkit.api")

REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
STATUS_OF = {
    "invalid_argument": 400,
    "permission_denied": 403,
    "not_found": 404,
    "conflict": 409,
    "failed_precondition": 412,
}


def _error(status: int, code: str, message: str, request_id: str) -> JSONResponse:
    return JSONResponse(
        {"error": {"code": code, "message": message, "request_id": request_id}},
        status_code=status,
    )


def _request_id(scope: Scope) -> str:
    return str(scope.get("state", {}).get("request_id", ""))


class BodyLimit:
    """Rejects bodies over the limit before the app sees them: by Content-Length
    when it is given, otherwise by counting while reading. The body is read here
    and replayed to the app, so at most ``limit`` bytes are ever held."""

    def __init__(self, app: ASGIApp, limit: int) -> None:
        self.app = app
        self.limit = limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        incoming = headers.get(b"x-request-id", b"").decode("latin-1")
        request_id = incoming if REQUEST_ID.fullmatch(incoming) else uuid.uuid4().hex
        too_large = _error(
            413, "payload_too_large", f"body is larger than {self.limit} bytes", request_id
        )
        too_large.headers["X-Request-ID"] = request_id
        declared = headers.get(b"content-length")
        if declared is not None and (not declared.isdigit() or int(declared) > self.limit):
            await too_large(scope, receive, send)
            return
        chunks: list[bytes] = []
        size = 0
        while True:
            message = await receive()
            if message["type"] != "http.request":
                await self.app(scope, _replay([message]), send)
                return
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > self.limit:
                await too_large(scope, receive, send)
                return
            chunks.append(chunk)
            if not message.get("more_body", False):
                break
        body = {"type": "http.request", "body": b"".join(chunks), "more_body": False}
        await self.app(scope, _replay([body], then=receive), send)


def _replay(messages: list[Message], then: Receive | None = None) -> Receive:
    pending = list(messages)

    async def receive() -> Message:
        if pending:
            return pending.pop(0)
        if then is not None:
            return await then()
        return {"type": "http.disconnect"}

    return receive


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    baseline: str = Field(min_length=1, max_length=64)
    candidate: str = Field(min_length=1, max_length=64)
    alpha: float = Field(default=0.05, gt=0, lt=1)
    min_effect: float = Field(default=0.0, ge=0, le=1)
    metrics: list[str] | None = Field(default=None, max_length=32)
    # Compare even when a metric's judge differs between the runs.
    allow_judge_change: bool = False
    # Also compare inside each slice, and gate on the slice rules (``evalkit.slices``).
    slices: GateRules | None = None


class PlanRequest(BaseModel):
    """``POST /v1/plan``: sizes for a gate, from two pilot runs (``evalkit.power``)."""

    model_config = ConfigDict(extra="forbid")

    baseline: str = Field(min_length=1, max_length=64)
    candidate: str = Field(min_length=1, max_length=64)
    # The true change to detect for every metric, and per metric, in score units.
    effect: float | None = Field(default=None, gt=0, le=1)
    effects: dict[str, Annotated[float, Field(gt=0, le=1)]] = Field(
        default_factory=dict, max_length=32
    )
    alpha: float = Field(default=0.05, gt=0, lt=1)
    power: float = Field(default=DEFAULT_POWER, ge=0.5, lt=1)
    min_effect: float = Field(default=0.0, ge=0, le=1)
    metrics: list[str] | None = Field(default=None, max_length=32)
    cases: int | None = Field(default=None, ge=1, le=100_000_000)
    # Bounded so one request costs at most a few seconds of CPU.
    simulations: int = Field(default=DEFAULT_SIMULATIONS, ge=100, le=10_000)
    allow_judge_change: bool = False


def _iso(value: datetime | None) -> str | None:
    return as_utc(value).isoformat() if value else None


def _dataset_json(ds: Dataset, session: Session | None = None) -> dict[str, Any]:
    parent = None
    if ds.parent_id is not None and session is not None:
        found = session.get(Dataset, ds.parent_id)
        parent = None if found is None else found.version
    return {
        "name": ds.name,
        "version": ds.version,
        "content_hash": ds.content_hash,
        "case_count": ds.case_count,
        "description": ds.description,
        "created_at": _iso(ds.created_at),
        "origin": ds.origin,
        "parent_version": parent,
        "note": ds.note,
        "changes": None
        if ds.cases_added is None
        else {"added": ds.cases_added, "changed": ds.cases_changed, "removed": ds.cases_removed},
    }


def _version_info_json(v: VersionInfo) -> dict[str, Any]:
    body = asdict(v)
    body["created_at"] = _iso(v.created_at)
    return body


def _summary_json(session: Session, run_id: str) -> dict[str, Any]:
    summary = asdict(summarize(session, run_id))
    for key in ("created_at", "finished_at"):
        summary[key] = summary[key].isoformat() if summary[key] else None
    return summary


class _UnauthenticatedError(Exception):
    pass


@dataclass(frozen=True)
class Services:
    settings: Settings
    sessions: sessionmaker[Session]
    runner: Runner
    worker: Worker | None
    traces: Ingestor
    oidc: OidcClient | None = None
    # Project slugs and ids already resolved to ids. Projects are never renamed
    # or removed, so an entry stays true; only hits are kept.
    project_ids: dict[str, str] = field(default_factory=dict)

    def wake(self) -> None:
        if self.worker is not None:
            self.worker.wake()


def services(request: Request) -> Services:
    svc: Services = request.app.state.services
    return svc


OPERATOR_KIND = "operator"


@dataclass(frozen=True)
class Principal:
    """Who is calling: the operator (a token from ``EVALKIT_API_TOKENS``, or
    anyone on a loopback server without authentication), who may do anything
    in any project, a user holding an API key for one project, or a user
    signed in with a browser session (``session``), in the request's project."""

    identity: Identity | None = None
    session: SessionInfo | None = None

    @property
    def operator(self) -> bool:
        return self.identity is None

    @property
    def user_id(self) -> str | None:
        return None if self.identity is None else self.identity.user.id

    def allows(self, permission: Permission) -> bool:
        if self.identity is None:
            return True
        role = self.identity.role
        return role is not None and allows(role, permission)

    def json(self) -> dict[str, Any]:
        if self.identity is None:
            return {"kind": OPERATOR_KIND, "user": None, "key": None, "role": "operator"}
        ident = self.identity
        out: dict[str, Any] = {
            "kind": ident.user.kind,
            "user": _user_json(ident.user),
            "key": None if ident.key is None else _key_json(ident.key),
            "role": ident.role,
        }
        if self.session is not None:
            out["session"] = {
                "id": self.session.id,
                "issuer": self.session.issuer,
                "created_at": _iso(self.session.created_at),
                "expires_at": _iso(self.session.expires_at),
            }
        return out


OPERATOR = Principal()


async def authenticate(svc: Annotated[Services, Depends(services)], request: Request) -> Principal:
    """The caller. An API key (``ek_...``) is always checked, and so is any
    token when authentication is on; without it, a request with no token, or
    with a token that is not a key, comes from the operator. Without an
    ``Authorization`` header, a session cookie is checked when sign-in is on."""
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    token = token.strip()
    bearer = scheme.lower() == "bearer" and bool(token)
    cookie = request.cookies.get(SESSION_COOKIE)
    config = svc.settings.oidc
    if not header and cookie and config is not None:
        principal = await _session_principal(svc, config, request, cookie)
    elif bearer and looks_like_key(token):

        def check() -> Identity | None:
            with using(ALL_PROJECTS), svc.sessions() as session:
                found = authenticate_key(session, token)
                session.commit()
                return found

        identity = await asyncio.to_thread(check)
        if identity is None:
            raise _UnauthenticatedError
        principal = Principal(identity)
    elif not svc.settings.auth_enabled:
        principal = OPERATOR
    else:
        digest = hashlib.sha256(token.encode()).digest()
        # Compare against every token, without stopping early, so timing says nothing.
        matched = False
        for known in svc.settings.api_token_digests:
            matched |= hmac.compare_digest(digest, known)
        if not bearer or not matched:
            raise _UnauthenticatedError
        principal = OPERATOR
    request.state.principal = principal
    return principal


SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def _check_origin(config: OidcConfig, request: Request) -> None:
    """Refuse a cookie request that changes something unless the browser says
    it comes from evalkit's own origin: another site's page can make a
    signed-in browser send a request, but cannot set its Origin header."""
    if request.method in SAFE_METHODS:
        return
    origin = request.headers.get("origin", "").strip().lower()
    if origin != config.origin:
        raise PermissionDeniedError(
            "a change made with a sign-in cookie must come from evalkit's own pages"
        )


async def _session_principal(
    svc: Services, config: OidcConfig, request: Request, cookie: str
) -> Principal:
    _check_origin(config, request)
    project = await _resolve_project(
        svc, request.headers.get(PROJECT_HEADER, "").strip() or DEFAULT_PROJECT
    )

    def check() -> tuple[Identity, SessionInfo] | None:
        with using(ALL_PROJECTS), svc.sessions() as session:
            found = authenticate_session(session, cookie, config)
            if found is None:
                return None
            user, info = found
            member = session.get(Membership, (project, user.id))
            session.commit()
            role = None if member is None else Role(member.role)
            return Identity(user, None, project, role), info

    found = await asyncio.to_thread(check)
    if found is None:
        raise _UnauthenticatedError
    return Principal(found[0], session=found[1])


Caller = Annotated[Principal, Depends(authenticate)]

PROJECT_HEADER = "evalkit-project"
MAX_PROJECT_REFS = 4096


async def choose_project(
    svc: Annotated[Services, Depends(services)], request: Request, principal: Caller
) -> str:
    """Resolve the request's project and choose it for the handler: every
    session opened while handling the request is scoped to it. A key's
    project is its own; the header, if sent with a key, must name it."""
    ref = request.headers.get(PROJECT_HEADER, "").strip()
    if principal.identity is not None and not ref:
        project = principal.identity.project
    else:
        project = await _resolve_project(svc, ref or DEFAULT_PROJECT)
        if principal.identity is not None and project != principal.identity.project:
            raise PermissionDeniedError(
                f"this API key belongs to project {principal.identity.project}, not {project}"
            )
    # The dependency runs in the request's own task, just before the handler,
    # so the choice reaches the handler and every task and thread it starts.
    enter(project)
    request.state.project = project
    return project


async def _resolve_project(svc: Services, ref: str) -> str:
    project = svc.project_ids.get(ref)
    if project is None:
        if len(ref) > 64:
            raise InvalidInputError("the Evalkit-Project header names a project by slug or id")

        def find() -> str:
            with using(ALL_PROJECTS), svc.sessions() as session:
                return resolve_project(session, ref)

        project = await asyncio.to_thread(find)
        if len(svc.project_ids) >= MAX_PROJECT_REFS:
            svc.project_ids.clear()
        svc.project_ids[ref] = project
    return project


async def authorize(request: Request, principal: Caller) -> None:
    """Allow the request only if the caller's role in the request's project
    grants the permission its route needs (``evalkit.authz.ROUTES``)."""
    route = getattr(request.scope.get("route"), "path", "")
    permission = permission_for(request.method, route)
    if permission is None:  # check_routes makes this unreachable
        raise PermissionDeniedError(f"{request.method} {route} has no permission")
    if principal.allows(permission):
        if request.method not in SAFE_METHODS:
            # Every transaction the handler commits gets an audit entry in it.
            audit.enter(
                audit.Context(
                    _actor(principal),
                    "api",
                    f"{request.method} {route}",
                    _request_id(request.scope),
                )
            )
        return
    identity = cast(Identity, principal.identity)  # the operator is allowed everything
    if identity.role is None:
        raise PermissionDeniedError(f"you are not a member of project {identity.project}")
    raise PermissionDeniedError(f"{permission} is not granted to {identity.role}")


def _actor(principal: Principal) -> audit.Actor:
    if principal.identity is None:
        return audit.OPERATOR
    user = principal.identity.user
    key = principal.identity.key
    return audit.Actor(user.kind, user.email or user.name, user.id, None if key is None else key.id)


Svc = Annotated[Services, Depends(services)]
router = APIRouter(
    prefix="/v1",
    dependencies=[Depends(authenticate), Depends(choose_project), Depends(authorize)],
)


def _in_session[T](svc: Services, fn: Callable[[Session], T]) -> Awaitable[T]:
    def call() -> T:
        with svc.sessions() as session:
            return fn(session)

    return asyncio.to_thread(call)


@router.get("/projects")
async def get_projects(svc: Svc, request: Request, principal: Caller) -> dict[str, Any]:
    """The projects the caller belongs to (every project, for the operator),
    and the one this request works in. A member of one project never learns
    the names of the others."""

    def load() -> list[ProjectInfo]:
        with using(ALL_PROJECTS), svc.sessions() as session:
            every = list_projects(session)
            if principal.operator:
                return every
            member_of = set(
                session.scalars(
                    select(Membership.project_id).where(Membership.user_id == principal.user_id)
                )
            )
            return [p for p in every if p.id in member_of]

    projects = await asyncio.to_thread(load)
    return {
        "project": request.state.project,
        "projects": [asdict(p) | {"created_at": _iso(p.created_at)} for p in projects],
    }


@router.get("/me")
async def get_me(principal: Caller, request: Request) -> dict[str, Any]:
    """Who this request acts as, and in which project."""
    return {"project": request.state.project, **principal.json()}


def _user_json(u: UserInfo) -> dict[str, Any]:
    return {
        "id": u.id,
        "kind": u.kind,
        "email": u.email,
        "name": u.name,
        "project": u.project,
        "created_at": _iso(u.created_at),
        "disabled": u.disabled_at is not None,
    }


def _member_json(m: MemberInfo) -> dict[str, Any]:
    return {
        "user": _user_json(m.user),
        "role": m.role,
        "created_at": _iso(m.created_at),
        "updated_at": _iso(m.updated_at),
    }


def _key_json(k: KeyInfo) -> dict[str, Any]:
    return {
        "id": k.id,
        "user_id": k.user_id,
        "project": k.project,
        "name": k.name,
        "role": k.role,
        "created_by": k.created_by,
        "created_at": _iso(k.created_at),
        "expires_at": _iso(k.expires_at),
        "revoked_at": _iso(k.revoked_at),
        "last_used_at": _iso(k.last_used_at),
    }


class MemberAdd(BaseModel):
    """``POST /v1/members``: a person, by email, and their role."""

    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=3, max_length=254)
    name: str = Field(default="", max_length=128)
    role: Role


class RoleBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Role


class ServiceAccountBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=64)
    role: Role


class KeyRequest(BaseModel):
    """``POST /v1/keys``: a key for yourself, or (``keys:admin``) for one of
    the project's service accounts."""

    model_config = ConfigDict(extra="forbid")

    user: str | None = Field(default=None, min_length=1, max_length=254)
    name: str = Field(default="", max_length=128)
    days: int = Field(default=DEFAULT_KEY_DAYS, ge=1, le=MAX_KEY_DAYS)
    role: Role | None = None


def _committed[T](fn: Callable[[Session], T]) -> Callable[[Session], T]:
    def call(session: Session) -> T:
        out = fn(session)
        session.commit()
        return out

    return call


class BudgetBody(BaseModel):
    """``PUT /v1/budget``: limits in USD; null removes one, a field left out keeps it."""

    model_config = ConfigDict(extra="forbid")

    monthly_usd: float | None = Field(default=None, gt=0, le=budget.MAX_LIMIT_USD)
    run_usd: float | None = Field(default=None, gt=0, le=budget.MAX_LIMIT_USD)


@router.get("/budget")
async def get_budget(svc: Svc, month: str | None = None) -> dict[str, Any]:
    """The project's run budgets and a UTC month's spend (default: this month)."""
    report = await _in_session(svc, lambda s: budget.project_spend(s, month))
    return report.as_json()


@router.put("/budget")
async def put_budget(body: BudgetBody, svc: Svc) -> dict[str, Any]:
    changes = {name: getattr(body, name) for name in body.model_fields_set}

    def change(session: Session) -> dict[str, Any]:
        budget.set_limits(session, **changes)
        session.commit()
        return budget.project_spend(session).as_json()

    return await _in_session(svc, change)


@router.get("/runs/{run_id}/budget")
async def get_run_budget(run_id: str, svc: Svc) -> dict[str, Any]:
    """What a run spent and reserved, and the limit it is held to."""

    def load(session: Session) -> dict[str, Any]:
        run = session.get(Run, run_id)
        if run is None:
            raise NotFoundError(f"run {run_id} not found")
        own = RunOptions.model_validate(run.options).budget_usd
        return budget.run_spend(session, run.id, own).as_json()

    return await _in_session(svc, load)


@router.get("/audit")
async def get_audit(
    svc: Svc,
    request: Request,
    *,
    before: Annotated[int | None, Query(ge=1)] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    actor: Annotated[str | None, Query(max_length=32)] = None,
    table: Annotated[str | None, Query(max_length=64)] = None,
) -> dict[str, Any]:
    """The project's audit log, newest first; ``next_before`` pages back."""
    project = request.state.project
    found = await _in_session(
        svc,
        lambda s: audit.entries(
            s, project, before=before, limit=limit, actor_id=actor, table=table
        ),
    )
    return {
        "entries": [e.json() for e in found],
        "next_before": found[-1].id if len(found) == limit else None,
    }


@router.get("/members")
async def get_members(svc: Svc) -> dict[str, Any]:
    members = await _in_session(svc, list_members)
    return {"members": [_member_json(m) for m in members]}


@router.post("/members", status_code=201)
async def post_member(body: MemberAdd, svc: Svc) -> dict[str, Any]:
    """Add a person to the project, or change the role of one already in it."""
    member = await _in_session(
        svc, _committed(lambda s: add_person(s, body.email, body.role, body.name))
    )
    return _member_json(member)


@router.put("/members/{user_id}")
async def put_member(user_id: str, body: RoleBody, svc: Svc) -> dict[str, Any]:
    """Change a member's role; 404 for anyone not a member of this project."""
    member = await _in_session(svc, _committed(lambda s: change_role(s, user_id, body.role)))
    return _member_json(member)


@router.delete("/members/{user_id}")
async def delete_member(user_id: str, svc: Svc) -> dict[str, Any]:
    """Remove a member; their keys in this project are revoked."""
    revoked = await _in_session(svc, _committed(lambda s: remove_member(s, user_id)))
    return {"user_id": user_id, "keys_revoked": revoked}


@router.post("/service-accounts", status_code=201)
async def post_service_account(body: ServiceAccountBody, svc: Svc) -> dict[str, Any]:
    member = await _in_session(
        svc, _committed(lambda s: create_service_account(s, body.name, body.role))
    )
    return _member_json(member)


@router.get("/keys")
async def get_keys(svc: Svc, principal: Caller) -> dict[str, Any]:
    """Your keys in this project; every key in it with ``keys:admin``."""
    mine = None if principal.allows(Permission.KEYS_ADMIN) else principal.user_id
    keys = await _in_session(svc, lambda s: list_keys(s, mine))
    return {"keys": [_key_json(k) for k in keys]}


@router.post("/keys", status_code=201)
async def post_key(body: KeyRequest, svc: Svc, principal: Caller) -> dict[str, Any]:
    """Issue a key; the token is in this response only."""

    def issue(session: Session) -> dict[str, Any]:
        if body.user is None:
            if principal.user_id is None:
                raise InvalidInputError("name the user the key is for")
            user_id = principal.user_id
        else:
            target = find_user(session, body.user)
            user_id = target.id
            if role_of(session, user_id) is None:
                raise NotFoundError(f"user {body.user} is not a member of this project")
            if user_id != principal.user_id and not principal.operator:
                if not principal.allows(Permission.KEYS_ADMIN):
                    raise PermissionDeniedError("issuing keys for others needs keys:admin")
                if target.kind != SERVICE:
                    raise PermissionDeniedError("admins issue keys for service accounts only")
        issued = issue_key(
            session,
            user_id,
            name=body.name,
            days=body.days,
            role=body.role,
            created_by=principal.user_id,
        )
        session.commit()
        return {**_key_json(issued.key), "token": issued.token}

    return await _in_session(svc, issue)


@router.delete("/keys/{key_id}")
async def delete_key(key_id: str, svc: Svc, principal: Caller) -> dict[str, Any]:
    """Revoke your own key, or (``keys:admin``) any key in the project."""

    def revoke(session: Session) -> KeyInfo:
        key = get_key(session, key_id)
        if key.user_id != principal.user_id and not principal.allows(Permission.KEYS_ADMIN):
            raise PermissionDeniedError("revoking another user's key needs keys:admin")
        revoked = revoke_key(session, key_id)
        session.commit()
        return revoked

    return _key_json(await _in_session(svc, revoke))


@router.post(
    "/datasets/{name}",
    status_code=201,
    openapi_extra={
        "requestBody": {
            "required": True,
            "description": "The cases, one JSON object per line.",
            "content": {"application/x-ndjson": {"schema": {"type": "string"}}},
        }
    },
)
async def put_dataset(
    name: str,
    request: Request,
    response: Response,
    svc: Svc,
    description: Annotated[str, Query(max_length=2000)] = "",
) -> dict[str, Any]:
    validate_name(name)
    cases = parse_jsonl(await request.body())

    def store(session: Session) -> tuple[dict[str, Any], bool]:
        ds, created = import_dataset(session, name, cases, description)
        return _dataset_json(ds, session), created

    body, created = await _in_session(svc, store)
    if not created:
        response.status_code = 200
    return body


@router.patch("/datasets/{name}", status_code=201)
async def patch_dataset(
    name: str, edit: DatasetEdit, response: Response, svc: Svc
) -> dict[str, Any]:
    """Apply a case-level edit to the version whose content hash is ``base``, as
    the next version (201). 200 with the version when the edit changes nothing or
    gives content that is already a version (``existing``); 409 naming the newest
    version when ``base`` is not the newest."""
    validate_name(name)

    def store(session: Session) -> tuple[dict[str, Any], bool]:
        result = apply_edit(session, name, edit)
        return {**_dataset_json(result.dataset, session), "existing": result.existing}, (
            result.created
        )

    body, created = await _in_session(svc, store)
    if not created:
        response.status_code = 200
    return body


@router.get("/datasets")
async def get_datasets(svc: Svc) -> dict[str, Any]:
    rows = await _in_session(svc, lambda s: [_dataset_json(d, s) for d in list_datasets(s)])
    return {"datasets": rows}


@router.get("/datasets/{name}/log")
async def get_dataset_log(name: str, svc: Svc) -> dict[str, Any]:
    """Every version, newest first, with its parent, origin, note and changes."""
    rows = await _in_session(svc, lambda s: dataset_log(s, name))
    return {"versions": [_version_info_json(v) for v in rows]}


@router.get("/datasets/{name}/diff")
async def get_dataset_diff(
    name: str,
    svc: Svc,
    from_: Annotated[int, Query(alias="from", ge=1)],
    to: Annotated[int | None, Query(ge=1)] = None,
) -> dict[str, Any]:
    """Added, removed and changed cases between two versions (``to``: newest),
    with each changed case's field-level changes."""
    return await _in_session(svc, lambda s: asdict(diff_versions(s, name, from_, to)))


@router.get("/datasets/{name}/versions/{version}")
async def get_dataset_version(name: str, version: int, svc: Svc) -> dict[str, Any]:
    return await _in_session(svc, lambda s: _dataset_json(get_dataset(s, name, version), s))


@router.get("/datasets/{name}/versions/{version}/lineage")
async def get_dataset_lineage(name: str, version: int, svc: Svc) -> dict[str, Any]:
    """The version and its ancestors, newest first."""
    rows = await _in_session(svc, lambda s: lineage(s, name, version))
    return {"versions": [_version_info_json(v) for v in rows]}


@router.get("/datasets/{name}/versions/{version}/export")
async def export_dataset(name: str, version: int, svc: Svc) -> PlainTextResponse:
    text_body = await _in_session(
        svc, lambda s: to_jsonl(load_cases(s, get_dataset(s, name, version)))
    )
    return PlainTextResponse(text_body, media_type="application/x-ndjson")


class PromptPush(BaseModel):
    model_config = ConfigDict(extra="forbid")

    template: str = Field(min_length=1, max_length=200_000)
    system: str = Field(default="", max_length=200_000)
    note: str = Field(default="", max_length=2000)
    # Kept from the first push; later pushes do not change it.
    description: str = Field(default="", max_length=2000)


class LabelMoveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = Field(ge=1)
    # Required, and may be null: the version the label must be at now, or null
    # when the label must not exist yet. A label never moves without a check.
    expected_version: int | None = Field(ge=1)


DraftId = Annotated[str, Field(min_length=1, max_length=300)]


class ApproveBody(BaseModel):
    """``ids`` names drafts to approve; ``all`` approves every pending draft that
    does not repeat a case now in the dataset. Exactly one of them."""

    model_config = ConfigDict(extra="forbid")

    ids: list[DraftId] | None = Field(default=None, min_length=1, max_length=100_000)
    all: bool = False
    note: str = Field(default="", max_length=2000)


class RejectBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ids: list[DraftId] = Field(min_length=1, max_length=100_000)
    note: str = Field(default="", max_length=2000)


@router.get("/generations")
async def get_generations(
    svc: Svc, dataset: Annotated[str | None, Query(max_length=128)] = None
) -> dict[str, Any]:
    rows = await _in_session(svc, lambda s: [asdict(g) for g in list_generations(s, dataset)])
    return {"generations": rows}


@router.get("/generations/{generation_id}")
async def get_generation_info(generation_id: str, svc: Svc) -> dict[str, Any]:
    return await _in_session(svc, lambda s: asdict(generation_info(s, generation_id)))


@router.get("/generations/{generation_id}/drafts")
async def get_drafts(
    generation_id: str,
    svc: Svc,
    status: Annotated[str | None, Query(max_length=16)] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, Any]:
    """Drafts in generation order, optionally of one status (one of ``STATUSES``)."""
    if status is not None and status not in STATUSES:
        raise InvalidInputError(f"status must be one of {', '.join(STATUSES)}")
    rows = await _in_session(
        svc,
        lambda s: [
            asdict(d) for d in list_drafts(s, generation_id, status, limit=limit, offset=offset)
        ],
    )
    return {"drafts": rows}


@router.post("/generations/{generation_id}/approve")
async def approve_drafts(generation_id: str, body: ApproveBody, svc: Svc) -> dict[str, Any]:
    """Add drafts to the dataset as one new version (or its first version)."""
    if (body.ids is None) == (not body.all):
        raise InvalidInputError("give either ids or all")
    return await _in_session(
        svc, lambda s: asdict(approve(s, generation_id, body.ids, note=body.note))
    )


class PromotionRequest(PromoteSpec):
    """A promotion (``evalkit.promote``); ``dry_run`` previews the redacted
    drafts and stores nothing."""

    dry_run: bool = False


@router.post("/promotions")
async def create_promotion(body: PromotionRequest, svc: Svc) -> dict[str, Any]:
    """Turn stored spans a filter selects into drafts of a dataset, reviewed
    through ``/v1/generations/{id}``. A filter that does not parse is a 400
    naming the position."""
    spec = PromoteSpec.model_validate(body.model_dump(exclude={"dry_run"}))
    redactor = Redactor(svc.settings.redaction)

    def work(session: Session) -> dict[str, Any]:
        if body.dry_run:
            report = PromotionReport(None, preview(session, spec, redactor))
        else:
            report = promote(session, spec, redactor)
        out = asdict(report)
        out["plan"] |= {"pending": report.plan.pending, "duplicates": report.plan.duplicates}
        return out

    return await _in_session(svc, work)


@router.post("/generations/{generation_id}/reject")
async def reject_drafts(generation_id: str, body: RejectBody, svc: Svc) -> dict[str, Any]:
    """Mark drafts rejected; 409 for a draft that is already in a version."""
    rejected = await _in_session(svc, lambda s: reject(s, generation_id, body.ids, note=body.note))
    return {"rejected": rejected}


Annotator = Annotated[str, Field(min_length=1, max_length=128)]
LabelValue = Annotated[StrictStr, Field(min_length=1, max_length=64)] | StrictInt | StrictFloat


class ClaimBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    annotator: Annotator


class SubmitBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    annotator: Annotator
    case_id: Annotated[str, Field(min_length=1, max_length=256)]
    label: LabelValue
    note: str = Field(default="", max_length=2000)


class AdjudicateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    adjudicator: Annotator
    case_id: Annotated[str, Field(min_length=1, max_length=256)]
    label: LabelValue
    note: str = Field(default="", max_length=2000)


@router.post("/annotation-queues", status_code=201)
async def post_annotation_queue(spec: QueueSpec, response: Response, svc: Svc) -> dict[str, Any]:
    """Create a queue: 201, or 200 with the existing queue when one of this name
    has the same settings; 409 when its settings differ."""
    summary, created = await _in_session(svc, lambda s: create_queue(s, spec))
    if not created:
        response.status_code = 200
    return asdict(summary)


@router.get("/annotation-queues")
async def get_annotation_queues(svc: Svc) -> dict[str, Any]:
    return {"queues": await _in_session(svc, lambda s: [asdict(q) for q in list_queues(s)])}


@router.get("/annotation-queues/{queue}")
async def get_annotation_queue(queue: str, svc: Svc) -> dict[str, Any]:
    """The queue, its item counts by status, and Krippendorff's alpha so far."""

    def read(session: Session) -> dict[str, Any]:
        return asdict(queue_summary(session, queue)) | {
            "agreement": _agreement_json(agreement(session, queue))
        }

    return await _in_session(svc, read)


def _agreement_json(a: Any) -> dict[str, Any]:
    body = asdict(a)
    body["annotators"] = [asdict(s) | {"agreement": s.agreement} for s in a.annotators]
    return body


@router.get("/annotation-queues/{queue}/tasks")
async def get_annotation_tasks(
    queue: str,
    svc: Svc,
    status: Annotated[str | None, Query(max_length=16)] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, Any]:
    """Items in queue order with every claim and label, optionally of one status."""
    if status is not None and status not in TASK_STATUSES:
        raise InvalidInputError(f"status must be one of {', '.join(TASK_STATUSES)}")
    rows = await _in_session(
        svc,
        lambda s: [asdict(t) for t in list_tasks(s, queue, status, limit=limit, offset=offset)],
    )
    return {"tasks": rows}


@router.post("/annotation-queues/{queue}/claim", response_model=None)
async def claim_annotation_task(queue: str, body: ClaimBody, svc: Svc) -> dict[str, Any] | Response:
    """The annotator's next item (the one they hold, if any), or 204 when none is left."""
    claim = await _in_session(svc, lambda s: claim_next(s, queue, body.annotator))
    if claim is None:
        return Response(status_code=204)
    return asdict(claim)


@router.post("/annotation-queues/{queue}/submit")
async def submit_annotation(queue: str, body: SubmitBody, svc: Svc) -> dict[str, Any]:
    """Record a label for an item the annotator holds; 409 if they do not hold it
    or it is adjudicated."""
    done = await _in_session(
        svc,
        lambda s: submit(s, queue, body.annotator, body.case_id, body.label, note=body.note),
    )
    return asdict(done)


class SkipBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    annotator: Annotator
    case_id: Annotated[str, Field(min_length=1, max_length=256)]


@router.post("/annotation-queues/{queue}/skip", status_code=204)
async def skip_annotation(queue: str, body: SkipBody, svc: Svc) -> Response:
    """Give back a claimed item unlabelled; it is not offered to that annotator again."""
    await _in_session(svc, lambda s: skip(s, queue, body.annotator, body.case_id))
    return Response(status_code=204)


@router.post("/annotation-queues/{queue}/adjudicate")
async def adjudicate_annotation(queue: str, body: AdjudicateBody, svc: Svc) -> dict[str, Any]:
    """Give a disputed item its final label; 409 for an item that is not disputed."""
    done = await _in_session(
        svc,
        lambda s: adjudicate(s, queue, body.adjudicator, body.case_id, body.label, note=body.note),
    )
    return asdict(done)


@router.get("/annotation-queues/{queue}/export")
async def export_annotations(queue: str, svc: Svc) -> Response:
    """Items with a final label as JSON lines, the labelled-item form calibration reads."""
    rows = await _in_session(svc, lambda s: export_labels(s, queue))
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    return Response(text, media_type="application/x-ndjson")


def _version_json(found: Resolved, *, content: bool = True) -> dict[str, Any]:
    v = found.version
    body: dict[str, Any] = {
        "name": found.name,
        "version": v.version,
        "label": found.label,
        "content_hash": v.content_hash,
        "note": v.note,
        "created_at": _iso(v.created_at),
    }
    if content:
        body |= {"system": v.system, "template": v.template}
    return body


@router.get("/prompts")
async def get_prompts(svc: Svc) -> dict[str, Any]:
    def load(session: Session) -> list[dict[str, Any]]:
        return [
            {
                "name": p.name,
                "description": p.description,
                "latest_version": p.latest_version,
                "labels": p.labels,
                "created_at": _iso(p.created_at),
            }
            for p in list_prompts(session)
        ]

    return {"prompts": await _in_session(svc, load)}


@router.get("/prompts/{name}")
async def get_prompt_history(name: str, svc: Svc) -> dict[str, Any]:
    """A prompt, its labels and every version, oldest first, without their content."""

    def load(session: Session) -> dict[str, Any]:
        prompt = get_prompt(session, name)
        return {
            "name": prompt.name,
            "description": prompt.description,
            "created_at": _iso(prompt.created_at),
            "labels": labels_of(session, prompt),
            "versions": [
                _version_json(Resolved(name, v), content=False)
                for v in versions_of(session, prompt)
            ],
        }

    return await _in_session(svc, load)


@router.post("/prompts/{name}/versions", status_code=201)
async def push_prompt(name: str, body: PromptPush, response: Response, svc: Svc) -> dict[str, Any]:
    validate_prompt_name(name)

    def store(session: Session) -> tuple[dict[str, Any], bool]:
        version, created = push_version(
            session,
            name,
            template=body.template,
            system=body.system,
            note=body.note,
            description=body.description,
        )
        return _version_json(Resolved(name, version)), created

    out, created = await _in_session(svc, store)
    if not created:
        response.status_code = 200
    return out


@router.get("/prompts/{name}/versions/{selector}")
async def get_prompt_version(name: str, selector: str, svc: Svc) -> dict[str, Any]:
    """A version by number, by label, or ``latest``."""
    ref = f"{validate_prompt_name(name)}@{selector}"
    return await _in_session(svc, lambda s: _version_json(resolve(s, ref)))


@router.get("/prompts/{name}/diff")
async def diff_prompt(
    name: str,
    svc: Svc,
    from_: Annotated[str, Query(alias="from", min_length=1, max_length=64)],
    to: Annotated[str, Query(min_length=1, max_length=64)] = "latest",
) -> PlainTextResponse:
    validate_prompt_name(name)
    text_body = await _in_session(
        svc, lambda s: diff(resolve(s, f"{name}@{from_}"), resolve(s, f"{name}@{to}"))
    )
    return PlainTextResponse(text_body, media_type="text/x-diff")


@router.put("/prompts/{name}/labels/{label}")
async def put_prompt_label(
    name: str, label: str, body: LabelMoveRequest, svc: Svc
) -> dict[str, Any]:
    """Move a label by compare-and-set; 409 with where the label is now if it is
    not at ``expected_version``."""

    def store(session: Session) -> dict[str, Any]:
        moved = move_label(session, name, label, body.version, expected=body.expected_version)
        return {
            "name": moved.name,
            "label": moved.label,
            "previous_version": moved.previous,
            "version": moved.version,
        }

    return await _in_session(svc, store)


def _gunzip(body: bytes, limit: int, request_id: str) -> bytes | JSONResponse:
    """Decompress a gzip body, refusing more than ``limit`` bytes of output
    without producing them (a small body can expand a thousandfold)."""
    inflater = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        out = inflater.decompress(body, limit + 1)
    except zlib.error:
        return _error(400, "invalid_argument", "body is not valid gzip", request_id)
    if len(out) > limit or inflater.unconsumed_tail:
        return _error(
            413, "payload_too_large", f"body is larger than {limit} bytes unzipped", request_id
        )
    if not inflater.eof:
        return _error(400, "invalid_argument", "gzip body is truncated", request_id)
    return out


@router.post(
    "/traces",
    response_model=None,
    openapi_extra={
        "requestBody": {
            "required": True,
            "description": "An OTLP ExportTraceServiceRequest in the OTLP/HTTP JSON encoding.",
            "content": {"application/json": {"schema": {"type": "object"}}},
        }
    },
)
async def post_traces(request: Request, svc: Svc) -> JSONResponse:
    """OTLP/HTTP JSON export: stores the spans it keeps and answers with an
    ``ExportTraceServiceResponse``, whose ``partialSuccess`` counts the spans
    it rejected. Sending a request again stores nothing new."""
    request_id = _request_id(request.scope)
    media = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if media != "application/json":
        return _error(
            415,
            "unsupported_media_type",
            "send OTLP/HTTP with Content-Type application/json (protobuf is not accepted yet)",
            request_id,
        )
    body = await request.body()
    encoding = request.headers.get("content-encoding", "identity").strip().lower()
    if encoding == "gzip":
        unzipped = _gunzip(body, svc.settings.max_body_bytes, request_id)
        if isinstance(unzipped, JSONResponse):
            return unzipped
        body = unzipped
    elif encoding not in ("", "identity"):
        return _error(
            415, "unsupported_media_type", "Content-Encoding must be gzip or identity", request_id
        )

    def store() -> dict[str, Any]:
        try:
            parsed = parse_export(body)
        except OtlpError as exc:
            raise InvalidInputError(str(exc)) from None
        result = svc.traces.ingest(parsed)
        for outcome, n in (
            ("stored", result.stored),
            ("duplicate", result.duplicates),
            ("sampled_out", result.sampled_out),
            ("rejected", len(result.rejected)),
        ):
            if n:
                metrics.SPANS.labels(outcome).inc(n)
        if result.queued:
            metrics.ONLINE_QUEUED.inc(result.queued)
        return result.partial_success()

    return JSONResponse(await asyncio.to_thread(store))


@router.post("/runs", status_code=202)
async def create_run(config: RunConfig, svc: Svc) -> dict[str, Any]:
    run = await asyncio.to_thread(svc.runner.create_run, config, queued=True)
    svc.wake()
    return await _in_session(svc, lambda s: _summary_json(s, run.id))


@router.get("/runs")
async def list_runs(
    svc: Svc,
    label: Annotated[str | None, Query(max_length=128)] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> dict[str, Any]:
    query = select(Run).order_by(Run.created_at.desc()).limit(limit)
    if label is not None:
        query = query.where(Run.label == label)

    def load(session: Session) -> list[dict[str, Any]]:
        return [
            {
                "run_id": r.id,
                "label": r.label,
                "status": r.status,
                "target_type": r.target_spec.get("type"),
                "created_at": _iso(r.created_at),
                "finished_at": _iso(r.finished_at),
            }
            for r in session.scalars(query)
        ]

    return {"runs": await _in_session(svc, load)}


@router.get("/runs/{run_id}")
async def get_run(run_id: str, svc: Svc) -> dict[str, Any]:
    return await _in_session(svc, lambda s: _summary_json(s, run_id))


@router.get("/runs/{run_id}/samples")
async def get_samples(
    run_id: str,
    svc: Svc,
    metric: Annotated[list[str] | None, Query()] = None,
    limit: Annotated[int | None, Query(ge=0, le=100_000)] = None,
) -> dict[str, Any]:
    """A run with samples above 1: each metric's pass@k, pass^k, consistency,
    two-level interval and unstable cases (all of them, or the first ``limit``),
    from its results. ``metric`` (repeatable) picks metrics."""
    return await _in_session(
        svc, lambda s: asdict(samples_report(s, run_id, metrics=metric, limit=limit))
    )


@router.get("/runs/{run_id}/results")
async def get_results(
    run_id: str,
    svc: Svc,
    after: Annotated[str | None, Query(max_length=256)] = None,
    after_sample: Annotated[int | None, Query(ge=0)] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> dict[str, Any]:
    """Results in (case id, sample) order. ``next`` and ``next_sample`` are the
    cursor for the following page, passed back as ``after`` and ``after_sample``;
    ``after`` alone skips every sample of that case."""

    def load(session: Session) -> dict[str, Any]:
        if session.get(Run, run_id) is None:
            raise NotFoundError(f"run {run_id} not found")
        query = (
            select(Result).where(Result.run_id == run_id).order_by(Result.case_id, Result.sample)
        )
        if after is not None:
            later = Result.case_id > after
            if after_sample is not None:
                later = or_(later, and_(Result.case_id == after, Result.sample > after_sample))
            query = query.where(later)
        rows = list(session.scalars(query.limit(limit + 1)))
        page = rows[:limit]
        more = len(rows) > limit
        return {
            "results": [_result_json(r) for r in page],
            "next": page[-1].case_id if more else None,
            "next_sample": page[-1].sample if more else None,
        }

    return await _in_session(svc, load)


@router.get("/runs/{run_id}/results/{case_id:path}/trajectory")
async def get_trajectory(
    run_id: str,
    case_id: str,
    svc: Svc,
    sample: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, Any]:
    """One case's whole trajectory: an agent's model replies and tool calls
    (``steps``), a conversation's generated turns (``turns``), or a pipeline's
    retrieval and generation (``stages``), in order. ``sample`` picks one
    repeated sample of the case."""

    def load(session: Session) -> dict[str, Any]:
        if session.get(Run, run_id) is None:
            raise NotFoundError(f"run {run_id} not found")
        result = session.scalar(
            select(Result).where(
                Result.run_id == run_id, Result.case_id == case_id, Result.sample == sample
            )
        )
        if result is None:
            which = f"case {case_id!r}" if sample == 0 else f"case {case_id!r} sample {sample}"
            raise NotFoundError(f"run {run_id} has no result for {which}")
        steps = session.scalars(
            select(ResultStep)
            .where(
                ResultStep.run_id == run_id,
                ResultStep.case_id == case_id,
                ResultStep.sample == sample,
            )
            .order_by(ResultStep.step)
        )
        turns = session.scalars(
            select(ResultTurn)
            .where(
                ResultTurn.run_id == run_id,
                ResultTurn.case_id == case_id,
                ResultTurn.sample == sample,
            )
            .order_by(ResultTurn.turn)
        )
        stages = session.scalars(
            select(ResultStage)
            .where(
                ResultStage.run_id == run_id,
                ResultStage.case_id == case_id,
                ResultStage.sample == sample,
            )
            .order_by(ResultStage.position)
        )
        return {
            "run_id": run_id,
            **_result_json(result),
            "steps": [_step_json(s) for s in steps],
            "turns": [_turn_json(t) for t in turns],
            "stages": [_stage_json(s) for s in stages],
        }

    return await _in_session(svc, load)


@router.post("/runs/{run_id}/resume", status_code=202)
async def resume_run(run_id: str, svc: Svc) -> dict[str, Any]:
    def requeue(session: Session) -> dict[str, Any]:
        runqueue.enqueue(session, run_id, utcnow())
        session.commit()
        return _summary_json(session, run_id)

    summary = await _in_session(svc, requeue)
    svc.wake()
    return summary


@router.post("/runs/{run_id}/cancel", status_code=202)
async def cancel_run(run_id: str, svc: Svc) -> dict[str, Any]:
    def request(session: Session) -> dict[str, Any]:
        runqueue.cancel(session, run_id, utcnow())
        session.commit()
        return _summary_json(session, run_id)

    summary = await _in_session(svc, request)
    metrics.RUNS_CANCELLED.inc()
    if svc.worker is not None:
        svc.worker.cancel(run_id)
    return summary


@router.post("/matrices", status_code=202)
async def create_matrix(config: RunConfig, svc: Svc) -> dict[str, Any]:
    """Queue every run of a ``[matrix]`` config ("matrix" in the body)."""
    if config.matrix is None:
        raise InvalidInputError("the body has no matrix; queue a single run with POST /v1/runs")
    group, runs = await asyncio.to_thread(svc.runner.create_matrix, config, queued=True)
    svc.wake()

    def load(session: Session) -> dict[str, Any]:
        return {
            "matrix_id": group.id,
            "label": group.label,
            "runs": [_summary_json(session, r.id) for r in runs],
        }

    return await _in_session(svc, load)


@router.get("/matrices/{matrix_id}")
async def get_matrix_report(
    matrix_id: str,
    svc: Svc,
    *,
    metric: Annotated[str | None, Query(max_length=128)] = None,
    latency: Annotated[Literal["p50", "p95"], Query()] = "p50",
    alpha: Annotated[float, Query(gt=0, lt=1)] = 0.05,
    min_effect: Annotated[float, Query(ge=0, le=1)] = 0.0,
) -> dict[str, Any]:
    """Every variant with its quality, cost and latency, the Pareto frontier, and
    paired comparisons along it."""

    def load(session: Session) -> dict[str, Any]:
        report = matrix_report(
            session, matrix_id, metric=metric, latency=latency, alpha=alpha, min_effect=min_effect
        )
        return {**asdict(report), "complete": report.complete, "frontier": report.frontier}

    return await _in_session(svc, load)


@router.post("/compare")
async def compare(body: CompareRequest, svc: Svc) -> dict[str, Any]:
    def run(session: Session) -> dict[str, Any]:
        report = compare_runs(
            session,
            body.baseline,
            body.candidate,
            alpha=body.alpha,
            min_effect=body.min_effect,
            metrics=body.metrics,
            allow_judge_change=body.allow_judge_change,
            slices=body.slices,
        )
        return {**asdict(report), "passed": report.passed, "failures": report.failures}

    return await _in_session(svc, run)


@router.post("/plan")
async def plan(body: PlanRequest, svc: Svc) -> dict[str, Any]:
    def run(session: Session) -> dict[str, Any]:
        report = plan_runs(
            session,
            body.baseline,
            body.candidate,
            effect=body.effect,
            effects=body.effects,
            alpha=body.alpha,
            power=body.power,
            min_effect=body.min_effect,
            metrics=body.metrics,
            cases=body.cases,
            simulations=body.simulations,
            allow_judge_change=body.allow_judge_change,
        )
        return asdict(report)

    return await _in_session(svc, run)


def _result_json(r: Result) -> dict[str, Any]:
    return {
        "case_id": r.case_id,
        "sample": r.sample,
        "status": r.status,
        "output": r.output,
        "stop_reason": r.stop_reason,
        "scores": r.scores,
        "error": r.error,
        "cached": r.cached,
        "attempts": r.attempts,
        "latency_ms": r.latency_ms,
        "input_tokens": r.input_tokens,
        "output_tokens": r.output_tokens,
        "cost_usd": r.cost_usd + r.judge_cost_usd,
    }


def _usage_json(row: ResultStep | ResultTurn | ResultStage) -> dict[str, Any]:
    return {
        "input_tokens": row.input_tokens,
        "output_tokens": row.output_tokens,
        "cache_read_tokens": row.cache_read_tokens,
        "cache_write_tokens": row.cache_write_tokens,
        "cost_usd": row.cost_usd,
    }


def _step_json(s: ResultStep) -> dict[str, Any]:
    out: dict[str, Any] = {"step": s.step, "kind": s.kind}
    if s.kind == "model":
        out |= {"text": s.text, "stop_reason": s.stop_reason}
    else:
        out |= {
            "tool": s.tool,
            "call_id": s.call_id,
            "arguments": s.arguments,
            "status": s.status,
            "result": s.result,
            "error": s.error,
            "source": s.source,
        }
    return {**out, "cached": s.cached, "latency_ms": s.latency_ms, **_usage_json(s)}


def _stage_json(s: ResultStage) -> dict[str, Any]:
    out: dict[str, Any] = {"stage": s.stage}
    if s.stage == "retrieval":
        # The ranking is stored as JSON; return it as JSON, not as a string.
        out["ranking"] = json.loads(s.output)
    else:
        out |= {"output": s.output, "stop_reason": s.stop_reason}
    return {**out, "cached": s.cached, "latency_ms": s.latency_ms, **_usage_json(s)}


def _turn_json(t: ResultTurn) -> dict[str, Any]:
    return {
        "turn": t.turn,
        "role": t.role,
        "content": t.content,
        "stop_reason": t.stop_reason,
        "cached": t.cached,
        "latency_ms": t.latency_ms,
        **_usage_json(t),
    }


async def healthz(svc: Svc) -> JSONResponse:
    def ping() -> None:
        with using(ALL_PROJECTS), svc.sessions() as session:
            session.execute(text("SELECT 1"))

    try:
        await asyncio.to_thread(ping)
    except Exception:
        log.warning("health check failed", exc_info=True)
        return _error(503, "unavailable", "database unreachable", "")
    return JSONResponse({"status": "ok"})


# Sign-in (evalkit.oidc) ------------------------------------------------------

_PRINTABLE = re.compile(r"[^\x20-\x7e]")


def _oidc(svc: Services) -> tuple[OidcClient, OidcConfig]:
    # The routes exist only when sign-in is configured.
    return cast(OidcClient, svc.oidc), cast(OidcConfig, svc.settings.oidc)


def _cookie_options(config: OidcConfig) -> dict[str, Any]:
    return {"httponly": True, "secure": config.secure_cookies, "samesite": "lax"}


async def auth_login(
    request: Request,
    svc: Svc,
    next: Annotated[str | None, Query(max_length=2048)] = None,
) -> Response:
    """Start a sign-in: remember it, tie it to this browser and send the
    browser to the identity provider."""
    client, config = _oidc(svc)
    try:
        await client.metadata()
    except OidcError as exc:
        log.warning("oidc provider unavailable", extra={"reason": str(exc)})
        return _error(503, "unavailable", str(exc), _request_id(request.scope))

    def store(session: Session) -> StartedLogin:
        started = start_login(session, config, next or "")
        session.commit()
        return started

    with using(ALL_PROJECTS):
        started = await _in_session(svc, store)
    url = await client.authorization_url(started.state, started.nonce, started.verifier)
    response = RedirectResponse(url, status_code=302)
    response.headers["Cache-Control"] = "no-store"
    response.set_cookie(
        LOGIN_COOKIE,
        started.binding,
        max_age=int(config.login_seconds),
        path="/auth",
        **_cookie_options(config),
    )
    return response


async def _verified(
    client: OidcClient, pending: PendingLogin, code: str | None, error: str | None
) -> Claims:
    if error is not None:
        reason = _PRINTABLE.sub("", error)[:100]
        raise OidcError(f"the identity provider did not sign you in: {reason}")
    if not code:
        raise OidcError("the identity provider sent no authorization code")
    id_token = await client.exchange(code, pending.verifier)
    return await client.verify(id_token, pending.nonce)


async def auth_callback(
    request: Request,
    svc: Svc,
    code: Annotated[str | None, Query(max_length=4096)] = None,
    state: Annotated[str | None, Query(max_length=256)] = None,
    error: Annotated[str | None, Query(max_length=256)] = None,
) -> Response:
    """Finish a sign-in: take the login back once, exchange the code, verify
    the ID token, map the user and open a session."""
    client, config = _oidc(svc)
    binding = request.cookies.get(LOGIN_COOKIE)
    request_id = _request_id(request.scope)

    def take(session: Session) -> PendingLogin:
        try:
            return take_login(session, state or "", binding)
        finally:
            session.commit()  # a state is used up even by a failed try

    try:
        with using(ALL_PROJECTS):
            pending = await _in_session(svc, take)
        claims = await _verified(client, pending, code, error)
    except OidcError as exc:
        log.warning("oidc sign-in failed", extra={"reason": str(exc)})
        failed = _error(401, "unauthenticated", str(exc), request_id)
        failed.delete_cookie(LOGIN_COOKIE, path="/auth", **_cookie_options(config))
        return failed
    who = audit.Actor("person", claims.email or f"{claims.issuer} {claims.subject}")
    with audit.acting(audit.Context(who, "sign-in", "sign in", request_id)):
        signed = await asyncio.to_thread(sign_in, svc.sessions, config, claims)
    log.info("signed in", extra={"user": signed.user.id, "session": signed.session.id})
    response = RedirectResponse(pending.next_path, status_code=303)
    response.headers["Cache-Control"] = "no-store"
    response.delete_cookie(LOGIN_COOKIE, path="/auth", **_cookie_options(config))
    response.set_cookie(
        SESSION_COOKIE,
        signed.token,
        max_age=int(config.session_seconds),
        path="/",
        **_cookie_options(config),
    )
    return response


async def auth_logout(request: Request, svc: Svc) -> Response:
    """End this browser's session, if it has one, and forget its cookie."""
    _, config = _oidc(svc)
    _check_origin(config, request)
    cookie = request.cookies.get(SESSION_COOKIE)
    ended = False
    if cookie:

        def end(session: Session) -> bool:
            done = revoke_session(session, cookie)
            session.commit()
            return done

        context = audit.Context(
            audit.Actor("person", "session holder"),
            "sign-in",
            "sign out",
            _request_id(request.scope),
        )
        with using(ALL_PROJECTS), audit.acting(context):
            ended = await _in_session(svc, end)
    response = JSONResponse({"signed_out": ended})
    response.delete_cookie(SESSION_COOKIE, path="/", **_cookie_options(config))
    return response


async def prometheus() -> PlainTextResponse:
    return PlainTextResponse(generate_latest(metrics.REGISTRY), media_type=CONTENT_TYPE_LATEST)


async def request_context(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    incoming = request.headers.get("x-request-id", "")
    request_id = incoming if REQUEST_ID.fullmatch(incoming) else uuid.uuid4().hex
    request.state.request_id = request_id
    start = time.perf_counter()
    with log_context(request_id=request_id):
        response = await call_next(request)
        path = getattr(request.scope.get("route"), "path", "unmatched")
        elapsed = time.perf_counter() - start
        metrics.HTTP_REQUESTS.labels(request.method, path, str(response.status_code)).inc()
        metrics.HTTP_LATENCY.labels(path).observe(elapsed)
        log.info(
            "request",
            extra={
                "method": request.method,
                "route": path,
                "status": response.status_code,
                "duration_ms": round(elapsed * 1000, 2),
            },
        )
    response.headers["X-Request-ID"] = request_id
    return response


async def _evalkit_error(request: Request, exc: Exception) -> Response:
    err = cast(EvalkitError, exc)
    status = STATUS_OF.get(err.code, 500)
    if console.wants_page(request):
        return console.error_page(request, status, err.message)
    return _error(status, err.code, err.message, _request_id(request.scope))


async def _unauthenticated(request: Request, exc: Exception) -> JSONResponse:
    response = _error(
        401, "unauthenticated", "missing or invalid bearer token", _request_id(request.scope)
    )
    response.headers["WWW-Authenticate"] = "Bearer"
    return response


async def _invalid(request: Request, exc: Exception) -> Response:
    errors = cast(RequestValidationError, exc).errors()
    first = errors[0]
    where = ".".join(str(p) for p in first.get("loc", ()) if p != "body") or "body"
    more = f" (and {len(errors) - 1} more)" if len(errors) > 1 else ""
    message = f"{where}: {first.get('msg', 'invalid')}{more}"
    if console.wants_page(request):
        return console.error_page(request, 400, message)
    return _error(400, "invalid_argument", message, _request_id(request.scope))


async def _http_error(request: Request, exc: Exception) -> Response:
    http = cast(StarletteHTTPException, exc)
    codes = {
        404: "not_found",
        405: "method_not_allowed",
        413: "payload_too_large",
        415: "unsupported_media_type",
    }
    code = codes.get(http.status_code, "invalid_argument")
    if console.wants_page(request):
        return console.error_page(request, http.status_code, str(http.detail))
    return _error(http.status_code, code, str(http.detail), _request_id(request.scope))


async def _internal(request: Request, exc: Exception) -> Response:
    log.error("unhandled error", exc_info=exc)
    if console.wants_page(request):
        return console.error_page(request, 500, "evalkit could not show this page.")
    return _error(500, "internal", "internal error", _request_id(request.scope))


def create_app(
    settings: Settings,
    *,
    sessions: sessionmaker[Session] | None = None,
    claude: ClaudeClient | None = None,
    oidc: OidcClient | None = None,
) -> FastAPI:
    if sessions is None:
        sessions = make_session_factory(make_engine(settings.database_url), None)
    book = settings.price_book()
    claude_client = claude or ClaudeClient(book.table(ANTHROPIC), settings.anthropic_api_key)
    providers = ProviderRegistry(settings.provider_configs(), book, claude=claude_client)
    runner = Runner(
        sessions, settings, claude=claude_client, providers=providers, allow_import_paths=False
    )
    worker = None
    if settings.max_active_runs:
        online = None
        if settings.online.evaluators:
            online = OnlineScorer(sessions, settings.online, providers, owner=runner.owner)
        drift = None
        if settings.drift.monitors:
            drift = DriftWatcher(sessions, settings.drift, providers, owner=runner.owner)
        dispatcher = None
        if settings.drift.webhooks:
            dispatcher = Dispatcher(
                sessions, settings.drift.webhooks, settings.drift.delivery, owner=runner.owner
            )
        worker = Worker(
            sessions,
            runner,
            slots=settings.max_active_runs,
            poll_seconds=settings.worker_poll_seconds,
            drain_seconds=settings.drain_seconds,
            listen=listen_url(settings.database_url),
            online=online,
            drift=drift,
            alerts=dispatcher,
        )
    ingestor = Ingestor(
        sessions,
        settings.traces,
        Redactor(settings.redaction),
        evaluators=settings.online.evaluators,
    )
    sign_in_client = oidc or (None if settings.oidc is None else OidcClient(settings.oidc))
    svc = Services(settings, sessions, runner, worker, ingestor, oidc=sign_in_client)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        stop = asyncio.Event()
        serving = None if worker is None else asyncio.create_task(worker.serve(stop))
        try:
            yield
        finally:
            stop.set()
            if serving is not None:
                await serving
            await providers.aclose()
            await claude_client.aclose()
            if sign_in_client is not None:
                await sign_in_client.aclose()

    app = FastAPI(
        title="evalkit",
        version="1",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        # Operation ids are the handlers' names, which the TypeScript client
        # (sdk/typescript, generated by evalkit.tsgen) turns into its methods.
        generate_unique_id_function=_operation_id,
    )
    app.state.services = svc
    app.middleware("http")(request_context)
    app.add_exception_handler(EvalkitError, _evalkit_error)
    app.add_exception_handler(_UnauthenticatedError, _unauthenticated)
    app.add_exception_handler(RequestValidationError, _invalid)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    app.add_exception_handler(Exception, _internal)
    app.add_api_route("/healthz", healthz, methods=["GET"])
    if sign_in_client is not None:
        _add_auth_routes(app)
    app.add_api_route("/metrics", prometheus, methods=["GET"], dependencies=[Depends(authorize)])
    app.include_router(router)
    console_routes.install(app, sign_in=sign_in_client is not None)
    check_routes(_declared_routes(app))
    return app


def _operation_id(route: APIRoute) -> str:
    return route.name


def _add_auth_routes(app: FastAPI) -> None:
    app.add_api_route("/auth/login", auth_login, methods=["GET"])
    app.add_api_route("/auth/callback", auth_callback, methods=["GET"])
    app.add_api_route("/auth/logout", auth_logout, methods=["POST"])


def _declared_routes(app: FastAPI) -> list[tuple[str, str]]:
    """Every (method, path) the app serves: its own routes and the /v1 router's."""
    routes = [r for r in (*app.routes, *router.routes) if isinstance(r, APIRoute)]
    return [(method, r.path) for r in routes for method in r.methods or ()]


def build(settings: Settings) -> tuple[ASGIApp, Engine]:
    """The production app: migrations applied, body limit in front."""
    if not settings.auth_enabled and not settings.host_is_loopback:
        raise ConfigError(
            "refusing to listen on a non-loopback address without authentication: "
            "set EVALKIT_API_TOKENS or EVALKIT_REQUIRE_AUTH=1"
        )
    engine = make_engine(settings.database_url)
    upgrade(engine)
    # No default project: a session opened outside a request's project (or a
    # worker's explicit scope) is refused rather than written into one.
    app = create_app(settings, sessions=make_session_factory(engine, None))
    return BodyLimit(app, settings.max_body_bytes), engine


def serve(settings: Settings) -> None:
    configure_logging(settings.log_level)
    scrubber.register(*settings.secret_values())
    asgi, engine = build(settings)
    log.info("listening", extra={"host": settings.host, "port": settings.port})
    try:
        uvicorn.run(
            asgi,
            host=settings.host,
            port=settings.port,
            log_config=None,
            access_log=False,
            server_header=False,
            timeout_graceful_shutdown=30,
        )
    finally:
        engine.dispose()
