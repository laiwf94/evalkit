"""Who may do what: roles, permissions, and the permission every route needs.

Every API route is listed in :data:`ROUTES` with the one permission it needs,
and every role in :data:`ROLE_PERMISSIONS` with the permissions it grants. The
API checks the two tables on every request and nowhere else: a handler never
decides access on its own, so reading these tables says exactly what each role
can do. :func:`check_routes` refuses to start an app with a route that is not
in the table, or an entry that names no route, so a new endpoint cannot ship
without a decision about who may call it.

Roles are ordered, each granting everything the one below it grants:

* ``viewer`` reads everything in the project: datasets, runs and their
  results, prompts, generations, annotation queues, stored traces and drift
  monitors, members and keys' names, and the audit log of who changed what
  (``evalkit.audit``).
  Comparing and planning are reads, though they are POSTs.
* ``editor`` also writes: imports and edits datasets, starts, resumes and
  cancels runs, pushes prompts and moves their labels, reviews generated
  cases, labels and adjudicates annotation tasks and sends traces.
* ``admin`` also manages the project's people: adds members and changes
  their roles, creates service accounts, and issues and revokes keys for
  them; and sets the project's run budgets (``evalkit.budget``).

Every role may issue and revoke its own keys (``keys:own``); a key never
carries more than its holder's role in its project. The operator, who holds a
token from ``EVALKIT_API_TOKENS`` or calls a server without authentication on
a loopback address, has every permission in every project, including the ones
no role grants (``metrics:read``, the process-wide Prometheus metrics).

The web console's pages (``evalkit.console``) are in :data:`CONSOLE_ROUTES`,
with the same permissions as the API routes they show, so a role sees the
same things in a browser as through the API.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from enum import StrEnum
from typing import Final


class Role(StrEnum):
    VIEWER = "viewer"
    EDITOR = "editor"
    ADMIN = "admin"


ROLES: Final = tuple(Role)
_RANK: Final = {role: rank for rank, role in enumerate(ROLES)}


def parse_role(value: str) -> Role:
    try:
        return Role(value.strip().lower())
    except ValueError:
        raise ValueError(f"role {value!r}: one of {', '.join(ROLES)}") from None


def at_most(role: Role, cap: Role | None) -> Role:
    """``role``, lowered to ``cap`` when one is given."""
    if cap is None or _RANK[role] <= _RANK[cap]:
        return role
    return cap


def outranks(role: Role, other: Role) -> bool:
    return _RANK[role] > _RANK[other]


class Permission(StrEnum):
    PROJECT_READ = "project:read"
    DATASETS_READ = "datasets:read"
    DATASETS_WRITE = "datasets:write"
    GENERATIONS_READ = "generations:read"
    GENERATIONS_REVIEW = "generations:review"
    ANNOTATIONS_READ = "annotations:read"
    ANNOTATIONS_WRITE = "annotations:write"
    PROMPTS_READ = "prompts:read"
    PROMPTS_WRITE = "prompts:write"
    TRACES_READ = "traces:read"
    TRACES_WRITE = "traces:write"
    RUNS_READ = "runs:read"
    RUNS_WRITE = "runs:write"
    BUDGET_READ = "budget:read"
    BUDGET_ADMIN = "budget:admin"
    AUDIT_READ = "audit:read"
    MEMBERS_READ = "members:read"
    MEMBERS_ADMIN = "members:admin"
    KEYS_OWN = "keys:own"
    KEYS_ADMIN = "keys:admin"
    # The operator's own: no role grants these.
    METRICS_READ = "metrics:read"


P = Permission

_VIEWER: Final = frozenset(
    {
        P.PROJECT_READ,
        P.DATASETS_READ,
        P.GENERATIONS_READ,
        P.ANNOTATIONS_READ,
        P.PROMPTS_READ,
        P.TRACES_READ,
        P.RUNS_READ,
        P.BUDGET_READ,
        P.MEMBERS_READ,
        P.KEYS_OWN,
        P.AUDIT_READ,
    }
)
_EDITOR: Final = _VIEWER | {
    P.DATASETS_WRITE,
    P.GENERATIONS_REVIEW,
    P.ANNOTATIONS_WRITE,
    P.PROMPTS_WRITE,
    P.TRACES_WRITE,
    P.RUNS_WRITE,
}
_ADMIN: Final = _EDITOR | {P.MEMBERS_ADMIN, P.KEYS_ADMIN, P.BUDGET_ADMIN}

ROLE_PERMISSIONS: Final[Mapping[Role, frozenset[Permission]]] = {
    Role.VIEWER: _VIEWER,
    Role.EDITOR: _EDITOR,
    Role.ADMIN: _ADMIN,
}

OPERATOR_PERMISSIONS: Final = frozenset(Permission)


# (method, path template) -> the permission the route needs. Paths are as the
# app declares them, with the /v1 prefix.
ROUTES: Final[Mapping[tuple[str, str], Permission]] = {
    ("GET", "/metrics"): P.METRICS_READ,
    ("GET", "/v1/projects"): P.PROJECT_READ,
    ("GET", "/v1/me"): P.PROJECT_READ,
    # Datasets
    ("GET", "/v1/datasets"): P.DATASETS_READ,
    ("POST", "/v1/datasets/{name}"): P.DATASETS_WRITE,
    ("PATCH", "/v1/datasets/{name}"): P.DATASETS_WRITE,
    ("GET", "/v1/datasets/{name}/log"): P.DATASETS_READ,
    ("GET", "/v1/datasets/{name}/diff"): P.DATASETS_READ,
    ("GET", "/v1/datasets/{name}/versions/{version}"): P.DATASETS_READ,
    ("GET", "/v1/datasets/{name}/versions/{version}/lineage"): P.DATASETS_READ,
    ("GET", "/v1/datasets/{name}/versions/{version}/export"): P.DATASETS_READ,
    # Generated cases
    ("GET", "/v1/generations"): P.GENERATIONS_READ,
    ("GET", "/v1/generations/{generation_id}"): P.GENERATIONS_READ,
    ("GET", "/v1/generations/{generation_id}/drafts"): P.GENERATIONS_READ,
    ("POST", "/v1/generations/{generation_id}/approve"): P.GENERATIONS_REVIEW,
    ("POST", "/v1/generations/{generation_id}/reject"): P.GENERATIONS_REVIEW,
    ("POST", "/v1/promotions"): P.GENERATIONS_REVIEW,
    # Annotation
    ("POST", "/v1/annotation-queues"): P.ANNOTATIONS_WRITE,
    ("GET", "/v1/annotation-queues"): P.ANNOTATIONS_READ,
    ("GET", "/v1/annotation-queues/{queue}"): P.ANNOTATIONS_READ,
    ("GET", "/v1/annotation-queues/{queue}/tasks"): P.ANNOTATIONS_READ,
    ("POST", "/v1/annotation-queues/{queue}/claim"): P.ANNOTATIONS_WRITE,
    ("POST", "/v1/annotation-queues/{queue}/submit"): P.ANNOTATIONS_WRITE,
    ("POST", "/v1/annotation-queues/{queue}/skip"): P.ANNOTATIONS_WRITE,
    ("POST", "/v1/annotation-queues/{queue}/adjudicate"): P.ANNOTATIONS_WRITE,
    ("GET", "/v1/annotation-queues/{queue}/export"): P.ANNOTATIONS_READ,
    # Prompts
    ("GET", "/v1/prompts"): P.PROMPTS_READ,
    ("GET", "/v1/prompts/{name}"): P.PROMPTS_READ,
    ("POST", "/v1/prompts/{name}/versions"): P.PROMPTS_WRITE,
    ("GET", "/v1/prompts/{name}/versions/{selector}"): P.PROMPTS_READ,
    ("GET", "/v1/prompts/{name}/diff"): P.PROMPTS_READ,
    ("PUT", "/v1/prompts/{name}/labels/{label}"): P.PROMPTS_WRITE,
    # Traces
    ("POST", "/v1/traces"): P.TRACES_WRITE,
    # Runs and their analysis
    ("POST", "/v1/runs"): P.RUNS_WRITE,
    ("GET", "/v1/runs"): P.RUNS_READ,
    ("GET", "/v1/runs/{run_id}"): P.RUNS_READ,
    ("GET", "/v1/runs/{run_id}/samples"): P.RUNS_READ,
    ("GET", "/v1/runs/{run_id}/results"): P.RUNS_READ,
    ("GET", "/v1/runs/{run_id}/results/{case_id:path}/trajectory"): P.RUNS_READ,
    ("POST", "/v1/runs/{run_id}/resume"): P.RUNS_WRITE,
    ("POST", "/v1/runs/{run_id}/cancel"): P.RUNS_WRITE,
    ("POST", "/v1/matrices"): P.RUNS_WRITE,
    ("GET", "/v1/matrices/{matrix_id}"): P.RUNS_READ,
    ("POST", "/v1/compare"): P.RUNS_READ,
    ("POST", "/v1/plan"): P.RUNS_READ,
    # People and keys
    # Budgets
    ("GET", "/v1/budget"): P.BUDGET_READ,
    ("PUT", "/v1/budget"): P.BUDGET_ADMIN,
    ("GET", "/v1/runs/{run_id}/budget"): P.BUDGET_READ,
    # The audit log
    ("GET", "/v1/audit"): P.AUDIT_READ,
    ("GET", "/v1/members"): P.MEMBERS_READ,
    ("POST", "/v1/members"): P.MEMBERS_ADMIN,
    ("PUT", "/v1/members/{user_id}"): P.MEMBERS_ADMIN,
    ("DELETE", "/v1/members/{user_id}"): P.MEMBERS_ADMIN,
    ("POST", "/v1/service-accounts"): P.MEMBERS_ADMIN,
    # Listing, issuing and revoking keys check KEYS_ADMIN in the handler only
    # to widen "your own keys" to "any key in the project".
    ("GET", "/v1/keys"): P.KEYS_OWN,
    ("POST", "/v1/keys"): P.KEYS_OWN,
    ("DELETE", "/v1/keys/{key_id}"): P.KEYS_OWN,
}

# Sign-in (evalkit.oidc): how a browser gets a session in the first place, so
# anyone may call them; sign-out ends only the caller's own session. The app
# serves them only when sign-in is configured.
SIGN_IN: Final = frozenset(
    {("GET", "/auth/login"), ("GET", "/auth/callback"), ("POST", "/auth/logout")}
)
# The web console (evalkit.console). A page that shows one project names it in
# its path, and needs a permission in it, like the API route it mirrors.
CONSOLE_ROUTES: Final[Mapping[tuple[str, str], Permission]] = {
    ("GET", "/console/p/{project}"): P.PROJECT_READ,
    ("GET", "/console/p/{project}/datasets"): P.DATASETS_READ,
    ("GET", "/console/p/{project}/datasets/{name}"): P.DATASETS_READ,
    ("GET", "/console/p/{project}/datasets/{name}/versions/{version}"): P.DATASETS_READ,
    ("GET", "/console/p/{project}/datasets/{name}/diff"): P.DATASETS_READ,
    ("GET", "/console/p/{project}/runs"): P.RUNS_READ,
    ("GET", "/console/p/{project}/runs/{run_id}"): P.RUNS_READ,
    ("GET", "/console/p/{project}/compare"): P.RUNS_READ,
    ("GET", "/console/p/{project}/queues"): P.ANNOTATIONS_READ,
    ("GET", "/console/p/{project}/queues/{queue}"): P.ANNOTATIONS_READ,
    # The workspace is for labelling, so showing it needs the right to label.
    ("GET", "/console/p/{project}/queues/{queue}/label"): P.ANNOTATIONS_WRITE,
    ("POST", "/console/p/{project}/queues/{queue}/label"): P.ANNOTATIONS_WRITE,
    ("POST", "/console/p/{project}/queues/{queue}/adjudicate"): P.ANNOTATIONS_WRITE,
    ("GET", "/console/p/{project}/generations"): P.GENERATIONS_READ,
    ("GET", "/console/p/{project}/generations/{generation_id}"): P.GENERATIONS_READ,
    ("POST", "/console/p/{project}/generations/{generation_id}/review"): P.GENERATIONS_REVIEW,
    # Stored traces and the drift monitors over them: reads only, so viewers.
    ("GET", "/console/p/{project}/traces"): P.TRACES_READ,
    ("GET", "/console/p/{project}/traces/{trace_id}"): P.TRACES_READ,
    ("GET", "/console/p/{project}/drift"): P.TRACES_READ,
    ("GET", "/console/p/{project}/drift/{monitor}"): P.TRACES_READ,
    # Promotion, previewed or stored, like POST /v1/promotions with or without
    # dry_run: the preview is the reviewer's first look at the drafts.
    ("GET", "/console/p/{project}/promote"): P.GENERATIONS_REVIEW,
    ("POST", "/console/p/{project}/promote"): P.GENERATIONS_REVIEW,
    # The playground: reading prompts and the runs of a trial, starting a
    # trial (two runs, like POST /v1/runs), and promoting its edit (a new
    # version and a label move, like the prompt registry's API).
    ("GET", "/console/p/{project}/playground"): P.PROMPTS_READ,
    ("GET", "/console/p/{project}/playground/{name}"): P.PROMPTS_READ,
    ("POST", "/console/p/{project}/playground/{name}"): P.RUNS_WRITE,
    ("GET", "/console/p/{project}/playground/{name}/trials/{base}/{edit}"): P.RUNS_READ,
    ("GET", "/console/p/{project}/playground/{name}/trials/{base}/{edit}/events"): P.RUNS_READ,
    (
        "POST",
        "/console/p/{project}/playground/{name}/trials/{base}/{edit}/promote",
    ): P.PROMPTS_WRITE,
}
# Console pages that need a signed-in caller but no project: the list of the
# caller's own projects.
CONSOLE_SIGNED_IN: Final = frozenset({("GET", "/console")})
# The console's static files, which hold no data, and its sign-out, which
# ends only the caller's own session (served only when sign-in is configured).
CONSOLE_PUBLIC: Final = frozenset(
    {("GET", "/console/static/{name}"), ("POST", "/console/sign-out")}
)
# Routes anyone may call: liveness, which says nothing about any project, and sign-in.
PUBLIC: Final = frozenset({("GET", "/healthz")}) | SIGN_IN | CONSOLE_PUBLIC


def permission_for(method: str, path: str) -> Permission | None:
    return ROUTES.get((method.upper(), path))


def console_permission_for(method: str, path: str) -> Permission | None:
    return CONSOLE_ROUTES.get((method.upper(), path))


def allows(role: Role, permission: Permission) -> bool:
    return permission in ROLE_PERMISSIONS[role]


def check_routes(routes: Iterable[tuple[str, str]]) -> None:
    """Refuse an app whose routes and the tables disagree: a route with no
    permission, or a permission for a route that does not exist."""
    declared = {(m.upper(), p) for m, p in routes if m.upper() != "HEAD"}
    missing = sorted(declared - ROUTES.keys() - CONSOLE_ROUTES.keys() - CONSOLE_SIGNED_IN - PUBLIC)
    if missing:
        raise RuntimeError(f"routes without a permission in evalkit.authz.ROUTES: {missing}")
    stale = sorted((ROUTES.keys() | CONSOLE_ROUTES.keys() | CONSOLE_SIGNED_IN) - declared)
    if stale:
        raise RuntimeError(f"evalkit.authz names routes the app does not have: {stale}")


__all__ = [
    "CONSOLE_PUBLIC",
    "CONSOLE_ROUTES",
    "CONSOLE_SIGNED_IN",
    "OPERATOR_PERMISSIONS",
    "PUBLIC",
    "ROLES",
    "ROLE_PERMISSIONS",
    "ROUTES",
    "SIGN_IN",
    "Permission",
    "Role",
    "allows",
    "at_most",
    "check_routes",
    "console_permission_for",
    "outranks",
    "parse_role",
    "permission_for",
]
