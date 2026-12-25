"""Sessions scoped to one project: the only way evalkit reads or writes a
project-owned table.

A session from :func:`scoped_sessions` carries its project in ``Session.info``.
Two listeners, registered on every ``Session``, enforce it:

* Every ORM statement (SELECT, UPDATE, DELETE, and the loads behind
  relationships) gets ``project_id = <project>`` added for every project-owned
  entity it touches, aliases and joins included, through
  ``with_loader_criteria``. A row of another project is never returned,
  changed or deleted, whatever the ``WHERE`` clause says, so code that looks a
  row up by id gets "not found" for another project's id.
* Every INSERT executed through the session writes the session's project into
  ``project_id`` (the column's default reads it), and a flush stamps new
  objects with it. An object whose ``project_id`` names another project, or
  one that is moved to another project, is refused at flush.

A session without a project, a plain ``Session``, cannot touch a project-owned
table at all: the statement raises :class:`ProjectScopeError` before it reaches
the database. So can a Core statement (``select(Model.__table__)``, or
``insert(Model.__table__)``) that names a project-owned table, because the
criteria above only attach to ORM entities; evalkit always goes through the
mapped classes. Raw SQL (``text``) is not inspected: the only raw SQL that
touches project tables is trace ingestion on PostgreSQL, which writes the
session's project itself (``evalkit.traces``).

:data:`ALL_PROJECTS` is the explicit scope of the operator's own processes that
work across projects (queues and sweeps): it reads every project's rows, and
can only write a row whose ``project_id`` is set.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Final

from sqlalchemy import Engine, Insert, event, inspect, select
from sqlalchemy.orm import ORMExecuteState, Session, UOWTransaction, sessionmaker
from sqlalchemy.orm import with_loader_criteria as _with_loader_criteria
from sqlalchemy.sql import ClauseElement, Executable
from sqlalchemy.sql.util import find_tables

from evalkit.db.models import (
    DEFAULT_PROJECT,
    Base,
    Project,
    ProjectOwned,
    ProjectScopeError,
    _writing_project,
)

# The key in Session.info.
SCOPE_KEY: Final = "evalkit_project"


class _AllProjects:
    """The scope of a process that works across projects."""

    _instance: _AllProjects | None = None

    def __new__(cls) -> _AllProjects:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "ALL_PROJECTS"


ALL_PROJECTS: Final = _AllProjects()

Scope = str | _AllProjects

# Every project-owned table, by name, for checking Core statements.
OWNED_TABLES: Final = frozenset(
    str(getattr(mapper.local_table, "name", ""))
    for mapper in Base.registry.mappers
    if issubclass(mapper.class_, ProjectOwned)
)


def scoped_sessions(engine: Engine, project: Scope) -> sessionmaker[Session]:
    """Sessions that read and write only ``project`` (or, with
    :data:`ALL_PROJECTS`, read every project)."""
    return sessionmaker(engine, expire_on_commit=False, info={SCOPE_KEY: _checked(project)})


# The project of the work in progress: set by ``using`` (an API request, a CLI
# command, one queued item a loop handles) and read by ``ProjectSessions``.
# asyncio tasks and ``asyncio.to_thread`` copy it, so everything a request or a
# run starts inherits its project.
_current: ContextVar[Scope | None] = ContextVar("evalkit_current_project", default=None)


@contextmanager
def using(project: Scope) -> Iterator[Scope]:
    """Run the block in ``project``: every session a ``ProjectSessions`` opens
    inside it, in this task and in the tasks and threads it starts, reads and
    writes ``project`` (or, with :data:`ALL_PROJECTS`, reads every project)."""
    token = _current.set(_checked(project))
    try:
        yield project
    finally:
        _current.reset(token)


def enter(project: Scope) -> None:
    """Choose ``project`` for the rest of the current context, without a block
    to end it. Only for a context that ends with the work: the task an ASGI
    server runs one request in, where a dependency chooses the project for the
    handler that follows."""
    _current.set(_checked(project))


def current_scope() -> Scope | None:
    """The project ``using`` chose for the work in progress, if any."""
    return _current.get()


class ProjectSessions(sessionmaker[Session]):
    """A session factory whose sessions take their project from ``using``.

    evalkit's long-lived objects (the runner, the worker, the trace ingestor,
    the online scorer) hold one factory and serve every project with it: each
    session is scoped to the project of the work that opens it. Outside any
    ``using`` block a session gets ``default``; with ``default=None`` (the API
    server) it is refused, so a code path that forgot to choose a project fails
    instead of quietly writing into one."""

    def __init__(self, engine: Engine, default: Scope | None = DEFAULT_PROJECT) -> None:
        super().__init__(engine, expire_on_commit=False)
        self.default = None if default is None else _checked(default)

    def __call__(self, **local_kw: Any) -> Session:
        scope = _current.get()
        if scope is None:
            scope = self.default
        if scope is None:
            raise ProjectScopeError(
                "no project chosen for this work; wrap it in evalkit.db.scoped.using(project)"
            )
        info = {**local_kw.pop("info", {}), SCOPE_KEY: scope}
        return super().__call__(info=info, **local_kw)


def project_ids(sessions: sessionmaker[Session]) -> list[str]:
    """Every project's id, in order."""
    with sessions() as session:
        return list(session.scalars(select(Project.id).order_by(Project.id)))


def find_project(session: Session, ref: str) -> Project | None:
    """The project whose id or slug is ``ref``."""
    found = session.get(Project, ref) if 0 < len(ref) <= 32 else None
    if found is None:
        found = session.scalars(select(Project).where(Project.slug == ref)).first()
    return found


def scoped(session: Session, project: Scope) -> Session:
    """Scope an existing session, which must not have been used yet. For code
    handed a bare ``Session`` (tests, one-off scripts)."""
    if SCOPE_KEY in session.info and session.info[SCOPE_KEY] != project:
        raise ProjectScopeError("a session's project cannot be changed once set")
    session.info[SCOPE_KEY] = _checked(project)
    return session


def project_of(session: Session) -> str:
    """The one project ``session`` reads and writes. Raises for a session
    without a project or one scoped to every project."""
    scope = session.info.get(SCOPE_KEY)
    if not isinstance(scope, str):
        raise ProjectScopeError(f"this session is scoped to {scope or 'no project'}, not one")
    return scope


def scope_of(session: Session) -> Scope | None:
    scope = session.info.get(SCOPE_KEY)
    return scope if isinstance(scope, str | _AllProjects) else None


def ensure_project(session: Session, project_id: str, slug: str, name: str) -> Project:
    """Create a project if it does not exist (by id) and return it. Projects
    are not project-owned, so any session may do this."""
    existing = session.get(Project, project_id)
    if existing is not None:
        return existing
    project = Project(id=_checked(project_id), slug=slug, name=name)
    session.add(project)
    session.flush()
    return project


def _checked(project: Scope) -> Scope:
    if isinstance(project, _AllProjects):
        return project
    if not isinstance(project, str) or not 0 < len(project) <= 32:
        raise ProjectScopeError(f"a project id is 1 to 32 characters, not {project!r}")
    return project


# Listeners ------------------------------------------------------------------


def _criteria(project: str) -> Any:
    # The project is a closure variable, so it becomes a bound parameter and the
    # compiled statement is cached once for every project.
    return _with_loader_criteria(
        ProjectOwned,
        lambda cls: cls.project_id == project,
        include_aliases=True,
    )


def _touches_owned_table(statement: Executable) -> bool:
    if not isinstance(statement, ClauseElement):
        return False
    return any(
        getattr(t, "name", None) in OWNED_TABLES
        for t in find_tables(statement, include_crud=True, include_joins=True)
    )


@event.listens_for(Session, "do_orm_execute")
def _scope_statement(state: ORMExecuteState) -> Any:
    if state.is_column_load:
        # Refreshing attributes of an object this session already loaded (or
        # wrote) in scope, by primary key.
        return None
    # The selected entities answer most statements without walking the
    # statement; a count over ``select_from(Model)`` or a Core statement needs
    # the walk.
    owned = any(issubclass(m.class_, ProjectOwned) for m in state.all_mappers)
    if not owned:
        if not _touches_owned_table(state.statement):
            return None
        if not state.is_orm_statement:
            raise ProjectScopeError(
                "a Core statement names a project-owned table; use the mapped class "
                "so the statement can be scoped"
            )
    scope = state.session.info.get(SCOPE_KEY)
    if scope is None:
        raise ProjectScopeError(
            "a project-owned table was queried by a session without a project; "
            "use a session from evalkit.db.scoped"
        )
    if isinstance(state.statement, Insert):
        token = _writing_project.set(scope if isinstance(scope, str) else None)
        try:
            return state.invoke_statement()
        finally:
            _writing_project.reset(token)
    if isinstance(scope, str):
        state.statement = state.statement.options(_criteria(scope))
    return None


@event.listens_for(Session, "before_flush")
def _stamp_and_check(session: Session, _flush: UOWTransaction, _instances: Any) -> None:
    owned_new = [o for o in session.new if isinstance(o, ProjectOwned)]
    owned_dirty = [o for o in session.dirty if isinstance(o, ProjectOwned)]
    owned_deleted = [o for o in session.deleted if isinstance(o, ProjectOwned)]
    if not (owned_new or owned_dirty or owned_deleted):
        return
    scope = session.info.get(SCOPE_KEY)
    if scope is None:
        raise ProjectScopeError(
            "a project-owned row was written by a session without a project; "
            "use a session from evalkit.db.scoped"
        )
    for obj in owned_new:
        if obj.project_id is None:
            if not isinstance(scope, str):
                raise ProjectScopeError(
                    f"{type(obj).__name__}: a session scoped to every project must set project_id"
                )
            obj.project_id = scope
        elif isinstance(scope, str) and obj.project_id != scope:
            raise ProjectScopeError(
                f"{type(obj).__name__} of project {obj.project_id!r} written in project {scope!r}"
            )
    for obj in owned_dirty:
        if inspect(obj).attrs.project_id.history.deleted:  # type: ignore[union-attr]
            raise ProjectScopeError(f"{type(obj).__name__}: a row cannot move to another project")
    if isinstance(scope, str):
        for obj in owned_deleted:
            if obj.project_id != scope:
                raise ProjectScopeError(
                    f"{type(obj).__name__} of project {obj.project_id!r} "
                    f"deleted in project {scope!r}"
                )


__all__ = [
    "ALL_PROJECTS",
    "DEFAULT_PROJECT",
    "OWNED_TABLES",
    "SCOPE_KEY",
    "ProjectScopeError",
    "ProjectSessions",
    "Scope",
    "current_scope",
    "ensure_project",
    "enter",
    "find_project",
    "project_ids",
    "project_of",
    "scope_of",
    "scoped",
    "scoped_sessions",
    "using",
]
