"""The audit log: who changed what, written in the same transaction as the change.

Work done on behalf of a caller runs inside an audit context (``acting``, or
``enter`` for the task an ASGI server runs one request in): the caller (the
operator, a person or a service account, and the key they used), how they came
(``api``, ``cli``, ``sign-in`` or ``console``) and what they asked for (the route, or the
CLI command). Every session committed while the context is active gets one
``audit_log`` row per project it changed, added just before the commit, so the
entry and the change are committed together or not at all: there is no change
without its entry, and no entry for a change that was rolled back.

What a transaction changed is recorded by listeners on every ``Session``:

* a flush records each inserted, updated (with a real change) and deleted
  object, by table, with its primary key;
* an ORM ``insert``/``update``/``delete`` statement records its table and the
  number of rows the database reports;
* raw SQL is not seen, so the one place that writes with it (trace ingestion
  on PostgreSQL) calls :func:`note` itself.

The entry goes to the session's project. A session scoped to every project
(operator processes, sign-in, which syncs roles in several projects) files
each object under the project of its row, and statements and rows of tables
that belong to no project under no project.

Not audited: the work of a run once it has been created (its results, leases
and aggregates are consequences of the audited request that queued or resumed
it, and a run writes thousands of rows), and the background loops of a worker
(online scoring, drift, alert delivery, sweeps it runs on a timer). Both run
outside any audit context (:func:`suspended`). Reads are never audited.
"""

from __future__ import annotations

import getpass
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Final

from sqlalchemy import event, inspect, select
from sqlalchemy.orm import ORMExecuteState, Session, UOWTransaction

from evalkit.db.models import AuditEntry, ProjectOwned, as_utc, utcnow
from evalkit.db.scoped import SCOPE_KEY

# Keys recorded per table and transaction; the counts are always complete.
MAX_KEYS: Final = 20
CHANGES_KEY: Final = "evalkit_audit_changes"
OPS: Final = ("insert", "update", "delete")
VIA: Final = ("api", "cli", "sign-in", "console")


@dataclass(frozen=True)
class Actor:
    """Who a change is made for: ``operator``, ``person`` or ``service``."""

    kind: str
    label: str
    id: str | None = None
    key_id: str | None = None


OPERATOR: Final = Actor("operator", "operator")


def local_operator() -> Actor:
    """The operator at a terminal, named by their login where it is known."""
    try:
        login = getpass.getuser()
    except (OSError, KeyError):
        return OPERATOR
    return Actor("operator", f"operator ({login[:200]})")


@dataclass(frozen=True)
class Context:
    actor: Actor
    via: str
    action: str
    request_id: str | None = None

    def __post_init__(self) -> None:
        if self.via not in VIA:
            raise ValueError(f"audit via must be one of {VIA}, not {self.via!r}")


_current: ContextVar[Context | None] = ContextVar("evalkit_audit", default=None)


@contextmanager
def acting(context: Context) -> Iterator[Context]:
    """Audit every transaction committed in the block, in this task and the
    tasks and threads it starts, as made by ``context``."""
    token = _current.set(context)
    try:
        yield context
    finally:
        _current.reset(token)


def enter(context: Context) -> None:
    """``acting`` for the rest of the current context: only for a context that
    ends with the work (the task an ASGI server runs one request in)."""
    _current.set(context)


@contextmanager
def suspended() -> Iterator[None]:
    """Audit nothing committed in the block: a run's own work, a worker loop."""
    token = _current.set(None)
    try:
        yield
    finally:
        _current.reset(token)


def current() -> Context | None:
    return _current.get()


def note(
    session: Session, table: str, op: str, *, count: int = 1, key: Any = None, project: Any = ...
) -> None:
    """Record a change the listeners cannot see (raw SQL). ``project``
    defaults to the session's own."""
    if _current.get() is None:
        return
    _note(session, _project_for(session, project), table, op, count=count, key=key)


# Reading ---------------------------------------------------------------------


@dataclass(frozen=True)
class EntryInfo:
    id: int
    project_id: str | None
    at: datetime
    actor_kind: str
    actor_id: str | None
    actor: str
    key_id: str | None
    via: str
    action: str
    request_id: str | None
    changes: dict[str, Any]

    def json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "project": self.project_id,
            "at": self.at.isoformat().replace("+00:00", "Z"),
            "actor": {
                "kind": self.actor_kind,
                "id": self.actor_id,
                "name": self.actor,
                "key": self.key_id,
            },
            "via": self.via,
            "action": self.action,
            "request_id": self.request_id,
            "changes": self.changes,
        }


def entries(
    session: Session,
    project: str | None,
    *,
    before: int | None = None,
    limit: int = 100,
    actor_id: str | None = None,
    table: str | None = None,
) -> list[EntryInfo]:
    """A project's entries (``None``: changes that belong to no project), newest
    first, ``limit`` at most, before entry id ``before`` for the next page.
    ``table`` keeps entries that changed that table."""
    query = select(AuditEntry).order_by(AuditEntry.id.desc())
    query = query.where(
        AuditEntry.project_id.is_(None) if project is None else AuditEntry.project_id == project
    )
    if before is not None:
        query = query.where(AuditEntry.id < before)
    if actor_id is not None:
        query = query.where(AuditEntry.actor_id == actor_id)
    found: list[EntryInfo] = []
    # The table filter reads JSON, which the two databases spell differently;
    # filtering here keeps it portable, scanning a bounded number of rows.
    scan = limit if table is None else limit * 20
    for row in session.scalars(query.limit(scan)):
        if table is not None and table not in row.changes:
            continue
        found.append(_info(row))
        if len(found) >= limit:
            break
    return found


def _info(row: AuditEntry) -> EntryInfo:
    return EntryInfo(
        id=row.id,
        project_id=row.project_id,
        at=as_utc(row.at),
        actor_kind=row.actor_kind,
        actor_id=row.actor_id,
        actor=row.actor,
        key_id=row.key_id,
        via=row.via,
        action=row.action,
        request_id=row.request_id,
        changes=dict(row.changes),
    )


# Listeners -------------------------------------------------------------------

_TABLE: Final = AuditEntry.__tablename__
_UNSET: Final = ...


def _project_for(session: Session, row_project: Any = _UNSET) -> str | None:
    scope = session.info.get(SCOPE_KEY)
    if isinstance(scope, str):
        return scope
    if isinstance(row_project, str):
        return row_project
    return None


def _note(
    session: Session, project: str | None, table: str, op: str, *, count: int, key: Any
) -> None:
    if table == _TABLE or count == 0:
        return
    by_project: dict[str | None, dict[str, dict[str, Any]]] = session.info.setdefault(
        CHANGES_KEY, {}
    )
    tables = by_project.setdefault(project, {})
    entry = tables.setdefault(table, {"insert": 0, "update": 0, "delete": 0, "keys": []})
    # A count the database could not report (-1) still records that rows changed.
    entry[op] += max(count, 1)
    if key is not None and len(entry["keys"]) < MAX_KEYS and key not in entry["keys"]:
        entry["keys"].append(key)


def _key_of(obj: Any) -> Any:
    state = inspect(obj)
    # A new object has its key now, though not yet its identity in the session.
    values = state.mapper.primary_key_from_instance(obj)
    if all(v is None for v in values):
        return None
    plain = [
        v.isoformat()
        if isinstance(v, datetime)
        else v
        if isinstance(v, str | int | float | bool) or v is None
        else str(v)
        for v in values
    ]
    return plain[0] if len(plain) == 1 else plain


def _table_of(obj: Any) -> str:
    return str(getattr(inspect(obj).mapper.local_table, "name", type(obj).__name__))


def _record_objects(session: Session, objects: Sequence[Any], op: str) -> None:
    for obj in objects:
        row_project = obj.project_id if isinstance(obj, ProjectOwned) else _UNSET
        _note(
            session,
            _project_for(session, row_project),
            _table_of(obj),
            op,
            count=1,
            key=_key_of(obj),
        )


@event.listens_for(Session, "after_flush")
def _record_flush(session: Session, _flush: UOWTransaction) -> None:
    if _current.get() is None:
        return
    # The lists still hold what this flush wrote; new objects now have their keys.
    _record_objects(session, list(session.new), "insert")
    dirty = [o for o in session.dirty if session.is_modified(o, include_collections=False)]
    _record_objects(session, dirty, "update")
    _record_objects(session, list(session.deleted), "delete")


def _record_statement(state: ORMExecuteState) -> Any:
    if _current.get() is None or not (state.is_insert or state.is_update or state.is_delete):
        return None
    op = "insert" if state.is_insert else "update" if state.is_update else "delete"
    mapper = state.bind_mapper
    table = getattr(mapper.local_table, "name", "") if mapper is not None else ""
    table = table or str(getattr(getattr(state.statement, "table", None), "name", "?"))
    # Invoking here runs the handlers after this one (the project scope) too.
    result = state.invoke_statement()
    count = getattr(result, "rowcount", -1)
    count = count if isinstance(count, int) else -1
    if count != 0:
        _note(state.session, _project_for(state.session), table, op, count=count, key=None)
    return result


# First in line, so the statement it invokes has been scoped by the handlers after it.
event.listen(Session, "do_orm_execute", _record_statement, insert=True)


@event.listens_for(Session, "before_commit")
def _write_entries(session: Session) -> None:
    context = _current.get()
    if context is None:
        session.info.pop(CHANGES_KEY, None)
        return
    if session.new or session.dirty or session.deleted:
        session.flush()  # so the listeners see what the commit would flush
    by_project = session.info.pop(CHANGES_KEY, None)
    if not by_project:
        return
    actor = context.actor
    now = utcnow()
    for project, tables in sorted(by_project.items(), key=lambda kv: kv[0] or ""):
        session.add(
            AuditEntry(
                project_id=project,
                at=now,
                actor_kind=actor.kind,
                actor_id=actor.id,
                actor=actor.label[:254],
                key_id=actor.key_id,
                via=context.via,
                action=context.action[:128],
                request_id=context.request_id,
                changes=tables,
            )
        )


@event.listens_for(Session, "after_commit")
@event.listens_for(Session, "after_rollback")
def _forget(session: Session) -> None:
    session.info.pop(CHANGES_KEY, None)


__all__ = [
    "MAX_KEYS",
    "OPERATOR",
    "Actor",
    "Context",
    "EntryInfo",
    "acting",
    "current",
    "enter",
    "entries",
    "local_operator",
    "note",
    "suspended",
]
