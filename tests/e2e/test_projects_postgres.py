"""Projects on PostgreSQL: the expand and contract migrations on a database
holding rows from before projects, the keys of the partitioned trace tables,
and trace ingestion (raw SQL through COPY) writing each session's project."""

import json
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Engine, func, inspect, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from evalkit.db import make_engine, make_session_factory, upgrade
from evalkit.db.models import Base, DriftMonitor, Prompt, Result, Run, Trace, TraceSpan
from evalkit.db.scoped import OWNED_TABLES, ensure_project
from evalkit.db.session import alembic_config
from evalkit.otlp import parse_export
from evalkit.redaction import Redactor
from evalkit.traces import Ingestor, TraceConfig
from tests.otlp_payloads import NOW, export, span
from tests.test_projects import STORED_NOW, _old_rows

pytestmark = pytest.mark.e2e


@pytest.fixture
def fresh(postgres_url: str) -> Iterator[Engine]:
    """An empty database of its own on the test server, so the migrations can
    run from the start and back without disturbing the shared one."""
    name = f"evalkit_projects_{uuid.uuid4().hex[:12]}"
    admin = make_engine(postgres_url).execution_options(isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{name}"'))
    engine = make_engine(make_url(postgres_url).set(database=name).render_as_string(False))
    try:
        yield engine
    finally:
        engine.dispose()
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE "{name}" WITH (FORCE)'))
        admin.dispose()


def ingest(engine: Engine, project: str, *spans: dict[str, Any]) -> Any:
    sessions = make_session_factory(engine, project)
    ingestor = Ingestor(sessions, TraceConfig(), Redactor(), clock=lambda: NOW + 3600)
    return ingestor.ingest(parse_export(json.dumps(export(*spans, service="bot")).encode()))


def test_expand_then_contract_on_postgres(fresh: Engine) -> None:
    cfg = alembic_config(fresh)
    command.upgrade(cfg, "0025")
    _old_rows(fresh)

    command.upgrade(cfg, "0026")
    columns = {c["name"]: c for c in inspect(fresh).get_columns("spans")}
    assert columns["project_id"]["nullable"]
    with fresh.begin() as conn:
        assert conn.execute(text("SELECT DISTINCT project_id FROM runs")).all() == [("default",)]
        conn.execute(
            text(
                "INSERT INTO prompts (id, name, description, created_at, project_id)"
                " VALUES (3, 'null', '', :t, NULL)"
            ),
            {"t": STORED_NOW},
        )

    command.upgrade(cfg, "head")

    def ours(obj: Any, name: str | None, type_: str, reflected: bool, compare_to: Any) -> bool:
        return not (type_ == "table" and reflected and name and "_p20" in name)

    with fresh.connect() as conn:
        ctx = MigrationContext.configure(conn, opts={"compare_type": True, "include_object": ours})
        assert compare_metadata(ctx, Base.metadata) == []
        defaults = conn.execute(
            text(
                "SELECT count(*) FROM information_schema.columns"
                " WHERE column_name = 'project_id' AND column_default IS NOT NULL"
            )
        ).scalar()
        assert defaults == 0
    inspector = inspect(fresh)
    for table in OWNED_TABLES:
        fks = [fk["name"] for fk in inspector.get_foreign_keys(table)]
        assert f"fk_{table}_project" in fks, table
    assert inspector.get_pk_constraint("spans")["constrained_columns"] == [
        "project_id",
        "day",
        "trace_id",
        "span_id",
    ]

    with make_session_factory(fresh)() as s:
        run = s.get(Run, "r1")
        assert run is not None
        assert run.dataset.cases[0].case_id == "c1"
        assert s.scalar(select(func.count(Result.id))) == 1
        assert sorted(s.scalars(select(Prompt.name))) == ["null", "support"]
        assert s.scalars(select(DriftMonitor.name)).all() == ["latency"]

    # The same trace id in two projects: two traces, one per project.
    with Session(fresh) as s:
        ensure_project(s, "pa", "alpha", "Alpha")
        ensure_project(s, "pb", "beta", "Beta")
        s.commit()
    assert ingest(fresh, "pa", span(0xAB, 1), span(0xAB, 2, parent=1)).stored == 2
    assert ingest(fresh, "pb", span(0xAB, 1)).stored == 1
    # Sent again to its own project: a duplicate, not a third copy.
    assert ingest(fresh, "pa", span(0xAB, 1)).duplicates == 1
    for project, spans in (("pa", 2), ("pb", 1)):
        with make_session_factory(fresh, project)() as s:
            trace = s.scalars(select(Trace)).one()
            assert (trace.project_id, trace.span_count) == (project, spans)
            assert s.scalar(select(func.count()).select_from(TraceSpan)) == spans

    with pytest.raises(RuntimeError, match=r"other than the default exist \(alpha, beta\)"):
        command.downgrade(cfg, "0025")

    with fresh.begin() as conn:
        for table in ("online_scores", "spans", "traces"):
            conn.execute(text(f"DELETE FROM {table} WHERE project_id <> 'default'"))  # noqa: S608
        conn.execute(text("DELETE FROM projects WHERE id <> 'default'"))
    command.downgrade(cfg, "0025")
    assert "project_id" not in {c["name"] for c in inspect(fresh).get_columns("spans")}
    with fresh.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM results")).scalar() == 1
        assert conn.execute(text("SELECT count(*) FROM prompts")).scalar() == 2
    upgrade(fresh)
