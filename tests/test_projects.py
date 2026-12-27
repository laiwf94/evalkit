"""Projects: the scoped session (``evalkit.db.scoped``) and the expand and
contract migrations (0026, 0027) on SQLite."""

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from sqlalchemy import Engine, delete, func, insert, inspect, select, text, update
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import IntegrityError, StatementError
from sqlalchemy.orm import Session, aliased, make_transient_to_detached, sessionmaker

from evalkit.db import make_engine, make_session_factory, upgrade
from evalkit.db.models import (
    DEFAULT_PROJECT,
    AnnotationQueue,
    Base,
    Dataset,
    DatasetCase,
    DriftMonitor,
    Project,
    ProjectOwned,
    Prompt,
    RateLimitState,
    Result,
    Run,
    RunAggregate,
    RunWorker,
    Trace,
)
from evalkit.db.scoped import (
    ALL_PROJECTS,
    OWNED_TABLES,
    ProjectScopeError,
    ensure_project,
    project_of,
    scope_of,
    scoped,
    scoped_sessions,
)
from evalkit.db.session import alembic_config

NOW = datetime(2026, 12, 1, tzinfo=UTC)
# How SQLAlchemy stores a datetime on SQLite, for the raw inserts below.
STORED_NOW = "2026-12-01 00:00:00.000000"


@pytest.fixture
def two(engine: Engine) -> tuple[sessionmaker[Session], sessionmaker[Session]]:
    with Session(engine) as s:
        ensure_project(s, "pa", "alpha", "Alpha")
        ensure_project(s, "pb", "beta", "Beta")
        s.commit()
    return scoped_sessions(engine, "pa"), scoped_sessions(engine, "pb")


def seed(s: Session, name: str = "d", run_id: str = "r1") -> tuple[Dataset, Run]:
    ds = Dataset(name=name, version=1, content_hash="h" * 64, case_count=1)
    ds.cases.append(DatasetCase(position=0, case_id="c1", input={"q": 1}, case_hash="c" * 64))
    s.add(ds)
    s.flush()
    run = Run(
        id=run_id,
        dataset_id=ds.id,
        target_spec={},
        target_hash="t" * 64,
        scorers=[],
        options={},
        seed=1,
    )
    s.add(run)
    s.flush()
    s.add(Result(run_id=run.id, case_id="c1", status="ok"))
    s.flush()
    return ds, run


# Every project-owned table ---------------------------------------------------


def test_every_table_but_the_shared_ones_belongs_to_a_project() -> None:
    tables = set(Base.metadata.tables)
    # A person belongs to several projects, through a membership in each, and
    # so do their sign-in identities and browser sessions; a login in progress
    # belongs to nobody yet (evalkit.oidc). The audit log names its project, or
    # none for changes such as creating a project (evalkit.audit).
    assert tables - OWNED_TABLES == {
        "audit_log",
        "projects",
        "rate_limits",
        "users",
        "oidc_identities",
        "oidc_logins",
        "web_sessions",
    }
    for name in OWNED_TABLES:
        column = Base.metadata.tables[name].c.project_id
        assert not column.nullable
        assert [fk.target_fullname for fk in column.foreign_keys] == ["projects.id"]
        # First in the table, so it leads every key it joins.
        assert next(iter(Base.metadata.tables[name].columns)).name == "project_id"


def test_keys_people_and_clients_choose_include_the_project() -> None:
    keyed = {
        t.name: [c.name for c in t.primary_key.columns]
        for t in Base.metadata.sorted_tables
        if t.name in OWNED_TABLES and "project_id" in t.primary_key.columns
    }
    assert keyed == {
        "traces": ["project_id", "day", "trace_id"],
        "spans": ["project_id", "day", "trace_id", "span_id"],
        "online_scores": ["project_id", "evaluator", "day", "trace_id", "span_id"],
        "online_budgets": ["project_id", "evaluator", "day"],
        "drift_monitors": ["project_id", "name"],
        "drift_windows": ["project_id", "monitor", "start"],
        "memberships": ["project_id", "user_id"],
        "project_budgets": ["project_id"],
        "cost_ledger": ["project_id", "scope", "key"],
        "response_cache": ["project_id", "key"],
        "embedding_cache": ["project_id", "key"],
    }


# Reads -------------------------------------------------------------------------


def test_another_projects_rows_are_never_read(two: Any) -> None:
    a, b = two
    with a() as s:
        ds, _run = seed(s)
        s.commit()
        ds_id = ds.id
    with b() as s:
        assert s.get(Run, "r1") is None
        assert s.get(Dataset, ds_id) is None
        assert s.scalars(select(Run)).all() == []
        assert s.scalar(select(func.count()).select_from(Result)) == 0
        assert s.scalar(select(func.count(Result.id))) == 0
        # A join, a subquery and an alias are filtered on every entity.
        assert s.execute(select(Result.case_id).join(Run, Run.id == Result.run_id)).all() == []
        assert s.scalars(select(Run).where(Run.id.in_(select(Result.run_id)))).all() == []
        other = aliased(Run)
        assert s.scalars(select(other).where(other.id == "r1")).all() == []
    with a() as s:
        loaded = s.get(Run, "r1")
        assert loaded is not None
        assert loaded.project_id == "pa"
        assert loaded.dataset.name == "d"
        assert [c.case_id for c in loaded.dataset.cases] == ["c1"]
        assert s.scalar(select(func.count()).select_from(Result)) == 1


def test_a_join_to_another_projects_row_finds_nothing(two: Any) -> None:
    a, b = two
    with a() as s:
        seed(s)
        s.commit()
    with b() as s:
        # A row of b that points at a's run (only possible by writing the id
        # directly): b sees its own result, never a's run.
        s.add(Result(run_id="r1", case_id="c9", status="ok"))
        s.commit()
        rows = s.execute(select(Result.case_id, Run.id).join(Run, Run.id == Result.run_id)).all()
        assert rows == []
        assert s.scalars(select(Result.case_id)).all() == ["c9"]


# Writes ------------------------------------------------------------------------


def test_writes_are_stamped_with_the_sessions_project(two: Any, engine: Engine) -> None:
    a, b = two
    with a() as s:
        seed(s)
        # ORM bulk insert, a multi-row VALUES insert and an upsert.
        s.execute(insert(RunWorker), [{"run_id": "r1", "worker_id": "x", "expires_at": NOW}])
        s.execute(insert(RunWorker).values([{"run_id": "r1", "worker_id": "y", "expires_at": NOW}]))
        upsert = sqlite_insert(RunWorker).values(
            [{"run_id": "r1", "worker_id": "z", "expires_at": NOW}]
        )
        s.execute(
            upsert.on_conflict_do_update(
                index_elements=["run_id", "worker_id"],
                set_={"expires_at": upsert.excluded.expires_at},
            )
        )
        s.commit()
    with b() as s:
        seed(s, run_id="r2")
        s.commit()
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT 'runs', id, project_id FROM runs UNION ALL "
                "SELECT 'agg', worker_id, project_id FROM run_workers UNION ALL "
                "SELECT 'case', case_id, project_id FROM dataset_cases ORDER BY 1, 2, 3"
            )
        ).all()
    assert rows == [
        ("agg", "x", "pa"),
        ("agg", "y", "pa"),
        ("agg", "z", "pa"),
        ("case", "c1", "pa"),
        ("case", "c1", "pb"),
        ("runs", "r1", "pa"),
        ("runs", "r2", "pb"),
    ]


def test_updates_and_deletes_reach_only_the_sessions_project(two: Any) -> None:
    a, b = two
    with a() as s:
        seed(s)
        s.commit()
    with b() as s:
        seed(s, run_id="r2")
        s.commit()
        assert s.execute(update(Run).values(label="b")).rowcount == 1
        assert s.execute(delete(Result)).rowcount == 1
        s.commit()
    with a() as s:
        run = s.get(Run, "r1")
        assert run is not None
        assert run.label == ""
        assert s.scalar(select(func.count(Result.id))) == 1


def test_a_row_cannot_be_written_into_or_moved_to_another_project(two: Any) -> None:
    a, _b = two
    with a() as s:
        s.add(Prompt(name="p", project_id="pb"))
        with pytest.raises(ProjectScopeError, match="of project 'pb' written in project 'pa'"):
            s.flush()
    with a() as s:
        s.add(Prompt(name="p"))
        s.commit()
        prompt = s.scalars(select(Prompt)).one()
        prompt.project_id = "pb"
        with pytest.raises(ProjectScopeError, match="cannot move"):
            s.flush()


def test_a_row_of_another_project_cannot_be_deleted(two: Any, engine: Engine) -> None:
    _a, b = two
    with b() as s:
        s.add(Prompt(name="p"))
        s.commit()
        prompt_id = s.scalars(select(Prompt.id)).one()
    with scoped_sessions(engine, "pa")() as s:
        foreign = Prompt(id=prompt_id, name="p", project_id="pb")
        make_transient_to_detached(foreign)
        s.add(foreign)
        s.delete(foreign)
        with pytest.raises(ProjectScopeError, match="deleted in project 'pa'"):
            s.flush()


def test_the_same_names_and_ids_in_two_projects(two: Any) -> None:
    a, b = two
    for sessions in (a, b):
        with sessions() as s:
            s.add(Dataset(name="d", version=1, content_hash="h" * 64, case_count=0))
            s.add(Prompt(name="support"))
            s.add(
                AnnotationQueue(
                    id=f"q{s.info['evalkit_project']}",
                    name="review",
                    spec_hash="s" * 64,
                    spec={},
                    dataset="d",
                    dataset_version=1,
                    labels=[],
                    level="nominal",
                    overlap=1,
                    claim_seconds=60,
                    task_count=0,
                )
            )
            s.add(
                Trace(
                    day=date(2026, 12, 1),
                    trace_id="f" * 32,
                    service="s",
                    start_ns=1,
                    end_ns=2,
                    span_count=1,
                    error_count=0,
                    input_tokens=0,
                    output_tokens=0,
                    created_at=NOW,
                    updated_at=NOW,
                )
            )
            s.add(
                DriftMonitor(
                    name="latency",
                    kind="score",
                    fingerprint="f" * 64,
                    status="learning",
                    next_start=NOW,
                )
            )
            s.commit()
    # Still unique within one project.
    with a() as s:
        s.add(Dataset(name="d", version=1, content_hash="g" * 64, case_count=0))
        with pytest.raises(IntegrityError):
            s.commit()


# No project ----------------------------------------------------------------------


def test_a_session_without_a_project_cannot_touch_project_tables(engine: Engine) -> None:
    with Session(engine) as s:
        with pytest.raises(ProjectScopeError, match="without a project"):
            s.scalars(select(Run)).all()
        with pytest.raises(ProjectScopeError, match="without a project"):
            s.execute(insert(RunAggregate).values(run_id="r", shard="s"))
        s.add(Prompt(name="p"))
        with pytest.raises(ProjectScopeError, match="written by a session without a project"):
            s.flush()
    with Session(engine) as s:
        # Shared tables need no project.
        assert [p.slug for p in s.scalars(select(Project))] == [DEFAULT_PROJECT]
        s.add(RateLimitState(key="k", tat=0.0, cooldown_until=0.0))
        s.commit()


def test_core_statements_on_project_tables_are_refused(sessions: sessionmaker[Session]) -> None:
    with sessions() as s:
        with pytest.raises(ProjectScopeError, match="Core statement"):
            s.execute(select(Run.__table__.c.id))
        with pytest.raises(ProjectScopeError, match="Core statement"):
            s.execute(insert(RunAggregate.__table__).values(run_id="r", shard="s"))  # type: ignore[arg-type]
        # Raw SQL and shared tables pass.
        assert s.execute(text("SELECT 1")).scalar() == 1
        assert s.execute(select(RateLimitState.__table__.c.key)).all() == []


def test_the_default_project_is_what_evalkit_sessions_use(
    sessions: sessionmaker[Session],
) -> None:
    with sessions() as s:
        assert project_of(s) == DEFAULT_PROJECT
        _, run = seed(s)
        s.commit()
        assert run.project_id == DEFAULT_PROJECT


def test_a_row_for_a_project_that_does_not_exist_is_refused(engine: Engine) -> None:
    with scoped_sessions(engine, "ghost")() as s:
        s.add(Prompt(name="p"))
        with pytest.raises(IntegrityError):
            s.commit()


# Every project -------------------------------------------------------------------


def test_the_all_projects_scope_reads_everything_and_writes_only_named_rows(
    two: Any, engine: Engine
) -> None:
    a, b = two
    with a() as s:
        seed(s)
        s.commit()
    with b() as s:
        seed(s, run_id="r2")
        s.commit()
    every = scoped_sessions(engine, ALL_PROJECTS)
    with every() as s:
        assert sorted(s.scalars(select(Run.id))) == ["r1", "r2"]
        assert scope_of(s) is ALL_PROJECTS
        with pytest.raises(ProjectScopeError, match="not one"):
            project_of(s)
        s.add(Prompt(name="p"))
        with pytest.raises(ProjectScopeError, match="must set project_id"):
            s.flush()
        s.rollback()
        # Raised by the column default, so SQLAlchemy wraps it.
        with pytest.raises(StatementError, match="outside a project scope") as raised:
            s.execute(insert(RunWorker).values(run_id="r1", worker_id="s", expires_at=NOW))
        assert isinstance(raised.value.orig, ProjectScopeError)
        s.rollback()
        s.add(Prompt(name="p", project_id="pb"))
        s.execute(
            insert(RunWorker).values(run_id="r1", worker_id="s", expires_at=NOW, project_id="pa")
        )
        s.commit()
    with b() as s:
        assert s.scalars(select(Prompt.name)).all() == ["p"]
    with a() as s:
        assert s.scalars(select(RunWorker.worker_id)).all() == ["s"]


# Helpers ---------------------------------------------------------------------------


def test_scope_helpers(engine: Engine) -> None:
    with Session(engine) as s:
        assert scope_of(s) is None
        with pytest.raises(ProjectScopeError, match="no project"):
            project_of(s)
        scoped(s, "default")
        scoped(s, "default")
        assert project_of(s) == "default"
        with pytest.raises(ProjectScopeError, match="cannot be changed"):
            scoped(s, "other")
    for bad in ("", "x" * 33, 5):
        with pytest.raises(ProjectScopeError, match="1 to 32"):
            scoped_sessions(engine, bad)  # type: ignore[arg-type]
    assert repr(ALL_PROJECTS) == "ALL_PROJECTS"
    assert type(ALL_PROJECTS)() is ALL_PROJECTS
    with Session(engine) as s:
        first = ensure_project(s, "p1", "one", "One")
        assert ensure_project(s, "p1", "other", "Other") is first
        s.commit()
    assert issubclass(Prompt, ProjectOwned)
    assert not issubclass(Project, ProjectOwned)
    assert issubclass(RateLimitState, Base)
    assert not issubclass(RateLimitState, ProjectOwned)


# Migrations ------------------------------------------------------------------------


def _old_rows(engine: Engine) -> None:
    """Rows as revision 0025 stores them, with no project."""
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO datasets (id, name, version, content_hash, case_count, description,"
                " created_at, origin, note) VALUES (1, 'd', 1, :h, 1, '', :t, 'import', '')"
            ),
            {"h": "h" * 64, "t": STORED_NOW},
        )
        conn.execute(
            text(
                "INSERT INTO dataset_cases (id, dataset_id, position, case_id, input, tags,"
                " metadata, case_hash) VALUES (1, 1, 0, 'c1', '{}', '[]', '{}', :h)"
            ),
            {"h": "c" * 64},
        )
        conn.execute(
            text(
                "INSERT INTO runs (id, label, dataset_id, target_spec, target_hash, scorers,"
                " options, case_filter, seed, status, error, leases_seeded, priority,"
                " created_at) VALUES ('r1', '', 1, '{}', :h, '[]', '{}', '{}', 1, 'completed',"
                " '', false, 0, :t)"
            ),
            {"h": "t" * 64, "t": STORED_NOW},
        )
        conn.execute(
            text(
                "INSERT INTO results (run_id, case_id, sample, status, cached, latency_ms,"
                " attempts, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens,"
                " cost_usd, judge_input_tokens, judge_output_tokens, judge_cost_usd, scores,"
                " error, created_at) VALUES ('r1', 'c1', 0, 'ok', false, 0, 1, 0, 0, 0, 0, 0, 0, 0,"
                " 0, '{}', '', :t)"
            ),
            {"t": STORED_NOW},
        )
        conn.execute(
            text(
                "INSERT INTO prompts (id, name, description, created_at)"
                " VALUES (1, 'support', '', :t)"
            ),
            {"t": STORED_NOW},
        )
        conn.execute(
            text(
                "INSERT INTO drift_monitors (name, kind, fingerprint, status, next_start,"
                " cusum_hi, cusum_lo, clear_windows, fence, last_error, updated_at)"
                " VALUES ('latency', 'score', :f, 'ok', :t, 0, 0, 0, 0, '', :t)"
            ),
            {"f": "f" * 64, "t": STORED_NOW},
        )


def test_expand_backfills_and_contract_makes_the_project_required(tmp_path: Path) -> None:
    engine = make_engine(f"sqlite:///{tmp_path / 'm.db'}")
    try:
        cfg = alembic_config(engine)
        command.upgrade(cfg, "0025")
        _old_rows(engine)

        command.upgrade(cfg, "0026")
        columns = {c["name"]: c for c in inspect(engine).get_columns("runs")}
        assert columns["project_id"]["nullable"]
        with engine.begin() as conn:
            assert conn.execute(text("SELECT DISTINCT project_id FROM runs")).all() == [
                ("default",)
            ]
            # Old code writing between the two steps: the database default, or an
            # explicit NULL that the contract step backfills.
            conn.execute(
                text(
                    "INSERT INTO prompts (id, name, description, created_at)"
                    " VALUES (2, 'old', '', :t)"
                ),
                {"t": STORED_NOW},
            )
            conn.execute(
                text(
                    "INSERT INTO prompts (id, name, description, created_at, project_id)"
                    " VALUES (3, 'null', '', :t, NULL)"
                ),
                {"t": STORED_NOW},
            )

        command.upgrade(cfg, "head")
        inspector = inspect(engine)
        for table in OWNED_TABLES:
            column = next(c for c in inspector.get_columns(table) if c["name"] == "project_id")
            assert not column["nullable"], table
            assert column["default"] is None, table
        assert inspector.get_pk_constraint("drift_monitors")["constrained_columns"] == [
            "project_id",
            "name",
        ]
        # Nothing was lost in the rebuilds, and the old rows are the default project's.
        with make_session_factory(engine)() as s:
            run = s.get(Run, "r1")
            assert run is not None
            assert run.dataset.cases[0].case_id == "c1"
            assert s.scalar(select(func.count(Result.id))) == 1
            assert sorted(s.scalars(select(Prompt.name))) == ["null", "old", "support"]
            assert s.scalars(select(DriftMonitor.name)).all() == ["latency"]
        with engine.connect() as conn:
            assert conn.execute(text("PRAGMA foreign_key_check")).all() == []
            assert conn.execute(text("PRAGMA foreign_keys")).scalar() == 1

        # Down again while only the default project exists: the rows survive.
        command.downgrade(cfg, "0025")
        assert "project_id" not in {c["name"] for c in inspect(engine).get_columns("runs")}
        assert "projects" not in inspect(engine).get_table_names()
        with engine.connect() as conn:
            assert conn.execute(text("SELECT count(*) FROM results")).scalar() == 1
            assert conn.execute(text("SELECT count(*) FROM dataset_cases")).scalar() == 1
        upgrade(engine)
    finally:
        engine.dispose()


def test_downgrade_is_refused_while_other_projects_exist(engine: Engine) -> None:
    with Session(engine) as s:
        ensure_project(s, "pz", "zeta", "Zeta")
        s.commit()
    with pytest.raises(RuntimeError, match=r"other than the default exist \(zeta\)"):
        command.downgrade(alembic_config(engine), "0026")
    with engine.connect() as conn:
        assert conn.execute(text("PRAGMA foreign_keys")).scalar() == 1


def test_a_migration_that_breaks_a_reference_is_refused(tmp_path: Path) -> None:
    engine = make_engine(f"sqlite:///{tmp_path / 'r.db'}")
    try:
        cfg = alembic_config(engine)
        command.upgrade(cfg, "0026")
        with engine.connect() as conn:
            conn.exec_driver_sql("PRAGMA foreign_keys=OFF")
            conn.execute(
                text(
                    "INSERT INTO dataset_cases (id, dataset_id, position, case_id, input, tags,"
                    " metadata, case_hash) VALUES (1, 99, 0, 'c1', '{}', '[]', '{}', :h)"
                ),
                {"h": "c" * 64},
            )
            conn.commit()
            conn.exec_driver_sql("PRAGMA foreign_keys=ON")
        with pytest.raises(RuntimeError, match="references are broken"):
            command.upgrade(cfg, "head")
    finally:
        engine.dispose()
