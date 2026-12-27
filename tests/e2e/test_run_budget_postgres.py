"""Run budgets on PostgreSQL: 16 workers racing on one project's month row,
where the conditional UPDATE re-checks the limit under the row lock, and 16
runs executing at once under the monthly limit. The races themselves are in
``tests/test_run_budget_races.py``; each test here works in a project of its
own on the shared test database."""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from evalkit.db import make_engine, make_session_factory
from evalkit.db.scoped import using
from evalkit.projects import create_project
from tests.test_run_budget_races import ledger_race, runs_race

pytestmark = pytest.mark.e2e


@pytest.fixture(scope="module")
def pg(postgres_url: str) -> Iterator[Engine]:
    engine = make_engine(postgres_url)
    yield engine
    engine.dispose()


@pytest.fixture
def project_sessions(pg: Engine) -> sessionmaker[Session]:
    slug = f"budget-{uuid.uuid4().hex[:12]}"
    sessions = make_session_factory(pg, None)
    with using("default"), sessions() as s:
        create_project(s, slug)
        s.commit()
    return make_session_factory(pg, slug)


@pytest.mark.parametrize("seed", [1, 2])
def test_sixteen_workers_never_overdraw_the_month_or_a_run_on_postgres(
    project_sessions: sessionmaker[Session], seed: int
) -> None:
    ledger_race(project_sessions, seed)


def test_sixteen_runs_at_once_pause_at_the_monthly_budget_on_postgres(
    project_sessions: sessionmaker[Session],
) -> None:
    runs_race(project_sessions)
