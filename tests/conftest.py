import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from evalkit.db import make_engine, make_session_factory, upgrade


@pytest.fixture(scope="session")
def migrated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A SQLite database migrated to the head revision once per session. Each
    test gets a copy, which is the same file the migrations would produce,
    without rebuilding every table again (revision 0027 rebuilds 35 tables on
    SQLite). The migrations themselves are tested from an empty database in
    tests/test_db.py and tests/test_projects.py."""
    path = tmp_path_factory.mktemp("migrated") / "head.db"
    eng = make_engine(f"sqlite:///{path}")
    upgrade(eng)
    with eng.connect() as conn:
        conn.exec_driver_sql("PRAGMA wal_checkpoint(TRUNCATE)")
    eng.dispose()
    return path


@pytest.fixture
def engine(tmp_path: Path, migrated: Path) -> Iterator[Engine]:
    db = tmp_path / "test.db"
    shutil.copyfile(migrated, db)
    eng = make_engine(f"sqlite:///{db}")
    yield eng
    eng.dispose()


@pytest.fixture
def sessions(engine: Engine) -> sessionmaker[Session]:
    return make_session_factory(engine)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"
