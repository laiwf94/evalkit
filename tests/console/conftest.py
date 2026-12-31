from collections.abc import Iterator
from contextlib import ExitStack

import pytest
from sqlalchemy.orm import Session, sessionmaker

from evalkit.api import create_app
from evalkit.config import Settings
from tests.console.browser import Visit, axe_source, live
from tests.fake_anthropic import FakeAnthropic


@pytest.fixture(scope="session")
def axe() -> str:
    return axe_source()


@pytest.fixture
def server_env() -> dict[str, str]:
    """Extra settings for the server; a test overrides this to add some."""
    return {}


@pytest.fixture
def fake() -> FakeAnthropic:
    """The server's Claude; a module overrides this for one that answers."""
    return FakeAnthropic()


@pytest.fixture
def visit(
    sessions: sessionmaker[Session], axe: str, server_env: dict[str, str], fake: FakeAnthropic
) -> Iterator[Visit]:
    """A loopback server without a worker of its own (a test runs queued runs
    itself) and a browser that starts at the first page."""
    settings = Settings.from_env({"EVALKIT_MAX_ACTIVE_RUNS": "0", **server_env})
    app = create_app(settings, sessions=sessions, claude=fake.client())
    with live(app) as origin, ExitStack() as stack:
        yield Visit(origin, axe, stack, app)
