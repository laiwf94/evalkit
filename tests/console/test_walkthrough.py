"""examples/console/walkthrough.py's journeys against a server seeded the way
examples/console/demo.sh seeds one, in a real Chromium: the support prompt in
the registry, the cheaper model's run and the production run on the fake
models of examples/console/server.py, and the review queue. The server runs
its own worker here, so the playground's trial executes as it does under
``evalkit serve``. The drift journey needs the 10,000 replayed conversations
of examples/traces/replay.py and is left to the demo, which CI runs."""

from __future__ import annotations

import importlib.util
import io
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest
from sqlalchemy import Engine

from evalkit import cli
from evalkit.db import make_session_factory
from evalkit.prompts import resolve
from tests.console.browser import Visit
from tests.test_console_demo import fake

ROOT = Path(__file__).parent.parent.parent
CONSOLE = ROOT / "examples" / "console"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("walkthrough", CONSOLE / "walkthrough.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


walkthrough = _load()


def evalkit(*args: str) -> str:
    out = io.StringIO()
    code = cli.main(list(args), out=out)
    assert code == 0, f"exit {code}\n{out.getvalue()}"
    return out.getvalue()


@pytest.fixture
def seeded(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[dict[str, str]]:
    """The demo's project, and the settings its server reads."""
    for key in list(os.environ):
        if key.upper().endswith("_PROXY") or key.startswith(("EVALKIT_", "ANTHROPIC_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.chdir(ROOT)
    server = fake.make_server("127.0.0.1", 0, fake.Service())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    providers = tmp_path / "providers.toml"
    providers.write_text((CONSOLE / "providers.toml").read_text().replace(":8772", f":{port}"))
    env = {
        "EVALKIT_DATABASE_URL": engine.url.render_as_string(hide_password=False),
        "EVALKIT_PROVIDERS_FILE": str(providers),
        "EVALKIT_PRICES_FILE": str(CONSOLE / "prices.toml"),
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    evalkit("prompt", "push", "support", str(CONSOLE / "prompt-v1.toml"))
    evalkit("prompt", "label", "support@1", "production")
    evalkit("run", str(CONSOLE / "helper-2.toml"))
    evalkit("run", str(CONSOLE / "support.toml"))
    run_id = evalkit("show", "label:production").split()[1]
    queue = tmp_path / "queue.toml"
    queue.write_text((CONSOLE / "queue.toml").read_text().replace("RUN_ID", run_id))
    evalkit("annotate", "create", str(queue))
    try:
        yield env
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def server_env(seeded: dict[str, str]) -> dict[str, str]:
    return {**seeded, "EVALKIT_MAX_ACTIVE_RUNS": "2"}


def test_browse_label_and_promote(visit: Visit, engine: Engine) -> None:
    walk = walkthrough.Walkthrough(visit.browser, visit.origin)
    walk.browse_a_run()
    walk.label_ten()
    walk.promote_a_prompt()
    browse = walk.summary["browse"]
    assert browse["exact"][:4] == ["worse", "66.7%", "60.0%", "-6.7%"]
    assert browse["slices"]["workspace"][:3] == ["40", "worse", "-20.0%"]
    assert browse["worse"] == 8
    # faq-001 to faq-008 are password questions, answered; faq-009 and faq-010
    # ask about the billing email, which the production prompt does not cover.
    labels = walk.summary["labels"]
    assert labels == {f"faq-{i:03d}": "right" if i <= 8 else "wrong" for i in range(1, 11)}
    # The browser's thread keeps an event loop running, so the CLI runs in another.
    shown: list[str] = []
    reader = threading.Thread(target=lambda: shown.append(evalkit("annotate", "show", "answers")))
    reader.start()
    reader.join(30)
    assert shown[0].count("[agreed]") == 10
    assert "110 open, 10 agreed" in shown[0]
    assert walk.summary["playground"]["exact"] == ["0", "1", "+100.0 points", "10"]
    with make_session_factory(engine)() as s:
        version = resolve(s, "support@production").version
        assert (version.version, version.note) == (2, "add the billing section")
        assert "- payment card: Open Billing" in (version.system or "")
