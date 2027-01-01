"""The console demo's fake models (examples/console/server.py) and the files
demo.sh feeds them.

The production prompt's help centre has every topic of the 120 support
questions but billing, so helper-1 answers 80 of them word for word; helper-2
confuses removing a team member with adding one and answers 72; with the
billing section the playground adds, helper-1 answers all 120. The browser
half of the demo is tests/console/test_walkthrough.py.
"""

from __future__ import annotations

import http.client
import importlib.util
import json
import re
import threading
import tomllib
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).parent.parent
CONSOLE = ROOT / "examples" / "console"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("console_server", CONSOLE / "server.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fake = _load()
V1 = tomllib.loads((CONSOLE / "prompt-v1.toml").read_text())["system"]
BILLING = (CONSOLE / "billing.txt").read_text()
V2 = V1 + "\n" + BILLING
CASES = [
    json.loads(line) for line in (ROOT / "examples/data/support.jsonl").read_text().splitlines()
]


def right(model: str, system: str) -> set[str]:
    return {
        c["id"]
        for c in CASES
        if fake.answer(model, system, c["input"]["question"]) == c["expected"]
    }


def topic(case: dict[str, Any], system: str) -> str:
    (found,) = [t for t, _ in fake.help_centre(system) if t in case["input"]["question"].lower()]
    return str(found)


def test_the_help_centres() -> None:
    v1 = dict(fake.help_centre(V1))
    billing = dict(fake.help_centre(BILLING))
    assert len(v1) == 10
    assert len(billing) == 5
    assert all(answer.startswith(("Open Billing", "Go to Billing")) for answer in billing.values())
    assert not set(v1) & set(billing)
    # Every question names exactly one topic, and its reference is that entry.
    for case in CASES:
        assert dict(fake.help_centre(V2))[topic(case, V2)] == case["expected"]


def test_production_misses_billing_and_the_edit_answers_everything() -> None:
    v1 = right("helper-1", V1)
    assert len(v1) == 80
    missed = [c for c in CASES if c["id"] not in v1]
    assert {topic(c, V2) for c in missed} == set(dict(fake.help_centre(BILLING)))
    for case in missed:
        assert fake.answer("helper-1", V1, case["input"]["question"]) == fake.NOT_FOUND
    assert right("helper-1", V2) == {c["id"] for c in CASES}


def test_the_cheaper_model_mixes_up_adding_and_removing_members() -> None:
    v1 = right("helper-1", V1)
    cheap = right("helper-2", V1)
    assert cheap < v1
    lost = [c for c in CASES if c["id"] in v1 - cheap]
    assert len(lost) == 8
    assert {topic(c, V1) for c in lost} == {"remove a team member"}
    assert {t for c in lost for t in c["tags"]} == {"workspace"}
    question = "I need to remove a team member. What are the steps?"
    assert fake.answer("helper-2", V1, question).startswith("Open Team, select Invite")


def test_chat_replies_and_refusals() -> None:
    body = {
        "model": "helper-1",
        "messages": [
            {"role": "system", "content": V1},
            {"role": "user", "content": "How do I reset my password?"},
        ],
    }
    reply = fake.chat(body)
    assert reply["choices"][0]["message"]["content"] == (
        "Open Settings, choose Security, then Reset password."
    )
    assert reply["usage"]["prompt_tokens"] == (len(V1) + 27) // 4
    assert fake.chat(body) == reply  # A pure function of the request.
    for bad, message in (
        ([], "an object with a model"),
        ({"model": "helper-1", "messages": []}, "non-empty"),
        ({"model": "helper-1", "messages": [{"role": "system", "content": "x"}]}, "user"),
        ({**body, "model": "helper-9"}, "unknown model"),
        ({**body, "response_format": {"type": "json_object"}}, "only answers"),
    ):
        with pytest.raises(fake.BadRequestError, match=message):
            fake.chat(bad)


@pytest.fixture
def served() -> Iterator[tuple[int, Any]]:
    service = fake.Service()
    server = fake.make_server("127.0.0.1", 0, service)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server.server_address[1], service
    finally:
        server.shutdown()
        server.server_close()


def request(port: int, method: str, path: str, body: bytes | None = None) -> tuple[int, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path, body=body, headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read()
    finally:
        conn.close()
    try:
        return response.status, json.loads(data)
    except ValueError:
        return response.status, data.decode()


def test_the_server(served: tuple[int, Any]) -> None:
    port, _ = served
    body = {
        "model": "helper-2",
        "messages": [
            {"role": "system", "content": V1},
            {"role": "user", "content": "Can you tell me how to pay my bill?"},
        ],
    }
    status, reply = request(port, "POST", "/v1/chat/completions", json.dumps(body).encode())
    assert status == 200
    assert reply["choices"][0]["message"]["content"] == fake.NOT_FOUND
    assert request(port, "GET", "/healthz") == (200, "ok")
    assert request(port, "GET", "/stats") == (200, {"helper-2": 1})
    status, error = request(port, "POST", "/v1/chat/completions", b"not json")
    assert (status, error["error"]["message"]) == (400, "the body is not JSON")
    status, error = request(port, "POST", "/v1/chat/completions", b'{"model": "x"}')
    assert status == 400
    assert request(port, "POST", "/v1/embeddings", b"{}")[0] == 404
    assert request(port, "GET", "/nowhere")[0] == 404


def test_main_writes_its_port(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    started = threading.Event()

    def serve_forever(self: Any) -> None:
        started.set()
        raise KeyboardInterrupt

    monkeypatch.setattr(fake.ThreadingHTTPServer, "serve_forever", serve_forever)
    port_file = tmp_path / "port"
    assert fake.main(["--port", "0", "--port-file", str(port_file)]) == 0
    assert started.is_set()
    assert int(port_file.read_text()) > 0


def test_the_demo_files_agree() -> None:
    providers = (CONSOLE / "providers.toml").read_text()
    assert re.search(r'base_url = "http://127\.0\.0\.1:8772/v1"', providers)
    assert "8772" in (CONSOLE / "demo.sh").read_text()
    for name in ("support.toml", "helper-2.toml"):
        config = tomllib.loads((CONSOLE / name).read_text())
        assert config["target"]["prompt"] == "support@production"
        assert config["target"]["provider"] == "console-fake"
    prices = tomllib.loads((CONSOLE / "prices.toml").read_text())["prices"]["console-fake"]
    assert set(prices) == set(fake.MODELS)
    queue = tomllib.loads((CONSOLE / "queue.toml").read_text())["annotate"]
    assert queue["run"] == "RUN_ID"  # demo.sh puts the production run's id here.
    assert "RUN_ID" in (CONSOLE / "demo.sh").read_text()
