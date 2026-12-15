"""The production-traces example: the reference agent traced with the SDK
(examples/agent_server.py) and the replay of a booking application's traffic
through the evalkit API (examples/traces/replay.py).

The agent's steps must reach the receiver as GenAI spans under the caller's
trace, with the transcript, reply, finish reason and tokens. The replay's parts
are checked one by one (traffic mix, schedule, simulated clock, fake judge,
the expectations it enforces), then a short replay runs against the API under
uvicorn: every conversation stored whole, 5% of them scored by each evaluator,
the judge kept inside its daily budget and the planted drop visible in the
booking rate. examples/traces/demo.sh runs the full 10,000 conversations in CI.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import threading
import time
import tomllib
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import uvicorn
from sqlalchemy import func, select

import evalkit_trace as et
from evalkit import cli
from evalkit.api import BodyLimit, create_app
from evalkit.config import Settings
from evalkit.db import make_engine, make_session_factory, upgrade
from evalkit.db.models import TraceSpan
from evalkit.online import sampled_for
from evalkit.otlp import Span as ParsedSpan
from evalkit.otlp import parse_export
from evalkit.runspec import RunConfig
from evalkit.tools.sandbox import load_sandbox
from tests.fake_anthropic import FakeAnthropic

ROOT = Path(__file__).parent.parent
TRACES = ROOT / "examples" / "traces"
TOKEN = "demo-token-0123456789abcdef"


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ref = _load("agent_server", ROOT / "examples" / "agent_server.py")
replay = _load("traces_replay", TRACES / "replay.py")

TOOLS = [
    {"name": "find_slots", "description": "", "input_schema": {"type": "object"}},
    {"name": "book", "description": "", "input_schema": {"type": "object"}},
]
PARENT_TRACE, PARENT_SPAN = "a" * 32, "b" * 16
TRACEPARENT = f"00-{PARENT_TRACE}-{PARENT_SPAN}-01"


def step(number: int, messages: list[dict[str, Any]], **extra: Any) -> bytes:
    return json.dumps(
        {
            "protocol": ref.PROTOCOL,
            "session_id": "s-1",
            "step": number,
            "request_id": f"r{number}",
            "messages": messages,
            "tools": TOOLS,
            "budget": {"steps_remaining": 10},
            **extra,
        }
    ).encode()


def parsed(exporter: et.InMemoryExporter) -> list[ParsedSpan]:
    spans: list[ParsedSpan] = []
    for request in exporter.requests:
        result = parse_export(json.dumps(request))
        assert result.rejected == []
        spans.extend(result.spans)
    return spans


# --- The traced agent -----------------------------------------------------------------


def test_every_step_is_a_genai_span_under_the_callers_trace() -> None:
    exporter = et.InMemoryExporter()
    tracer = et.Tracer(exporter=exporter, service_name="booker", ids=random.Random(3))
    agent = ref.Agent(tracer=tracer)
    headers = {"traceparent": TRACEPARENT}
    ask = {"role": "user", "content": "A table on 2027-01-08 at 20:30 please"}
    status, raw = agent.handle(step(0, [ask]), None, headers)
    assert status == 200
    lookup = json.loads(raw)["message"]
    assert lookup["tool_calls"][0]["name"] == "find_slots"
    slots = {"role": "tool", "results": [{"id": "c0", "name": "find_slots", "result": ["20:30"]}]}
    status, raw = agent.handle(
        step(1, [ask, {"role": "assistant", **lookup}, slots]), None, headers
    )
    booking = json.loads(raw)["message"]
    done = {"role": "tool", "results": [{"id": "c1", "name": "book", "error": "taken"}]}
    transcript = [ask, {"role": "assistant", **lookup}, slots, {"role": "assistant", **booking}]
    agent.handle(step(2, [*transcript, done]), None, headers)
    # A retry of step 0 is answered from memory, and says so on its span.
    assert (
        agent.handle(step(0, [ask]), None, headers)[1]
        == json.dumps(ref.respond(json.loads(step(0, [ask])))).encode()
    )
    status, raw = agent.handle(b"{", None, headers)
    assert status == 400
    assert tracer.flush()

    spans = parsed(exporter)
    assert len(spans) == 5
    assert {(s.trace_id, s.parent_span_id, s.name, s.kind) for s in spans} == {
        (PARENT_TRACE, PARENT_SPAN, "chat booker", "server")
    }
    first, second, third, replayed, bad = spans
    genai = first.genai
    assert genai is not None
    assert (genai.operation, genai.provider, genai.request_model) == (
        "chat",
        ref.PROVIDER,
        ref.MODEL,
    )
    assert genai.input_text == ask["content"]
    assert genai.finish_reasons == ["tool_call"]
    assert (
        genai.input_tokens
        == json.loads(raw if False else agent.stored["r0"])["usage"]["input_tokens"]
    )
    assert first.attributes["booker.step"] == 0
    assert first.attributes["gen_ai.agent.name"] == "booker"
    # The tool's answer and the agent's tool call are in the messages the receiver stores.
    assert second.genai is not None
    roles = [m["role"] for m in second.genai.input_messages]
    assert roles == ["user", "assistant", "tool"]
    assert "20:30" in second.genai.input_messages[2]["content"]
    assert "book" in (second.genai.output_text or "")
    assert third.genai is not None
    assert third.genai.finish_reasons == ["tool_failed"] or third.genai.output_text
    assert replayed.attributes["booker.replayed"] is True
    assert "booker.replayed" not in first.attributes
    assert (bad.status, bad.status_message) == ("error", "the body is not JSON")


def test_without_an_endpoint_the_agent_makes_no_spans(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "OTEL_EXPORTER_OTLP_ENDPOINT"):
        monkeypatch.delenv(var, raising=False)
    tracer = ref.load_tracer()
    assert isinstance(tracer, et.Tracer)
    assert not tracer.enabled
    agent = ref.Agent(tracer=tracer)
    assert agent.tracer is None
    ask = {"role": "user", "content": "A table on 2027-01-08"}
    assert agent.handle(step(0, [ask]), None, {"traceparent": TRACEPARENT})[0] == 200


def test_messages_in_the_genai_shape() -> None:
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c", "name": "t", "arguments": {}}],
        },
        {"role": "tool", "results": [{"id": "c", "name": "t", "error": "no"}, "junk"]},
    ]
    assert ref.genai_messages(messages) == [
        {"role": "user", "parts": [{"type": "text", "content": "hi"}]},
        {
            "role": "assistant",
            "parts": [{"type": "tool_call", "id": "c", "name": "t", "arguments": {}}],
        },
        {
            "role": "tool",
            "parts": [{"type": "tool_call_response", "id": "c", "response": {"error": "no"}}],
        },
    ]


def test_the_configs_load(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings.from_env(
        {
            "EVALKIT_TRACES_FILE": str(TRACES / "traces.toml"),
            "EVALKIT_ONLINE_FILE": str(TRACES / "online.toml"),
            "EVALKIT_PRICES_FILE": str(TRACES / "prices.toml"),
            "EVALKIT_DRIFT_FILE": str(TRACES / "drift.toml"),
            replay.SECRET_ENV: "w" * 32,
        }
    )
    assert [(e.name, e.sample_rate) for e in settings.online.evaluators] == [
        ("booked", 0.05),
        ("helpful", 0.05),
    ]
    (monitor,) = settings.drift.monitors
    assert (monitor.name, settings.drift.window_seconds) == (replay.MONITOR, replay.WINDOW_SECONDS)
    assert settings.drift.webhooks["oncall"].allow_private
    raw = tomllib.loads((TRACES / "regression.toml").read_text())
    cli.inline_sandbox(raw["target"], TRACES)
    config = RunConfig.model_validate(raw)
    assert config.dataset.name == "booking-regressions"


# --- The replay's parts ---------------------------------------------------------------


def test_the_traffic_mix() -> None:
    rng = random.Random(0)
    asks = [replay.request(rng) for _ in range(4000)]
    two_turns = [a for a in asks if len(a) == 2]
    no_date = [a for a in asks if not any("2027-" in t for t in a)]
    timed = [a for a in asks if " at " in a[0]]
    assert 0.12 < len(two_turns) / len(asks) < 0.18
    assert 0.06 < len(no_date) / len(asks) < 0.10
    assert 0.26 < len(timed) / len(asks) < 0.34
    days = {t.split(" on ")[1][:10] for a in asks for t in a if " on " in t}
    assert days == set(replay.FREE)
    # The free tables are the ones the sandbox answers, and only they can be booked.
    spec, _ = load_sandbox(TRACES / "sandbox.toml")
    find, book = spec.tools
    free = {r.when["date"]: r.result for r in find.responses if r.when is not None}
    assert free == replay.FREE
    bookable = {(r.when["date"], r.when["slot"]) for r in book.responses if r.when is not None}
    assert bookable == {(d, slot) for d, slots in replay.FREE.items() for slot in slots}
    assert book.responses[-1].error == "that table is not free"


def test_the_schedule_sums_to_the_traffic_with_a_daily_cycle() -> None:
    counts = replay.schedule(10_000, 60, random.Random(1))
    assert sum(counts) == 10_000
    assert len(counts) == 60
    assert max(counts) > 1.5 * min(counts)


def test_the_simulated_clock_jumps_then_runs_fast() -> None:
    clock = replay.SimClock(100.0)
    clock.jump(1_000.0)
    first = clock.now()
    time.sleep(0.01)
    later = clock.now_ns()
    assert 1_000 <= first < 1_000.5
    assert 1_000.9e9 < later < 1_010e9


@pytest.mark.parametrize(
    ("response", "score"),
    [
        ("Booked a table on 2027-01-08 at 19:00, confirmation BK-081900.", 5),
        ("There are no free tables on 2027-01-11.", 4),
        ("Which date would you like a table on?", 3),
        ("Sorry, the booking did not go through.", 2),
    ],
)
def test_the_fake_judge(response: str, score: int) -> None:
    prompt = f"<task>\nBook\n</task>\n\n<response>\n{response}\n</response>"
    body = {"model": "judge-1", "messages": [{"role": "user", "content": prompt}]}
    reply = replay.judge_reply(body)
    verdict = json.loads(reply["choices"][0]["message"]["content"])
    assert verdict["score"] == score
    assert reply["usage"]["prompt_tokens"] == len(prompt) // 4


def good_summary() -> dict[str, Any]:
    return {
        "conversations": 10,
        "hours": 4,
        "degrade_at": "2026-12-14T10:00:00+00:00",
        "start": "2026-12-14T08:00:00+00:00",
        "end": "2026-12-14T12:00:00+00:00",
        "seconds": 1.0,
        "spans": {
            "booking-app": {"spans": 30, "traces": 10},
            "booker": {"spans": 25, "traces": 10},
        },
        "sdk": {"booking-app": {"exported": 30, "dropped": 0, "failed": 0}},
        "booked_before": 0.8,
        "booked_after": 0.3,
        "online": [{"evaluator": "helpful", "state": "over_budget", "spans": 2}],
        "judge_calls": 3,
        "budget": [
            {
                "day": "2026-12-14",
                "spent_usd": 0.1,
                "reserved_usd": 0.0,
                "limit_usd": 0.15,
                "calls": 3,
                "refused": 2,
            }
        ],
        "alerts": [
            {
                "monitor": "booking_drop",
                "state": "firing",
                "summary": "booked scores fell",
                "details": {"window_start": "2026-12-14T10:00:00Z"},
            }
        ],
        "deliveries": [{"event": "alert.firing", "delivery": "d1", "valid": True}],
    }


def test_the_expectations_the_replay_enforces() -> None:
    assert replay.check(good_summary()) == []
    text = replay.report(good_summary())
    assert "alert booking_drop firing: booked scores fell" in text
    assert "webhook alert.firing delivery d1: signature valid" in text

    bad = good_summary()
    bad["spans"]["booking-app"]["traces"] = 9
    bad["sdk"]["booking-app"]["dropped"] = 1
    bad["budget"][0]["spent_usd"] = 0.2
    bad["online"] = []
    bad["alerts"][0]["details"]["window_start"] = "2026-12-14T08:00:00Z"
    bad["deliveries"].append({"event": "alert.firing", "delivery": "d1", "valid": False})
    problems = replay.check(bad)
    assert problems[0] == "9 of 10 conversations stored"
    assert "dropped 1" in problems[1]
    assert "helpful spent $0.2000" in problems[2]
    assert "never ran out" in problems[3]
    assert "before the drop" in problems[4]
    assert "one signed alert.firing delivery" in problems[5]
    bad["alerts"] = []
    assert any("expected one booking_drop alert, got 0" in p for p in replay.check(bad))


def test_the_fakes_refuse_a_bad_signature_and_unknown_paths() -> None:
    fakes = replay.Fakes("s" * 24)
    status, _ = fakes.handle("/hook", {"Evalkit-Signature": "t=1,v1=00"}, b"{}")
    assert status == 401
    assert fakes.deliveries[0].valid is False
    assert fakes.handle("/elsewhere", {}, b"{}")[0] == 404


# --- A short replay through the API -----------------------------------------------------


@pytest.fixture
def api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    db = f"sqlite:///{tmp_path / 'traces.db'}"
    env = {
        "EVALKIT_DATABASE_URL": db,
        "EVALKIT_API_TOKENS": TOKEN,
        "EVALKIT_MAX_ACTIVE_RUNS": "0",
        "EVALKIT_TRACES_FILE": str(TRACES / "traces.toml"),
        "EVALKIT_ONLINE_FILE": str(TRACES / "online.toml"),
        "EVALKIT_PRICES_FILE": str(TRACES / "prices.toml"),
        replay.SECRET_ENV: "w" * 32,
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    for var in ("EVALKIT_DRIFT_FILE", "EVALKIT_PROVIDERS_FILE", "EVALKIT_HTTP_TARGETS_FILE"):
        monkeypatch.delenv(var, raising=False)
    engine = make_engine(db)
    upgrade(engine)
    settings = Settings.from_env(env)
    app = create_app(
        settings, sessions=make_session_factory(engine), claude=FakeAnthropic().client()
    )
    config = uvicorn.Config(
        BodyLimit(app, settings.max_body_bytes),
        host="127.0.0.1",
        port=0,
        log_config=None,
        access_log=False,
        lifespan="on",
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "server did not start"
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(10)
    engine.dispose()


def test_a_short_replay_through_the_api(api: str, tmp_path: Path) -> None:
    args = argparse.Namespace(
        api=api,
        token=TOKEN,
        work=str(tmp_path / "work"),
        traces=600,
        hours=12,
        degrade_at=6,
        seed=1,
        summary=None,
    )
    summary = replay.asyncio.run(replay.replay(args))
    assert summary["conversations"] == 600
    assert summary["spans"]["booking-app"]["traces"] == 600
    assert summary["spans"]["booker"]["traces"] == 600
    for name, stats in summary["sdk"].items():
        assert (stats["dropped"], stats["failed"]) == (0, 0), name
    # The application's spans: one root per conversation and one per tool call;
    # the agent's: one per step, each under its conversation's root.
    engine = make_engine(f"sqlite:///{tmp_path / 'traces.db'}")
    sessions = make_session_factory(engine)
    with sessions() as session:
        roots = session.scalars(
            select(TraceSpan).where(TraceSpan.name == "invoke_agent booker")
        ).all()
        steps = session.scalar(
            select(func.count()).select_from(TraceSpan).where(TraceSpan.name == "chat booker")
        )
        orphans = session.scalar(
            select(func.count())
            .select_from(TraceSpan)
            .where(TraceSpan.service == "booker", TraceSpan.parent_span_id.is_(None))
        )
    engine.dispose()
    assert len(roots) == 600
    assert orphans == 0
    assert steps == sum(r.attributes["booking.steps"] for r in roots)
    assert all(r.input_text and r.operation == "invoke_agent" for r in roots)
    # Each evaluator took exactly the traces its hash sample keeps.
    for evaluator in ("booked", "helpful"):
        want = sum(sampled_for(evaluator, r.trace_id, 0.05) for r in roots)
        got = sum(o["spans"] for o in summary["online"] if o["evaluator"] == evaluator)
        assert got == want
        assert 10 <= want <= 60
    for day in summary["budget"]:
        assert day["spent_usd"] <= day["limit_usd"]
        assert day["reserved_usd"] == 0
    assert summary["booked_before"] > 0.7
    assert summary["booked_after"] < 0.45
    # About 5 scores a window: under the monitor's min_samples, so it only learns.
    assert summary["alerts"] == []
    assert summary["deliveries"] == []
    assert (tmp_path / "work" / "drift.toml").read_text().count("127.0.0.1:8769") == 0
