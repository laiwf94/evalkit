"""Production traffic for the booking agent, through evalkit's whole trace pipeline.

    uv run python examples/traces/replay.py --api http://127.0.0.1:8080 --token TOKEN \\
        --work /tmp/traces --traces 10000

It plays a booking application in production for ``--hours`` (60) simulated
hours that end at the last window boundary before now, and checks what evalkit
makes of it:

* **The application** (service ``booking-app``) takes each request in an
  ``invoke_agent booker`` span, asks the reference agent
  (``examples/agent_server.py``, service ``booker``, run here on a local port)
  for each step over HTTP with the span's ``traceparent``, and runs the tool
  calls the agent makes against the tools in ``sandbox.toml``, each in an
  ``execute_tool`` span. Both services trace with the SDK in ``sdk/python``
  and export OTLP/HTTP JSON to the evalkit API given by ``--api``, so every
  span reaches ``POST /v1/traces`` the way a deployment's would.
* **Traffic**: ``--traces`` conversations, spread over the hours. Users ask for
  a table on a date, at a time, ask what is free, give the date in a second
  message, or forget the date. At ``--degrade-at`` (hour 44) the agent stops
  looking tables up before booking (``skip_lookup``): the planted quality drop.
* **Online evaluators** (``online.toml``): ``booked`` checks 5% of the
  conversations for a confirmation code, and ``helpful``, a judge served by a
  fake model in this process, rates another 5% under a daily budget that is
  too small for all of them.
* **Drift**: a monitor on ``booked`` (two-hour windows, ``drift.toml`` written
  to ``--work``) raises an alert, delivered as a signed webhook to a receiver
  in this process that checks the signature.

Time: the spans carry simulated timestamps (each conversation starts at its
moment in the simulated hour and its spans run 100 times slower than the real
calls did), and the online scorer and the drift watcher get clocks set to the
end of each simulated hour. Everything else (ingestion, sampling, queueing,
budgets, CUSUM, alerting and delivery) is the code a deployment runs. So 60
hours take about a minute, and windows close the way they would in production.
Trace and span ids come from generators seeded with ``--seed``, so the
samples the evaluators take, and every score, window and alert, are the same
on every run.

Exits 1 when an expectation fails: every conversation stored with all its
spans, nothing dropped by the SDK, each day's judge spend within its budget,
and exactly one alert, raised after the drop, delivered once with a valid
signature. ``--summary`` writes the figures as JSON.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx2
from sqlalchemy import distinct, func, select

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent.parent / "sdk" / "python")]

import agent_server  # noqa: E402 - examples/agent_server.py

import evalkit_trace as et  # noqa: E402 - sdk/python
from evalkit.alerts import Dispatcher, verify_signature  # noqa: E402
from evalkit.config import Settings  # noqa: E402
from evalkit.db import make_engine, make_session_factory  # noqa: E402
from evalkit.db.models import Alert, OnlineScore, TraceSpan  # noqa: E402
from evalkit.drift import DriftWatcher  # noqa: E402
from evalkit.online import BudgetLedger, OnlineScorer  # noqa: E402
from evalkit.providers.registry import ProviderRegistry  # noqa: E402
from evalkit.tools.sandbox import ToolSandbox, load_sandbox  # noqa: E402

APP = "booking-app"
WINDOW_SECONDS = 7200
SPEED = 100.0  # simulated seconds per real second inside a conversation
SECRET_ENV = "EVALKIT_DEMO_WEBHOOK_SECRET"  # noqa: S105 - a variable name
JUDGE_MODEL = "judge-1"
MONITOR = "booking_drop"

# The free tables, as sandbox.toml answers find_slots.
FREE = {
    "2027-01-08": ["19:00", "20:30", "21:15"],
    "2027-01-09": ["18:00", "21:45"],
    "2027-01-10": ["20:00"],
    "2027-01-11": [],
    "2027-01-12": ["12:30", "13:00", "19:30"],
    "2027-01-13": ["21:00", "22:00"],
    "2027-01-14": ["19:00"],
    "2027-01-15": ["17:30", "18:15"],
}
TIMES = ["18:30", "19:00", "20:00", "20:30", "21:00"]


# Traffic ---------------------------------------------------------------------


def request(rng: random.Random) -> list[str]:
    """One user's messages: what they ask, and a second message when the
    first leaves the date out on purpose."""
    day = rng.choice(sorted(FREE))
    people = rng.randint(2, 6)
    kind = rng.random()
    if kind < 0.35:
        return [f"Book a table for {people} on {day}, please."]
    if kind < 0.65:
        free = FREE[day]
        at = rng.choice(free) if free and rng.random() < 0.6 else rng.choice(TIMES)
        return [f"Could we get a table for {people} on {day} at {at}?"]
    if kind < 0.80:
        return [f"I'd like to book a table for {people}.", f"{day}, please."]
    if kind < 0.92:
        return [f"Is anything free on {day}?"]
    return ["Book me something nice."]


def schedule(traces: int, hours: int, rng: random.Random) -> list[int]:
    """Conversations per hour: a mild daily cycle, summing to ``traces``."""
    weights = [1 + 0.3 * math.sin(2 * math.pi * h / 24) for h in range(hours)]
    total = sum(weights)
    counts = [int(traces * w / total) for w in weights]
    for i in rng.sample(range(hours), traces - sum(counts)):
        counts[i] += 1
    return counts


class SimClock:
    """Simulated time: ``jump`` sets it, then it runs ``speed`` times faster
    than real time until the next jump."""

    def __init__(self, speed: float) -> None:
        self.speed = speed
        self.lock = threading.Lock()
        self.base = 0.0
        self.real = time.perf_counter()

    def jump(self, at: float) -> None:
        with self.lock:
            self.base, self.real = at, time.perf_counter()

    def now(self) -> float:
        with self.lock:
            return self.base + (time.perf_counter() - self.real) * self.speed

    def now_ns(self) -> int:
        return int(self.now() * 1e9)


# Fakes: the judge's model and the on-call webhook ----------------------------------


def judge_reply(body: dict[str, Any]) -> dict[str, Any]:
    """An OpenAI-compatible chat completion for evalkit's rubric judge: 5 for a
    booking, 4 for a clear no, 3 for a question back, 2 for an apology."""
    prompt = str(body["messages"][-1]["content"])
    response = prompt.rsplit("<response>", 1)[-1]
    if "confirmation BK-" in response:
        score, why = 5, "The table is booked and the code given."
    elif "no free tables" in response:
        score, why = 4, "Clear that nothing is free."
    elif "?" in response:
        score, why = 3, "Asks for what it needs."
    else:
        score, why = 2, "Apologises without booking."
    content = json.dumps({"reasoning": why, "score": score})
    return {
        "id": "chatcmpl-demo",
        "object": "chat.completion",
        "model": body["model"],
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": sum(len(str(m.get("content", ""))) for m in body["messages"]) // 4,
            "completion_tokens": len(content) // 4,
        },
    }


@dataclass
class Received:
    event: str
    delivery: str
    valid: bool
    alert: dict[str, Any]


@dataclass
class Fakes:
    secret: str
    judge_calls: int = 0
    deliveries: list[Received] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def handle(self, path: str, headers: Any, raw: bytes) -> tuple[int, bytes]:
        if path == "/v1/chat/completions":
            with self.lock:
                self.judge_calls += 1
            return HTTPStatus.OK, json.dumps(judge_reply(json.loads(raw))).encode()
        if path == "/hook":
            valid = verify_signature(self.secret, headers.get("Evalkit-Signature", ""), raw)
            got = Received(
                headers.get("Evalkit-Event", ""),
                headers.get("Evalkit-Delivery", ""),
                valid,
                json.loads(raw),
            )
            with self.lock:
                self.deliveries.append(got)
            return (HTTPStatus.OK if valid else HTTPStatus.UNAUTHORIZED), b"{}"
        return HTTPStatus.NOT_FOUND, b"{}"


def serve(fakes: Fakes) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            status, payload = fakes.handle(self.path, self.headers, raw)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def thread_server(server: ThreadingHTTPServer) -> str:
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}"


# The application -------------------------------------------------------------------


def text_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The dialogue as the user saw it, in the GenAI role-and-parts shape."""
    return [
        {"role": m["role"], "parts": [{"type": "text", "content": m["content"]}]}
        for m in messages
        if m["role"] in ("user", "assistant") and m.get("content")
    ]


class Application:
    """The booking application: one traced conversation per request."""

    def __init__(
        self, tracer: et.Tracer, agent_url: str, sandbox: Path, client: httpx2.AsyncClient
    ) -> None:
        self.tracer = tracer
        self.agent_url = agent_url
        self.spec, self.fixtures = load_sandbox(sandbox)
        self.client = client

    async def converse(self, number: int, turns: list[str], max_steps: int = 8) -> str:
        session = f"s-{hashlib.sha256(str(number).encode()).hexdigest()[:32]}"
        sandbox = ToolSandbox(self.spec, self.fixtures, session=session, sleep=_no_sleep)
        attributes = {
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": agent_server.AGENT,
            "gen_ai.provider.name": agent_server.PROVIDER,
            "gen_ai.request.model": agent_server.MODEL,
        }
        with self.tracer.span(
            f"invoke_agent {agent_server.AGENT}", kind="server", attributes=attributes, root=True
        ) as root:
            messages: list[dict[str, Any]] = []
            reply = ""
            step = 0
            for turn in turns:
                messages.append({"role": "user", "content": turn})
                while step < max_steps:
                    headers: dict[str, str] = {}
                    et.inject(headers, root)
                    body = {
                        "protocol": agent_server.PROTOCOL,
                        "session_id": session,
                        "step": step,
                        "request_id": hashlib.sha256(f"{session}:{step}".encode()).hexdigest()[:32],
                        "messages": messages,
                        "tools": sandbox.definitions(),
                        "budget": {"steps_remaining": max_steps - step, "tokens_remaining": None},
                    }
                    answer = await self.client.post(self.agent_url, json=body, headers=headers)
                    answer.raise_for_status()
                    step += 1
                    message = answer.json()["message"]
                    messages.append({"role": "assistant", **message})
                    if not message["tool_calls"]:
                        reply = message["content"]
                        break
                    results = [await self.tool(root, sandbox, c) for c in message["tool_calls"]]
                    messages.append({"role": "tool", "results": results})
            root.set_attributes(
                {
                    "gen_ai.input.messages": json.dumps(text_messages(messages[:-1])),
                    "gen_ai.output.messages": json.dumps(
                        [{"role": "assistant", "parts": [{"type": "text", "content": reply}]}]
                    ),
                    "booking.steps": step,
                }
            )
            return reply

    async def tool(self, root: Any, sandbox: ToolSandbox, call: dict[str, Any]) -> dict[str, Any]:
        attributes = {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": call["name"],
            "gen_ai.tool.call.id": call["id"],
        }
        with self.tracer.span(
            f"execute_tool {call['name']}", attributes=attributes, parent=root
        ) as span:
            done = await sandbox.call(call["name"], call["arguments"])
            if done.status != "ok":
                span.set_status("error", done.error or done.status)
                return {"id": call["id"], "name": call["name"], "error": done.error}
            return {"id": call["id"], "name": call["name"], "result": done.result}


async def _no_sleep(seconds: float) -> None:
    return None


# The run ---------------------------------------------------------------------------


def write_config(work: Path, fakes_url: str) -> dict[str, str]:
    """Operator config with the fakes' port: the judge's provider and the
    drift monitor with its webhook. Returns the variables that name them."""
    providers = work / "providers.toml"
    providers.write_text(
        "[providers.demo-judge]\n"
        'kind = "openai_compat"\n'
        f'base_url = "{fakes_url}/v1"\n'
        'output_limit_field = "max_tokens"\n'
    )
    drift = work / "drift.toml"
    drift.write_text((HERE / "drift.toml").read_text().replace("http://127.0.0.1:8769", fakes_url))
    return {"EVALKIT_PROVIDERS_FILE": str(providers), "EVALKIT_DRIFT_FILE": str(drift)}


@dataclass
class Hourly:
    hour: int
    start: datetime
    conversations: int
    booked: int
    degraded: bool


class Replay:
    """The fakes, the traced services and evalkit's scorer, watcher and
    dispatcher, wired to one database and one simulated clock."""

    def __init__(self, args: argparse.Namespace, work: Path) -> None:
        self.args = args
        secret = os.environ.get(SECRET_ENV) or hashlib.sha256(os.urandom(16)).hexdigest()
        os.environ[SECRET_ENV] = secret
        self.fakes = Fakes(secret)
        self.fakes_server = serve(self.fakes)
        fakes_url = f"http://127.0.0.1:{self.fakes_server.server_address[1]}"
        self.settings = Settings.from_env(dict(os.environ) | write_config(work, fakes_url))
        self.engine = make_engine(self.settings.database_url)
        self.sessions = make_session_factory(self.engine)
        providers = ProviderRegistry(self.settings.provider_configs(), self.settings.price_book())
        self.providers = providers

        self.clock = SimClock(SPEED)
        endpoint = args.api.rstrip("/") + "/v1/traces"
        self.tracers = {
            name: et.Tracer(
                exporter=et.OtlpHttpExporter(
                    endpoint, headers={"Authorization": f"Bearer {args.token}"}, timeout=30.0
                ),
                service_name=name,
                max_queue=200_000,
                max_batch=512,
                delay=0.2,
                clock=self.clock.now_ns,
                # Seeded ids: the 5% samples, and so every score, window and
                # alert, are the same on every run with the same --seed.
                ids=random.Random(f"{args.seed}:{name}"),  # noqa: S311 - not secrets
            )
            for name in (APP, agent_server.AGENT)
        }
        self.agent = agent_server.Agent(tracer=self.tracers[agent_server.AGENT])
        self.agent_server = agent_server.make_server("127.0.0.1", 0, self.agent)
        self.agent_url = thread_server(self.agent_server) + "/v1/step"
        # The scorer and the watcher work as of the end of each simulated hour;
        # the dispatcher sends in real time, so signatures are fresh.
        self.scored_at = 0.0
        settings = self.settings
        self.online = OnlineScorer(
            self.sessions, settings.online, providers, owner="replay", clock=lambda: self.scored_at
        )
        self.watcher = DriftWatcher(
            self.sessions, settings.drift, providers, owner="replay", clock=lambda: self.scored_at
        )
        self.dispatcher = Dispatcher(
            self.sessions, settings.drift.webhooks, settings.drift.delivery, owner="replay"
        )
        now = time.time()
        self.end = now - now % WINDOW_SECONDS
        self.start = self.end - args.hours * 3600
        self.hourly: list[Hourly] = []
        self.conversations = 0
        self.seconds = 0.0

    async def run(self) -> None:
        args = self.args
        rng = random.Random(args.seed)  # noqa: S311 - traffic, not secrets
        counts = schedule(args.traces, args.hours, rng)
        began = time.perf_counter()
        limits = httpx2.Limits(max_connections=4)
        async with httpx2.AsyncClient(limits=limits, timeout=30.0) as client:
            app = Application(self.tracers[APP], self.agent_url, HERE / "sandbox.toml", client)
            for hour in range(args.hours):
                at = self.start + hour * 3600
                self.agent.skip_lookup = hour >= args.degrade_at
                offsets = sorted(rng.uniform(0, 3540) for _ in range(counts[hour]))
                booked = 0
                for offset in offsets:
                    self.clock.jump(at + offset)
                    reply = await app.converse(self.conversations, request(rng))
                    booked += "confirmation BK-" in reply
                    self.conversations += 1
                await self.close_hour(at)
                when = datetime.fromtimestamp(at, UTC)
                self.hourly.append(Hourly(hour, when, counts[hour], booked, self.agent.skip_lookup))
        self.seconds = time.perf_counter() - began
        for _ in range(50):  # a failed delivery is retried after a short backoff
            if self.fakes.deliveries:
                break
            await self.dispatcher.run_once()
            await asyncio.sleep(0.1)

    async def close_hour(self, at: float) -> None:
        """Send the hour's spans, score what they queued, check the drift
        monitor and deliver any notification."""
        for tracer in self.tracers.values():
            if not await asyncio.to_thread(tracer.flush, 60.0):
                raise SystemExit("the tracing SDK could not send its spans in 60 s")
        self.scored_at = at + 3599
        while await self.online.run_once():
            pass
        self.scored_at = at + 3600
        await self.watcher.run_once()
        while await self.dispatcher.run_once():
            pass

    async def aclose(self) -> None:
        for tracer in self.tracers.values():
            await asyncio.to_thread(tracer.shutdown, 10.0)
        await self.dispatcher.sender.aclose()
        await self.providers.aclose()
        for server in (self.agent_server, self.fakes_server):
            server.shutdown()
            server.server_close()
        self.engine.dispose()

    def budget(self) -> list[dict[str, Any]]:
        """The judge's spend on each simulated day."""
        ledger = BudgetLedger(self.sessions)
        helpful = self.settings.online.evaluator("helpful")
        hours = range(self.args.hours)
        days = sorted({datetime.fromtimestamp(self.start + h * 3600, UTC).date() for h in hours})
        out = []
        for day in days:
            spend = ledger.spend("helpful", helpful.daily_budget_usd, day)
            out.append(
                {
                    "day": day.isoformat(),
                    "spent_usd": spend.spent_micros / 1e6,
                    "reserved_usd": spend.reserved_micros / 1e6,
                    "limit_usd": helpful.daily_budget_usd,
                    "calls": spend.calls,
                    "refused": spend.refused,
                }
            )
        return out

    def summary(self) -> dict[str, Any]:
        with self.sessions() as session:
            stored = session.execute(
                select(TraceSpan.service, func.count(), func.count(distinct(TraceSpan.trace_id)))
                .where(TraceSpan.start_ns >= int(self.start * 1e9))
                .group_by(TraceSpan.service)
            ).all()
            outcomes = session.execute(
                select(OnlineScore.evaluator, OnlineScore.state, func.count())
                .group_by(OnlineScore.evaluator, OnlineScore.state)
                .order_by(OnlineScore.evaluator, OnlineScore.state)
            ).all()
            alerts = [
                {"monitor": a.monitor, "state": a.state, "summary": a.summary, "details": a.details}
                for a in session.scalars(select(Alert).order_by(Alert.opened_at))
            ]
        spans = {service: {"spans": n, "traces": t} for service, n, t in stored}
        stats = {name: t.stats() for name, t in self.tracers.items()}
        moment = lambda seconds: datetime.fromtimestamp(seconds, UTC).isoformat()  # noqa: E731
        return {
            "conversations": self.conversations,
            "hours": self.args.hours,
            "degrade_at": moment(self.start + self.args.degrade_at * 3600),
            "start": moment(self.start),
            "end": moment(self.end),
            "seconds": round(self.seconds, 1),
            "spans": spans,
            "sdk": {
                name: {"exported": s.exported, "dropped": s.dropped, "failed": s.failed}
                for name, s in stats.items()
            },
            "booked_before": _rate([h for h in self.hourly if not h.degraded]),
            "booked_after": _rate([h for h in self.hourly if h.degraded]),
            "online": [{"evaluator": e, "state": s, "spans": n} for e, s, n in outcomes],
            "judge_calls": self.fakes.judge_calls,
            "budget": self.budget(),
            "alerts": alerts,
            "deliveries": [
                {"event": d.event, "delivery": d.delivery, "valid": d.valid}
                for d in self.fakes.deliveries
            ],
        }


async def replay(args: argparse.Namespace) -> dict[str, Any]:
    """Replay the traffic and return what evalkit made of it."""
    work = Path(args.work)
    await asyncio.to_thread(work.mkdir, parents=True, exist_ok=True)
    run = Replay(args, work)
    try:
        await run.run()
        return run.summary()
    finally:
        await run.aclose()


def _rate(hours: list[Hourly]) -> float:
    total = sum(h.conversations for h in hours)
    return round(sum(h.booked for h in hours) / total, 3) if total else 0.0


def check(summary: dict[str, Any]) -> list[str]:
    """What went wrong, if anything."""
    problems = []
    app = summary["spans"].get(APP, {"traces": 0})
    if app["traces"] != summary["conversations"]:
        problems.append(f"{app['traces']} of {summary['conversations']} conversations stored")
    for name, s in summary["sdk"].items():
        if s["dropped"] or s["failed"]:
            problems.append(
                f"{name}: the SDK dropped {s['dropped']} and failed {s['failed']} spans"
            )
    for day in summary["budget"]:
        if day["spent_usd"] > day["limit_usd"] + 1e-9 or day["reserved_usd"] > 1e-9:
            problems.append(f"helpful spent ${day['spent_usd']:.4f} on {day['day']}")
    refused = sum(o["spans"] for o in summary["online"] if o["state"] == "over_budget")
    if not refused:
        problems.append("the judge's budget never ran out, so it was not tested")
    alerts = summary["alerts"]
    if len(alerts) != 1 or alerts[0]["monitor"] != MONITOR:
        problems.append(f"expected one {MONITOR} alert, got {len(alerts)}")
    else:
        window = alerts[0]["details"].get("window_start", "")
        if window < summary["degrade_at"]:
            problems.append(f"the alert's window {window} is before the drop")
    deliveries = summary["deliveries"]
    if [(d["event"], d["valid"]) for d in deliveries] != [("alert.firing", True)]:
        problems.append(f"expected one signed alert.firing delivery, got {deliveries}")
    return problems


def report(summary: dict[str, Any]) -> str:
    lines = [
        f"{summary['conversations']:,} conversations over {summary['hours']} simulated hours "
        f"({summary['start']} to {summary['end']}), replayed in {summary['seconds']} s",
    ]
    for service, s in sorted(summary["spans"].items()):
        lines.append(f"  {service:<12} {s['traces']:>6,} traces {s['spans']:>7,} spans stored")
    lines.append(
        f"booked: {summary['booked_before']:.1%} of conversations before the drop at "
        f"{summary['degrade_at']}, {summary['booked_after']:.1%} after"
    )
    by: dict[str, Counter[str]] = {}
    for o in summary["online"]:
        by.setdefault(o["evaluator"], Counter())[o["state"]] += o["spans"]
    for evaluator, states in sorted(by.items()):
        shown = ", ".join(f"{n} {state}" for state, n in sorted(states.items()))
        lines.append(f"online {evaluator}: {shown}")
    for day in summary["budget"]:
        lines.append(
            f"  helpful on {day['day']}: {day['calls']} judge calls, {day['refused']} refused, "
            f"${day['spent_usd']:.4f} spent of ${day['limit_usd']:.2f}"
        )
    for a in summary["alerts"]:
        lines.append(f"alert {a['monitor']} {a['state']}: {a['summary']}")
    for d in summary["deliveries"]:
        verdict = "valid" if d["valid"] else "INVALID"
        lines.append(f"webhook {d['event']} delivery {d['delivery']}: signature {verdict}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api", required=True, help="the evalkit API, e.g. http://127.0.0.1:8080")
    parser.add_argument("--token", required=True, help="an evalkit API token")
    parser.add_argument("--work", required=True, help="a directory for the config it writes")
    parser.add_argument("--traces", type=int, default=10_000, help="conversations (10,000)")
    parser.add_argument("--hours", type=int, default=60, help="simulated hours (60)")
    parser.add_argument(
        "--degrade-at", type=int, default=44, help="the hour the agent starts booking blind (44)"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--summary", help="write the figures here as JSON")
    args = parser.parse_args(argv)
    if not 0 < args.degrade_at < args.hours or args.hours % (WINDOW_SECONDS // 3600):
        parser.error("--degrade-at must fall inside --hours, a whole number of windows")
    summary = asyncio.run(replay(args))
    if args.summary:
        Path(args.summary).write_text(json.dumps(summary, indent=2) + "\n")
    print(report(summary))
    problems = check(summary)
    for p in problems:
        print(f"FAILED: {p}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
