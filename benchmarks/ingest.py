"""Trace ingestion throughput: OTLP/HTTP JSON through ``POST /v1/traces``.

    uv run python benchmarks/ingest.py                          # SQLite
    EVALKIT_BENCH_DATABASE_URL=postgresql+psycopg://... \\
        uv run python benchmarks/ingest.py --spans 100000

Sends synthetic agent traffic (a root span and two GenAI model calls per trace,
with messages, token counts and an e-mail address for redaction to find) in
requests of ``--batch`` spans, one after another, to the app in this process,
and reports spans per second end to end (request parsing, OTLP parsing,
sampling, redaction and the database write) and for each stage on its own.
Every span is new, so every request writes; nothing is sampled out.

Exits 1 if the end-to-end rate is under ``--min-rate`` (2,000 spans per
second, the week 7 target for one instance).

``--online RATE`` adds an online evaluator that selects every model call and
samples RATE of the traces, so the timings include queueing those spans for
scoring in the same transaction (nothing is scored here).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx2

from evalkit.api import create_app
from evalkit.config import Settings
from evalkit.db import make_engine, make_session_factory, upgrade
from evalkit.otlp import parse_export
from evalkit.redaction import Redactor
from evalkit.traces import Ingestor

TOKEN = "bench-token-0123456789"  # noqa: S105 - a local, in-process app


def payload(first_trace: int, traces: int, now_ns: int) -> dict[str, Any]:
    def kv(key: str, value: Any) -> dict[str, Any]:
        v = {"intValue": str(value)} if isinstance(value, int) else {"stringValue": value}
        return {"key": key, "value": v}

    spans = []
    for t in range(first_trace, first_trace + traces):
        trace_id = f"{t:032x}"
        root = f"{t * 4 + 1:016x}"
        start = now_ns + (t % 1_000_000) * 1000
        spans.append(
            {
                "traceId": trace_id,
                "spanId": root,
                "name": "invoke_agent support",
                "kind": 2,
                "startTimeUnixNano": str(start),
                "endTimeUnixNano": str(start + 900_000_000),
                "attributes": [kv("gen_ai.operation.name", "invoke_agent")],
            }
        )
        for i in (2, 3):
            question = f"Order {t}-{i}: where is it? Reply to customer{t}@example.com"
            spans.append(
                {
                    "traceId": trace_id,
                    "spanId": f"{t * 4 + i:016x}",
                    "parentSpanId": root,
                    "name": "chat claude-sonnet-5-5",
                    "kind": 3,
                    "startTimeUnixNano": str(start + i * 1000),
                    "endTimeUnixNano": str(start + 400_000_000),
                    "attributes": [
                        kv("gen_ai.operation.name", "chat"),
                        kv("gen_ai.provider.name", "anthropic"),
                        kv("gen_ai.request.model", "claude-sonnet-5-5"),
                        kv("gen_ai.response.model", "claude-sonnet-5-5"),
                        kv("gen_ai.usage.input_tokens", 812),
                        kv("gen_ai.usage.output_tokens", 64),
                        kv(
                            "gen_ai.input.messages",
                            json.dumps(
                                [{"role": "user", "parts": [{"type": "text", "content": question}]}]
                            ),
                        ),
                        kv(
                            "gen_ai.output.messages",
                            json.dumps(
                                [
                                    {
                                        "role": "assistant",
                                        "parts": [
                                            {
                                                "type": "text",
                                                "content": "It left the warehouse this "
                                                "morning and arrives on Thursday.",
                                            }
                                        ],
                                        "finish_reason": "end_turn",
                                    }
                                ]
                            ),
                        ),
                    ],
                }
            )
    return {
        "resourceSpans": [
            {
                "resource": {"attributes": [kv("service.name", "support-bot")]},
                "scopeSpans": [{"scope": {"name": "bench"}, "spans": spans}],
            }
        ]
    }


async def end_to_end(settings: Settings, url: str, bodies: list[bytes]) -> float:
    engine = make_engine(url)
    upgrade(engine)
    app = create_app(settings, sessions=make_session_factory(engine))
    transport = httpx2.ASGITransport(app=app)
    headers = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"}
    async with httpx2.AsyncClient(transport=transport, base_url="http://bench") as client:
        started = time.perf_counter()
        for body in bodies:
            r = await client.post("/v1/traces", content=body, headers=headers)
            if r.status_code != 200 or r.json():
                raise SystemExit(f"ingest failed: {r.status_code} {r.text[:200]}")
        elapsed = time.perf_counter() - started
    engine.dispose()
    return elapsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spans", type=int, default=30_000)
    parser.add_argument("--batch", type=int, default=600, help="spans per request")
    parser.add_argument("--min-rate", type=float, default=2_000.0)
    parser.add_argument(
        "--online", type=float, metavar="RATE", help="queue RATE of traces for an evaluator"
    )
    args = parser.parse_args()
    per_request = max(1, args.batch // 3)
    requests = max(1, args.spans // (per_request * 3))
    spans = requests * per_request * 3
    now_ns = time.time_ns()

    def bodies(offset: int) -> list[bytes]:
        return [
            json.dumps(payload(offset + r * per_request + 1, per_request, now_ns)).encode()
            for r in range(requests)
        ]

    with tempfile.TemporaryDirectory() as tmp:
        url = os.environ.get("EVALKIT_BENCH_DATABASE_URL", f"sqlite:///{Path(tmp) / 'ingest.db'}")
        env = {"EVALKIT_API_TOKENS": TOKEN, "EVALKIT_MAX_ACTIVE_RUNS": "0"}
        if args.online is not None:
            online = Path(tmp) / "online.toml"
            online.write_text(
                "[online]\n[[online.evaluators]]\nname = 'bench'\n"
                f"sample_rate = {args.online}\ndaily_budget_usd = 1\n"
                "filter = { operations = ['chat'] }\n"
                "scorer = { type = 'regex', pattern = 'order' }\n"
            )
            env["EVALKIT_ONLINE_FILE"] = str(online)
        settings = Settings.from_env(env)
        # Fresh trace ids for each pass, so every pass writes every span.
        base = int.from_bytes(os.urandom(5)) << 16

        sent = bodies(base)
        size = sum(len(b) for b in sent)
        elapsed = asyncio.run(end_to_end(settings, url, sent))
        rate = spans / elapsed

        stages = bodies(base + 10**9)
        t0 = time.perf_counter()
        parsed = [parse_export(b) for b in stages]
        t1 = time.perf_counter()
        engine = make_engine(url)
        ingestor = Ingestor(
            make_session_factory(engine),
            settings.traces,
            Redactor(),
            evaluators=settings.online.evaluators,
        )
        rows = [[ingestor.row(s, datetime.now(UTC)) for s in p.spans] for p in parsed]
        t2 = time.perf_counter()
        for batch in rows:
            ingestor.write(batch)
        t3 = time.perf_counter()
        engine.dispose()

    backend = url.split(":", 1)[0]
    print(f"{backend}: {spans:,} spans in {requests} requests of {per_request * 3} spans")
    if args.online is not None:
        print(f"  online evaluator        {args.online:.0%} of traces queued")
    print(f"  request bodies          {size / requests / 1024:8.1f} KiB each")
    print(f"  end to end              {rate:10,.0f} spans/s")
    print(f"  OTLP JSON parsing       {spans / (t1 - t0):10,.0f} spans/s")
    print(f"  redaction and rows      {spans / (t2 - t1):10,.0f} spans/s")
    print(f"  database write          {spans / (t3 - t2):10,.0f} spans/s")
    if rate < args.min_rate:
        raise SystemExit(f"{rate:,.0f} spans/s is under the {args.min_rate:,.0f} target")


if __name__ == "__main__":
    main()
