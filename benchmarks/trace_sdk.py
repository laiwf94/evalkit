"""What the tracing SDK (sdk/python/evalkit_trace) costs the application.

    uv run python benchmarks/trace_sdk.py [--spans 200000]

Reports, per span, the time spent on the application's thread to start a
span, set four attributes and end it, for a tracer that is off, a trace
that is sampled out, and a sampled trace handed to the batch queue; then
the export thread's cost to encode a span to OTLP/JSON and gzip it, the
memory a full default queue (2,048 spans) holds, and the throughput of the
whole pipeline into an exporter that discards what it is given.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sdk" / "python"))

import evalkit_trace as et
from evalkit_trace.spans import encode_export


class Discard:
    def __init__(self) -> None:
        self.spans = 0

    def export(self, request: dict[str, Any]) -> et.ExportResult:
        body = json.dumps(request, separators=(",", ":")).encode()
        gzip.compress(body, compresslevel=1)
        self.spans += len(request["resourceSpans"][0]["scopeSpans"][0]["spans"])
        return et.ExportResult(True)

    def shutdown(self) -> None:
        pass


class Hold:
    """Never called: the batch thread is kept from starting by a huge delay."""

    def export(self, request: dict[str, Any]) -> et.ExportResult:
        return et.ExportResult(True)

    def shutdown(self) -> None:
        pass


ATTRS = {"user.tier": "pro", "retrieval.k": 5, "cache.hit": False, "latency.budget_ms": 2.5}


def per_span(tracer: et.Tracer, n: int) -> float:
    """Microseconds per span on the calling thread: start, 4 attributes, end."""
    gc.collect()
    start = time.perf_counter()
    for _ in range(n):
        with tracer.span("step") as s:
            s.set_attributes(ATTRS)
    return (time.perf_counter() - start) / n * 1e6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spans", type=int, default=200_000)
    args = parser.parse_args()
    n = args.spans

    off = per_span(et.Tracer(), n)
    unsampled = per_span(et.Tracer(exporter=Hold(), sample_rate=0), n)
    queue = et.Tracer(exporter=Hold(), max_queue=n, max_batch=n, delay=3600)
    queued = per_span(queue, n)
    queue.shutdown(0)

    batch = []
    t = et.Tracer(exporter=Hold(), max_queue=512, max_batch=512, delay=3600)
    for i in range(512):
        s = t.start_span("chat claude-haiku-5-5", kind="client")
        s.set_attributes(ATTRS)
        s.set_attribute(
            "gen_ai.input.messages",
            json.dumps(
                [
                    {
                        "role": "user",
                        "parts": [
                            {
                                "type": "text",
                                "content": f"Question {i} about an order, about 200 characters "
                                * 4,
                            }
                        ],
                    }
                ]
            ),
        )
        s.end()
        if isinstance(s, et.Span):
            batch.append(s)
    rounds = 40
    start = time.perf_counter()
    for _ in range(rounds):
        request = encode_export(batch, t.resource, "evalkit_trace", et.VERSION)
        body = gzip.compress(json.dumps(request, separators=(",", ":")).encode(), compresslevel=1)
    encode_us = (time.perf_counter() - start) / (rounds * len(batch)) * 1e6
    t.shutdown(0)

    gc.collect()
    tracemalloc.start()
    held = et.Tracer(exporter=Hold(), max_batch=2048, delay=3600)  # a full default queue
    for _ in range(2048):
        with held.span("step") as s:
            s.set_attributes(ATTRS)
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    held.shutdown(0)

    sink = Discard()
    pipeline = et.Tracer(exporter=sink, max_queue=n)
    start = time.perf_counter()
    for _ in range(n):
        with pipeline.span("step") as s:
            s.set_attributes(ATTRS)
    pipeline.flush(60)
    elapsed = time.perf_counter() - start
    stats = pipeline.stats()
    pipeline.shutdown()

    print(f"python {sys.version.split()[0]}, {n:,} spans")
    print(f"tracer off:           {off:6.2f} us per span")
    print(f"sampled out:          {unsampled:6.2f} us per span")
    print(f"sampled, queued:      {queued:6.2f} us per span")
    print(f"encode + gzip:        {encode_us:6.2f} us per span (export thread, with a message)")
    print(f"full default queue:   {current / 1024 / 1024:6.2f} MiB for 2,048 spans")
    print(
        f"end to end:           {sink.spans / elapsed:,.0f} spans per second "
        f"(exported {stats.exported:,}, dropped {stats.dropped:,})"
    )
    print(f"gzip ratio:           {len(body) / len(json.dumps(request).encode()):.2f}")


if __name__ == "__main__":
    main()
