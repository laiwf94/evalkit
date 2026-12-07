"""Builders for OTLP/HTTP JSON trace payloads, shaped as exporters send them."""

from __future__ import annotations

import json
import random
from typing import Any

NOW_NS = 1_765_800_000 * 10**9  # Mon 15 Dec 2025 12:00:00 UTC
NOW = NOW_NS / 1e9


def value(v: Any) -> dict[str, Any]:
    """A Python value as an OTLP ``AnyValue``, the way the SDKs encode it."""
    if isinstance(v, bool):
        return {"boolValue": v}
    if isinstance(v, int):
        return {"intValue": str(v)}
    if isinstance(v, float):
        return {"doubleValue": v}
    if isinstance(v, str):
        return {"stringValue": v}
    if isinstance(v, list):
        return {"arrayValue": {"values": [value(x) for x in v]}}
    if isinstance(v, dict):
        return {"kvlistValue": {"values": attrs(v)}}
    if v is None:
        return {}
    raise TypeError(v)


def attrs(mapping: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"key": k, "value": value(v)} for k, v in mapping.items()]


def span(
    trace: int | str,
    span_id: int | str,
    *,
    parent: int | str | None = None,
    name: str = "chat claude",
    start_ns: int = NOW_NS,
    duration_ns: int = 250_000_000,
    kind: int = 3,
    status: int = 0,
    message: str = "",
    attributes: dict[str, Any] | None = None,
    events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "traceId": trace if isinstance(trace, str) else f"{trace:032x}",
        "spanId": span_id if isinstance(span_id, str) else f"{span_id:016x}",
        "parentSpanId": ""
        if parent is None
        else (parent if isinstance(parent, str) else f"{parent:016x}"),
        "name": name,
        "kind": kind,
        "startTimeUnixNano": str(start_ns),
        "endTimeUnixNano": str(start_ns + duration_ns),
        "attributes": attrs(attributes or {}),
        "status": {"code": status, "message": message} if status or message else {},
    }
    if events:
        out["events"] = [
            {
                "timeUnixNano": str(start_ns),
                "name": e["name"],
                "attributes": attrs(e.get("attributes", {})),
            }
            for e in events
        ]
    return out


def export(
    *spans: dict[str, Any], service: str = "support-bot", scope: str = "evalkit.tests"
) -> dict[str, Any]:
    return {
        "resourceSpans": [
            {
                "resource": {"attributes": attrs({"service.name": service})},
                "scopeSpans": [{"scope": {"name": scope, "version": "1"}, "spans": list(spans)}],
            }
        ]
    }


def chat_span(
    trace: int | str,
    span_id: int | str,
    *,
    question: str = "Where is my order?",
    answer: str = "It ships tomorrow.",
    **kw: Any,
) -> dict[str, Any]:
    """A model call under the current GenAI semantic conventions."""
    attributes = {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "anthropic",
        "gen_ai.request.model": "claude-sonnet-5-5",
        "gen_ai.response.model": "claude-sonnet-5-5",
        "gen_ai.usage.input_tokens": 20,
        "gen_ai.usage.output_tokens": 7,
        "gen_ai.response.finish_reasons": ["end_turn"],
        "gen_ai.input.messages": json.dumps(
            [{"role": "user", "parts": [{"type": "text", "content": question}]}]
        ),
        "gen_ai.output.messages": json.dumps(
            [
                {
                    "role": "assistant",
                    "parts": [{"type": "text", "content": answer}],
                    "finish_reason": "end_turn",
                }
            ]
        ),
        **kw.pop("attributes", {}),
    }
    return span(trace, span_id, attributes=attributes, **kw)


def traffic(
    traces: int, *, seed: int = 0, spans_per_trace: int = 3, start_ns: int = NOW_NS
) -> list[dict[str, Any]]:
    """Synthetic traffic: each trace is an agent root span with model calls under it."""
    rng = random.Random(seed)
    out = []
    for t in range(traces):
        trace = rng.getrandbits(128) | 1
        root = rng.getrandbits(64) | 1
        begin = start_ns + t * 1_000_000
        out.append(span(trace, root, name="invoke_agent", kind=2, start_ns=begin))
        for i in range(spans_per_trace - 1):
            out.append(
                chat_span(
                    trace,
                    rng.getrandbits(64) | 1,
                    parent=root,
                    start_ns=begin + (i + 1) * 1000,
                    question=f"question {t}.{i}",
                    answer=f"answer {t}.{i}",
                    status=2 if rng.random() < 0.1 else 0,
                )
            )
    return out
