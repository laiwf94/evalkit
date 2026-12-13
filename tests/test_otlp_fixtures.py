"""Semantic convention fixtures: export requests shaped as real instrumentation
sends them, with what evalkit must read from each written out by hand.

Each file in ``tests/fixtures/otlp`` holds a raw OTLP/JSON ``request`` and the
``expected`` reading of every span in it. The fixtures cover the three message
shapes the GenAI conventions have had (typed parts in attributes, either as
JSON strings or as structured values; per-message span events; indexed
prompt and completion attributes), spans with no GenAI attributes, and the
encodings exporters disagree on (enum names, numeric 64-bit integers).

The same requests are then broken in every way a single span can be broken,
to check that the broken span alone is rejected, with its index, and that
the rest of the request reads exactly as before; and cut short at every
point, to check that a truncated body fails as a whole with ``OtlpError``.
"""

from __future__ import annotations

import copy
import gzip
import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx2
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from evalkit.api import BodyLimit, create_app
from evalkit.config import Settings
from evalkit.db.models import TraceSpan
from evalkit.otlp import OtlpError, Rejected, Span, parse_export
from tests.fake_anthropic import FakeAnthropic
from tests.otlp_payloads import NOW

FIXTURES = Path(__file__).parent / "fixtures" / "otlp"
NAMES = sorted(p.name for p in FIXTURES.glob("*.json"))
TOKEN = "fixture-token-0123456789abcdef"


def load(name: str) -> dict[str, Any]:
    doc: dict[str, Any] = json.loads((FIXTURES / name).read_text())
    return doc


def reading(span: Span) -> dict[str, Any]:
    """What the fixtures' ``expected`` entries record about a parsed span."""
    g = span.genai
    return {
        "span_id": span.span_id,
        "parent_span_id": span.parent_span_id,
        "name": span.name,
        "kind": span.kind,
        "status": span.status,
        "status_message": span.status_message,
        "service": span.service,
        "scope": span.scope,
        "genai": None
        if g is None
        else {
            "operation": g.operation,
            "provider": g.provider,
            "request_model": g.request_model,
            "response_model": g.response_model,
            "input_tokens": g.input_tokens,
            "output_tokens": g.output_tokens,
            "finish_reasons": g.finish_reasons,
            "system": g.system,
            "input_messages": g.input_messages,
            "output_messages": g.output_messages,
            "input_text": g.input_text,
            "output_text": g.output_text,
        },
    }


def raw_spans(request: dict[str, Any]) -> list[dict[str, Any]]:
    """Every span of a request, in the order the receiver indexes them."""
    return [s for rs in request["resourceSpans"] for ss in rs["scopeSpans"] for s in ss["spans"]]


def test_the_fixtures_cover_every_message_shape() -> None:
    assert len(NAMES) >= 5
    shapes: set[str] = set()
    for name in NAMES:
        for s in raw_spans(load(name)["request"]):
            keys = {a["key"] for a in s["attributes"]}
            events = {e["name"] for e in s.get("events", [])}
            if "gen_ai.input.messages" in keys:
                value = next(
                    a["value"] for a in s["attributes"] if a["key"] == "gen_ai.input.messages"
                )
                shapes.add("parts-json" if "stringValue" in value else "parts-structured")
            if "gen_ai.user.message" in events:
                shapes.add("events")
            if any(k.startswith("gen_ai.prompt.") for k in keys):
                shapes.add("indexed")
            if not any(k.startswith("gen_ai.") for k in keys):
                shapes.add("plain")
    assert shapes == {"parts-json", "parts-structured", "events", "indexed", "plain"}


@pytest.mark.parametrize("name", NAMES)
def test_each_fixture_reads_as_written_down(name: str) -> None:
    doc = load(name)
    parsed = parse_export(json.dumps(doc["request"]))
    assert parsed.rejected == []
    assert [reading(s) for s in parsed.spans] == doc["expected"]
    assert [s.index for s in parsed.spans] == list(range(len(doc["expected"])))
    # Attributes, events and links survive alongside the columns.
    for raw, span in zip(raw_spans(doc["request"]), parsed.spans, strict=True):
        assert set(span.attributes) == {a["key"] for a in raw["attributes"]}
        assert [e["name"] for e in span.events] == [e["name"] for e in raw.get("events", [])]
        assert len(span.links) == len(raw.get("links", []))


@pytest.mark.parametrize("name", NAMES)
def test_bytes_text_and_reencoding_read_the_same(name: str) -> None:
    doc = load(name)
    compact = json.dumps(doc["request"], separators=(",", ":"), ensure_ascii=True).encode()
    pretty = json.dumps(doc["request"], indent=4, ensure_ascii=False)
    first = [reading(s) for s in parse_export(compact).spans]
    assert first == [reading(s) for s in parse_export(pretty).spans] == doc["expected"]


# --- One broken span among good ones -----------------------------------------

# (description, how to break a span, what the rejection must say)
Corruption = tuple[str, Callable[[dict[str, Any]], None], str]


def _set(key: str, value: Any) -> Callable[[dict[str, Any]], None]:
    def change(s: dict[str, Any]) -> None:
        s[key] = value

    return change


def _drop(key: str) -> Callable[[dict[str, Any]], None]:
    def change(s: dict[str, Any]) -> None:
        s.pop(key, None)

    return change


def _first_attribute(value: Any) -> Callable[[dict[str, Any]], None]:
    def change(s: dict[str, Any]) -> None:
        s["attributes"] = [{"key": "broken", "value": value}, *s["attributes"]]

    return change


def _event(event: Any) -> Callable[[dict[str, Any]], None]:
    def change(s: dict[str, Any]) -> None:
        s["events"] = [*s.get("events", []), event]

    return change


def _end_before_start(s: dict[str, Any]) -> None:
    s["endTimeUnixNano"] = str(int(s["startTimeUnixNano"]) - 1)


CORRUPTIONS: list[Corruption] = [
    ("short trace id", _set("traceId", "4bf92f35"), "traceId must be 32 hex digits"),
    ("base64 trace id", _set("traceId", "S/kvNXezTaajzpKdDg5HNg=="), "traceId must be 32 hex"),
    ("zero trace id", _set("traceId", "0" * 32), "traceId is all zeros"),
    ("missing span id", _drop("spanId"), "spanId must be 16 hex digits"),
    ("numeric span id", _set("spanId", 12345), "spanId must be 16 hex digits"),
    ("bad parent id", _set("parentSpanId", "xyz"), "parentSpanId must be 16 hex"),
    ("name not a string", _set("name", ["chat"]), "name must be a string"),
    ("missing start", _drop("startTimeUnixNano"), "startTimeUnixNano is missing"),
    ("start as a float", _set("startTimeUnixNano", 1.5e18), "must be an unsigned integer"),
    ("negative start", _set("startTimeUnixNano", "-1"), "must be an unsigned integer"),
    ("start past 2^64", _set("startTimeUnixNano", str(2**64)), "out of range"),
    ("end before start", _end_before_start, "endTimeUnixNano is before"),
    ("unknown kind number", _set("kind", 6), "kind is not a span kind"),
    ("unknown kind name", _set("kind", "SPAN_KIND_BATCH"), "kind is not a span kind"),
    ("boolean kind", _set("kind", True), "kind is not a span kind"),
    ("status not an object", _set("status", "ok"), "status must be an object"),
    ("unknown status code", _set("status", {"code": 3}), "status.code is not a status code"),
    ("status message not text", _set("status", {"message": 5}), "status.message must be"),
    ("attributes not a list", _set("attributes", {"a": 1}), "attributes must be a list"),
    ("attribute without a key", _set("attributes", [{"value": {}}]), "string key"),
    ("two value fields", _first_attribute({"stringValue": "a", "intValue": 1}), "one value field"),
    ("unknown value field", _first_attribute({"stringValues": "a"}), "unknown attribute value"),
    ("int as words", _first_attribute({"intValue": "twelve"}), "intValue must be an integer"),
    ("int past int64", _first_attribute({"intValue": str(2**63)}), "intValue is out of range"),
    ("double as text", _first_attribute({"doubleValue": "0.5"}), "doubleValue must be a number"),
    ("bytes not base64", _first_attribute({"bytesValue": "%%"}), "bytesValue is not base64"),
    ("bool as text", _first_attribute({"boolValue": "true"}), "boolValue must be a boolean"),
    ("array not an object", _first_attribute({"arrayValue": [1]}), "arrayValue must be an object"),
    (
        "nested too deep",
        _first_attribute(json.loads('{"arrayValue":{"values":[' * 10 + "{}" + "]}}" * 10)),
        "nested deeper",
    ),
    ("events not a list", _set("events", {"name": "x"}), "events must be a list"),
    ("event not an object", _event("gen_ai.choice"), "event must be an object"),
    ("event name a number", _event({"name": 7}), "event name must be a string"),
    ("event time as words", _event({"name": "e", "timeUnixNano": "now"}), "event timeUnixNano"),
    ("link with a bad id", _set("links", [{"traceId": "1" * 32, "spanId": "2"}]), "link spanId"),
    ("span not an object", lambda s: None, "span must be an object"),
]


def _cases() -> list[tuple[str, int, str]]:
    return [
        (name, index, label)
        for name in NAMES
        for index in range(len(load(name)["expected"]))
        for label, _, _ in CORRUPTIONS
    ]


@pytest.mark.parametrize(("name", "index", "label"), _cases())
def test_a_broken_span_is_rejected_alone_and_the_rest_read_the_same(
    name: str, index: int, label: str
) -> None:
    doc = load(name)
    _, change, reason = next(c for c in CORRUPTIONS if c[0] == label)
    request = copy.deepcopy(doc["request"])
    spans = raw_spans(request)
    if label == "span not an object":
        # Replace the span itself, in place, in its scope's list.
        for rs in request["resourceSpans"]:
            for ss in rs["scopeSpans"]:
                ss["spans"] = ["not a span" if s is spans[index] else s for s in ss["spans"]]
    else:
        change(spans[index])
    parsed = parse_export(json.dumps(request))
    assert [r.index for r in parsed.rejected] == [index]
    assert reason in parsed.rejected[0].reason
    kept = [e for i, e in enumerate(doc["expected"]) if i != index]
    assert [reading(s) for s in parsed.spans] == kept
    assert [s.index for s in parsed.spans] == [i for i in range(len(doc["expected"])) if i != index]


@pytest.mark.parametrize("name", NAMES)
def test_every_span_broken_rejects_every_span_and_raises_nothing(name: str) -> None:
    doc = load(name)
    request = copy.deepcopy(doc["request"])
    for i, s in enumerate(raw_spans(request)):
        CORRUPTIONS[i % (len(CORRUPTIONS) - 1)][1](s)  # not the whole-span replacement
    parsed = parse_export(json.dumps(request))
    assert parsed.spans == []
    assert parsed.rejected == [
        Rejected(i, parsed.rejected[i].reason) for i in range(len(doc["expected"]))
    ]


@pytest.mark.parametrize("name", NAMES)
def test_a_truncated_body_fails_whole(name: str) -> None:
    body = json.dumps(load(name)["request"]).encode()
    for cut in range(1, len(body), max(1, len(body) // 97)):
        with pytest.raises(OtlpError, match="not JSON"):
            parse_export(body[:cut])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: r.update(resourceSpans={"0": r["resourceSpans"][0]}), "must be a list"),
        (lambda r: r["resourceSpans"].append([]), "resourceSpans entry must be an object"),
        (lambda r: r["resourceSpans"][0].update(resource=[]), "resource must be an object"),
        (
            lambda r: r["resourceSpans"][0]["resource"].update(attributes=[{"key": 1}]),
            "resource attributes",
        ),
        (lambda r: r["resourceSpans"][0].update(scopeSpans={}), "scopeSpans must be a list"),
        (lambda r: r["resourceSpans"][0]["scopeSpans"].append(3), "scopeSpans entry"),
        (lambda r: r["resourceSpans"][0]["scopeSpans"][0].update(spans="x"), "spans must be"),
    ],
)
def test_a_broken_envelope_fails_whole(
    change: Callable[[dict[str, Any]], None], message: str
) -> None:
    for name in NAMES:
        request = copy.deepcopy(load(name)["request"])
        change(request)
        with pytest.raises(OtlpError, match=message):
            parse_export(json.dumps(request))


# --- Through the receiver -----------------------------------------------------


@pytest.fixture
async def client(sessions: sessionmaker[Session]) -> AsyncIterator[httpx2.AsyncClient]:
    settings = Settings.from_env({"EVALKIT_API_TOKENS": TOKEN, "EVALKIT_MAX_ACTIVE_RUNS": "0"})
    app = create_app(settings, sessions=sessions, claude=FakeAnthropic().client())
    app.state.services.traces.clock = lambda: NOW + 60
    transport = httpx2.ASGITransport(app=BodyLimit(app, 1 << 20), raise_app_exceptions=False)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://test") as c,
    ):
        yield c


HEADERS = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"}


@pytest.mark.anyio
@pytest.mark.parametrize("name", NAMES)
async def test_the_receiver_stores_each_fixture_once_with_its_reading(
    name: str, client: httpx2.AsyncClient, sessions: sessionmaker[Session]
) -> None:
    doc = load(name)
    body = json.dumps(doc["request"]).encode()
    for headers, content in [
        (HEADERS, body),
        ({**HEADERS, "Content-Encoding": "gzip"}, gzip.compress(body)),  # an exporter's retry
    ]:
        r = await client.post("/v1/traces", content=content, headers=headers)
        assert (r.status_code, r.json()) == (200, {})
    with sessions() as s:
        rows = {row.span_id: row for row in s.scalars(select(TraceSpan))}
    assert len(rows) == len(doc["expected"])
    for want in doc["expected"]:
        row = rows[want["span_id"]]
        assert (row.name, row.kind, row.status, row.service, row.scope, row.parent_span_id) == (
            want["name"],
            want["kind"],
            want["status"],
            want["service"],
            want["scope"],
            want["parent_span_id"],
        )
        g = want["genai"]
        if g is None:
            assert (row.operation, row.input_text, row.output_text, row.messages) == (
                None,
                None,
                None,
                None,
            )
            continue
        assert (row.operation, row.provider, row.request_model, row.response_model) == (
            g["operation"] or None,
            g["provider"] or None,
            g["request_model"] or None,
            g["response_model"] or None,
        )
        assert (row.input_tokens, row.output_tokens, row.finish_reasons) == (
            g["input_tokens"],
            g["output_tokens"],
            g["finish_reasons"] or None,
        )
        assert (row.input_text, row.output_text) == (g["input_text"], g["output_text"])
        messages = {
            "system": g["system"],
            "input": g["input_messages"],
            "output": g["output_messages"],
        }
        assert row.messages == (messages if any(messages.values()) else None)


@pytest.mark.anyio
async def test_the_receiver_reports_a_broken_span_by_its_index(
    client: httpx2.AsyncClient, sessions: sessionmaker[Session]
) -> None:
    doc = load("mixed-http-db-embeddings.json")
    request = copy.deepcopy(doc["request"])
    raw_spans(request)[2]["kind"] = 9  # the first span of the second resource
    r = await client.post("/v1/traces", content=json.dumps(request), headers=HEADERS)
    assert r.status_code == 200
    assert r.json() == {
        "partialSuccess": {"rejectedSpans": "1", "errorMessage": "span 2: kind is not a span kind"}
    }
    with sessions() as s:
        stored = sorted(s.scalars(select(TraceSpan.span_id)))
    assert stored == ["aaaaaaaaaaaaaaa1", "aaaaaaaaaaaaaaa2"]
