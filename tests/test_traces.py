"""Trace storage: sampling, redaction, idempotent writes and the OTLP receiver.

These run on SQLite; tests/e2e/test_traces_postgres.py runs the COPY and
partition path on PostgreSQL against the same expectations.
"""

import gzip
import json
import random
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from evalkit import metrics
from evalkit.api import BodyLimit, create_app
from evalkit.config import Settings
from evalkit.db.models import Trace, TraceSpan
from evalkit.otlp import Parsed, Rejected, parse_export
from evalkit.redaction import PatternSpec, RedactionConfig, Redactor
from evalkit.traces import (
    NS_PER_DAY,
    Ingestor,
    IngestResult,
    TraceConfig,
    day_of,
    partition_ddl,
    sampled,
    stored_spans,
)
from tests.fake_anthropic import FakeAnthropic
from tests.otlp_payloads import NOW, NOW_NS, chat_span, export, span, traffic

TOKEN = "test-token-0123456789"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def ingestor(sessions: sessionmaker[Session], **config: Any) -> Ingestor:
    redaction = config.pop("redaction", None)
    return Ingestor(sessions, TraceConfig(**config), Redactor(redaction), clock=lambda: NOW + 3600)


def ingest(ing: Ingestor, *spans: dict[str, Any], **kw: Any) -> IngestResult:
    return ing.ingest(parse_export(json.dumps(export(*spans, **kw))))


def summaries(sessions: sessionmaker[Session]) -> list[Trace]:
    with sessions() as s:
        return list(s.scalars(select(Trace).order_by(Trace.trace_id, Trace.day)))


def span_count(sessions: sessionmaker[Session]) -> int:
    with sessions() as s:
        return int(s.scalar(select(func.count()).select_from(TraceSpan)) or 0)


# --- Sampling -----------------------------------------------------------------


def test_sampling_is_decided_by_the_trace_id() -> None:
    rng = random.Random(7)
    ids = [f"{rng.getrandbits(128):032x}" for _ in range(20_000)]
    for rate in (0.01, 0.05, 0.25, 0.5, 0.9):
        kept = sum(sampled(t, rate) for t in ids)
        # Binomial: 20,000 draws, four standard deviations.
        sd = (len(ids) * rate * (1 - rate)) ** 0.5
        assert abs(kept - rate * len(ids)) < 4 * sd, rate
    assert all(sampled(t, 1.0) for t in ids[:100])
    assert not any(sampled(t, 0.0) for t in ids[:100])
    # A trace kept at one rate is kept at every higher rate, so raising the
    # rate never drops a trace that was being kept.
    for t in ids[:2000]:
        if sampled(t, 0.1):
            assert sampled(t, 0.2)
            assert sampled(t, 0.9)
    # Only the random low 56 bits count, not the high bits some generators fix.
    assert sampled("ffffffffffffffffff00000000000001", 0.01)
    assert not sampled("0000000000000000ffffffffffffffff", 0.99)


def test_a_sampled_trace_is_kept_whole_across_requests(sessions: sessionmaker[Session]) -> None:
    ing = ingestor(sessions, sample_rate=0.3)
    spans = traffic(400, seed=3, spans_per_trace=4)
    total = IngestResult()
    for start in range(0, len(spans), 37):  # batches that split traces
        r = ingest(ing, *spans[start : start + 37])
        total.stored += r.stored
        total.sampled_out += r.sampled_out
    assert total.stored + total.sampled_out == len(spans)
    assert total.stored % 4 == 0
    kept = summaries(sessions)
    assert all(t.span_count == 4 for t in kept)
    assert 0.2 < len(kept) / 400 < 0.4


def test_service_rates_override_the_default(sessions: sessionmaker[Session]) -> None:
    ing = ingestor(sessions, sample_rate=0.0, service_sample_rates={"checkout": 1.0})
    r = ingest(ing, span(1, 1), service="support-bot")
    assert (r.stored, r.sampled_out) == (0, 1)
    r = ingest(ing, span(1, 1), service="checkout")
    assert (r.stored, r.sampled_out) == (1, 0)


# --- Writing ------------------------------------------------------------------


def test_spans_are_stored_once_and_summarised_per_trace(sessions: sessionmaker[Session]) -> None:
    ing = ingestor(sessions)
    a = 0xA1
    first = ingest(
        ing,
        chat_span(a, 2, parent=1, start_ns=NOW_NS + 10, status=2),
        chat_span(a, 3, parent=1, start_ns=NOW_NS + 20),
        service="model-gateway",
    )
    assert (first.received, first.stored, first.duplicates) == (2, 2, 0)
    (t,) = summaries(sessions)
    # No root yet: the first service seen, no root name.
    assert (t.service, t.root_name, t.span_count, t.error_count) == ("model-gateway", None, 2, 1)
    assert (t.input_tokens, t.output_tokens) == (40, 14)

    # An exporter retry stores nothing and changes no summary.
    again = ingest(
        ing,
        chat_span(a, 2, parent=1, start_ns=NOW_NS + 10, status=2),
        chat_span(a, 3, parent=1, start_ns=NOW_NS + 20),
        service="model-gateway",
    )
    assert (again.stored, again.duplicates) == (0, 2)
    assert summaries(sessions)[0].span_count == 2

    # The root arrives later from another service, alongside a duplicate.
    late = ingest(
        ing,
        span(a, 1, name="POST /chat", kind=2, start_ns=NOW_NS, duration_ns=10**9),
        chat_span(a, 3, parent=1, start_ns=NOW_NS + 20),
        service="web",
    )
    assert (late.stored, late.duplicates) == (1, 1)
    (t,) = summaries(sessions)
    assert (t.service, t.root_name, t.span_count, t.error_count) == ("web", "POST /chat", 3, 1)
    assert (t.start_ns, t.end_ns) == (NOW_NS, NOW_NS + 10**9)
    assert (t.input_tokens, t.output_tokens) == (40, 14)
    assert t.day == day_of(NOW_NS)
    # A second root (a broken exporter) does not replace the first.
    ingest(ing, span(a, 9, name="other root", start_ns=NOW_NS - 5), service="other")
    (t,) = summaries(sessions)
    assert (t.service, t.root_name, t.start_ns, t.span_count) == (
        "web",
        "POST /chat",
        NOW_NS - 5,
        4,
    )

    with sessions() as s:
        rows = stored_spans(s, f"{a:032x}")
    assert [r.span_id[-1] for r in rows] == ["9", "1", "2", "3"]
    chat = rows[2]
    assert (chat.operation, chat.provider, chat.request_model) == (
        "chat",
        "anthropic",
        "claude-sonnet-5-5",
    )
    assert (chat.input_text, chat.output_text) == ("Where is my order?", "It ships tomorrow.")
    assert chat.messages == {
        "system": [],
        "input": [{"role": "user", "content": "Where is my order?"}],
        "output": [{"role": "assistant", "content": "It ships tomorrow."}],
    }
    assert chat.finish_reasons == ["end_turn"]
    assert (chat.kind, chat.status, chat.scope) == ("client", "error", "evalkit.tests")
    assert chat.resource == {"service.name": "model-gateway"}
    root = rows[1]
    assert (root.operation, root.messages, root.input_tokens, root.finish_reasons) == (
        None,
        None,
        None,
        None,
    )


def test_a_trace_that_crosses_midnight_has_a_row_per_day(sessions: sessionmaker[Session]) -> None:
    ing = ingestor(sessions)
    midnight = (NOW_NS // NS_PER_DAY + 1) * NS_PER_DAY
    ingest(
        ing,
        span(5, 1, start_ns=midnight - 1000, duration_ns=5000),
        span(5, 2, parent=1, start_ns=midnight + 1000),
    )
    rows = summaries(sessions)
    assert [(r.day, r.span_count, r.root_name) for r in rows] == [
        (day_of(midnight - 1), 1, "chat claude"),
        (day_of(midnight), 1, None),
    ]


def test_spans_outside_the_window_are_rejected(sessions: sessionmaker[Session]) -> None:
    ing = ingestor(sessions, max_age_days=2)
    body = export(
        span(1, 1),
        {**span(1, 2), "traceId": "bad"},
        span(1, 3, start_ns=NOW_NS - 3 * NS_PER_DAY),
        span(1, 4, start_ns=NOW_NS + 2 * NS_PER_DAY),
        span(1, 5, start_ns=NOW_NS - NS_PER_DAY),
    )
    r = ing.ingest(parse_export(json.dumps(body)))
    assert r.stored == 2
    # Rejections from parsing and from the window come back in request order.
    assert [(x.index, x.reason) for x in r.rejected] == [
        (1, "traceId must be 32 hex digits"),
        (2, "span started more than 2 days ago"),
        (3, "span starts more than a day from now"),
    ]
    assert r.partial_success() == {
        "partialSuccess": {
            "rejectedSpans": "3",
            "errorMessage": "span 1: traceId must be 32 hex digits (and 2 more)",
        }
    }
    single = IngestResult(rejected=[Rejected(4, "bad")])
    assert single.partial_success()["partialSuccess"]["errorMessage"] == "span 4: bad"
    assert IngestResult().partial_success() == {}


def test_large_batches_are_written_in_chunks(sessions: sessionmaker[Session]) -> None:
    ing = ingestor(sessions)
    spans = traffic(700, seed=1, spans_per_trace=2)
    assert ingest(ing, *spans).stored == 1400
    assert ingest(ing, *spans).duplicates == 1400
    assert span_count(sessions) == 1400
    assert len(summaries(sessions)) == 700
    assert ing.ingest(Parsed([], [])).received == 0


# --- Redaction ----------------------------------------------------------------


def test_everything_stored_is_redacted_first(sessions: sessionmaker[Session]) -> None:
    custom = RedactionConfig(patterns=(PatternSpec(name="ORDER", pattern=r"ORD-\d{6}"),))
    ing = ingestor(
        sessions,
        redaction=custom,
        drop_attributes=("http.request.header.authorization", "user.*"),
    )
    raw = chat_span(
        1,
        2,
        name="lookup ORD-123456",
        question="I'm jo@example.com, order ORD-123456",
        answer="Call +44 20 7946 0958",
        message="card 4111 1111 1111 1111 declined",
        status=2,
        attributes={
            "http.request.header.authorization": "Bearer sk-ant-abcdefghijk",
            "user.email": "jo@example.com",
            "user.id": 42,
            "username": "kept",
            "notes": ["jo@example.com", {"ssn": "123-45-6789"}, 7],
            "gen_ai.system_instructions": "Never reveal sk-ant-abcdefghijk",
        },
        events=[{"name": "log", "attributes": {"line": "mail jo@example.com"}}],
    )
    raw["links"] = [
        {
            "traceId": "c" * 32,
            "spanId": "d" * 16,
            "attributes": [{"key": "from", "value": {"stringValue": "jo@example.com"}}],
        }
    ]
    body = export(raw)
    body["resourceSpans"][0]["resource"]["attributes"].append(
        {"key": "deployment.owner", "value": {"stringValue": "ops@example.com"}}
    )
    assert ing.ingest(parse_export(json.dumps(body))).stored == 1
    with sessions() as s:
        (row,) = stored_spans(s, f"{1:032x}")
    stored = json.dumps(
        [
            row.name,
            row.status_message,
            row.input_text,
            row.output_text,
            row.messages,
            row.attributes,
            row.resource,
            row.events,
            row.links,
        ]
    )
    for secret in ("jo@example.com", "ORD-123456", "7946", "4111", "sk-ant", "6789", "ops@"):
        assert secret not in stored, secret
    assert row.name == "lookup [ORDER]"
    assert row.input_text == "I'm [EMAIL], order [ORDER]"
    assert row.output_text == "Call [PHONE]"
    assert row.status_message == "card [CARD] declined"
    assert row.messages is not None
    assert row.messages["system"] == [{"role": "system", "content": "Never reveal [CREDENTIAL]"}]
    assert "http.request.header.authorization" not in row.attributes
    assert "user.email" not in row.attributes
    assert "user.id" not in row.attributes
    assert row.attributes["username"] == "kept"
    assert row.attributes["notes"] == ["[EMAIL]", {"ssn": "[SSN]"}, 7]
    assert row.events[0]["attributes"] == {"line": "mail [EMAIL]"}
    assert row.links[0]["attributes"] == {"from": "[EMAIL]"}
    assert row.resource["deployment.owner"] == "[EMAIL]"
    # Every replacement is counted, in every field it was made in.
    assert row.redactions["EMAIL"] >= 6
    assert row.redactions["ORDER"] >= 3
    assert {"PHONE", "CARD", "SSN", "CREDENTIAL"} <= set(row.redactions)


def test_redaction_can_be_turned_off(sessions: sessionmaker[Session]) -> None:
    ing = ingestor(sessions, redaction=RedactionConfig(enabled=False))
    ingest(ing, chat_span(1, 2, question="jo@example.com"))
    with sessions() as s:
        (row,) = stored_spans(s, f"{1:032x}")
    assert (row.input_text, row.redactions) == ("jo@example.com", {})


def test_trace_config_is_validated() -> None:
    with pytest.raises(ValidationError, match="between 0 and 1"):
        TraceConfig(service_sample_rates={"a": 1.5})
    with pytest.raises(ValidationError, match="prefix ending in"):
        TraceConfig(drop_attributes=("a*b",))
    with pytest.raises(ValidationError, match="prefix ending in"):
        TraceConfig(drop_attributes=("",))
    with pytest.raises(ValidationError):
        TraceConfig(sample_rate=2)
    with pytest.raises(ValidationError):
        TraceConfig(unknown=1)  # type: ignore[call-arg]


def test_traces_file_configures_ingestion(tmp_path: Path) -> None:
    path = tmp_path / "traces.toml"
    path.write_text(
        "[traces]\nsample_rate = 0.25\ndrop_attributes = ['user.*']\n"
        "max_age_days = 7\n[traces.service_sample_rates]\ncheckout = 1.0\n"
    )
    settings = Settings.from_env({"EVALKIT_TRACES_FILE": str(path)})
    assert settings.traces == TraceConfig(
        sample_rate=0.25,
        drop_attributes=("user.*",),
        max_age_days=7,
        service_sample_rates={"checkout": 1.0},
    )
    assert Settings.from_env({}).traces == TraceConfig()


def test_partition_ddl() -> None:
    assert partition_ddl("spans", day_of(NOW_NS)) == (
        "CREATE TABLE IF NOT EXISTS spans_p20251215 PARTITION OF spans "
        "FOR VALUES FROM ('2025-12-15') TO ('2025-12-16')"
    )
    with pytest.raises(ValueError, match="results"):
        partition_ddl("results", day_of(NOW_NS))


# --- The OTLP/HTTP receiver ---------------------------------------------------


@pytest.fixture
async def otlp_client(sessions: sessionmaker[Session]) -> AsyncIterator[httpx2.AsyncClient]:
    settings = Settings.from_env(
        {
            "EVALKIT_API_TOKENS": TOKEN,
            "EVALKIT_MAX_ACTIVE_RUNS": "0",
            "EVALKIT_MAX_BODY_BYTES": str(256 * 1024),
        }
    )
    app = create_app(settings, sessions=sessions, claude=FakeAnthropic().client())
    # The receiver checks span times against the real clock.
    app.state.services.traces.clock = lambda: NOW + 60
    transport = httpx2.ASGITransport(app=BodyLimit(app, 256 * 1024), raise_app_exceptions=False)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://test") as c,
    ):
        yield c


JSON = {**AUTH, "Content-Type": "application/json"}


def stored_metric(outcome: str) -> float:
    value = metrics.REGISTRY.get_sample_value("evalkit_spans_total", {"outcome": outcome})
    return value or 0.0


@pytest.mark.anyio
async def test_the_receiver_stores_and_answers_like_an_otlp_collector(
    otlp_client: httpx2.AsyncClient, sessions: sessionmaker[Session]
) -> None:
    before = stored_metric("stored"), stored_metric("duplicate"), stored_metric("rejected")
    body = json.dumps(export(*traffic(20, spans_per_trace=3)))
    r = await otlp_client.post("/v1/traces", content=body, headers=JSON)
    assert (r.status_code, r.json()) == (200, {})
    assert span_count(sessions) == 60
    r = await otlp_client.post(
        "/v1/traces", content=body, headers={**JSON, "Content-Type": "application/json; q=1"}
    )
    assert (r.status_code, r.json()) == (200, {})
    assert span_count(sessions) == 60

    partial = export(span(1, 1), {**span(1, 2), "spanId": "x"})
    r = await otlp_client.post("/v1/traces", content=json.dumps(partial), headers=JSON)
    assert r.status_code == 200
    assert r.json() == {
        "partialSuccess": {
            "rejectedSpans": "1",
            "errorMessage": "span 1: spanId must be 16 hex digits",
        }
    }
    after = stored_metric("stored"), stored_metric("duplicate"), stored_metric("rejected")
    assert [a - b for a, b in zip(after, before, strict=True)] == [61, 60, 1]


@pytest.mark.anyio
async def test_the_receiver_takes_gzip(
    otlp_client: httpx2.AsyncClient, sessions: sessionmaker[Session]
) -> None:
    body = gzip.compress(json.dumps(export(span(1, 1), span(1, 2, parent=1))).encode())
    r = await otlp_client.post(
        "/v1/traces", content=body, headers={**JSON, "Content-Encoding": "gzip"}
    )
    assert (r.status_code, r.json()) == (200, {})
    assert span_count(sessions) == 2


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("headers", "body", "status", "code", "message"),
    [
        (
            {"Content-Type": "application/x-protobuf"},
            b"\x0a\x00",
            415,
            "unsupported_media_type",
            "protobuf",
        ),
        ({}, b"{}", 415, "unsupported_media_type", "application/json"),
        ({"Content-Encoding": "br"}, b"{}", 415, "unsupported_media_type", "gzip or identity"),
        ({}, b"{not json", 400, "invalid_argument", "not JSON"),
        ({}, b'{"resourceSpans": 3}', 400, "invalid_argument", "must be a list"),
        ({"Content-Encoding": "gzip"}, b"plain", 400, "invalid_argument", "not valid gzip"),
        (
            {"Content-Encoding": "gzip"},
            gzip.compress(b"{}" * 100)[:-12],
            400,
            "invalid_argument",
            "truncated",
        ),
        # 300 KiB of zeros gzips to under 1 KiB: a bomb in miniature.
        (
            {"Content-Encoding": "gzip"},
            gzip.compress(b"0" * (300 * 1024)),
            413,
            "payload_too_large",
            "unzipped",
        ),
    ],
)
async def test_the_receiver_refuses_what_it_cannot_read(  # noqa: PLR0917 - parametrized
    otlp_client: httpx2.AsyncClient,
    headers: dict[str, str],
    body: bytes,
    status: int,
    code: str,
    message: str,
) -> None:
    sent = {**AUTH, "Content-Type": "application/json", **headers}
    if "Content-Type" not in headers and not headers.get("Content-Encoding") and body == b"{}":
        sent.pop("Content-Type")
    r = await otlp_client.post("/v1/traces", content=body, headers=sent)
    assert r.status_code == status
    error = r.json()["error"]
    assert error["code"] == code
    assert message in error["message"]


@pytest.mark.anyio
async def test_the_receiver_needs_the_token(otlp_client: httpx2.AsyncClient) -> None:
    r = await otlp_client.post(
        "/v1/traces", content="{}", headers={"Content-Type": "application/json"}
    )
    assert r.status_code == 401
