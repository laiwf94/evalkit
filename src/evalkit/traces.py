"""Storing production traces: sampling, redaction and batched writes.

``Ingestor.ingest`` takes the spans of one OTLP export request
(``evalkit.otlp``) and writes the ones it keeps:

1. **Window.** A span that started more than ``max_age_days`` ago, or more
   than a day in the future, is rejected. Each day of spans is a partition on
   PostgreSQL, so without this one request could create thousands of tables.
2. **Sampling** is decided per trace from the trace id, never at random: the
   low 56 bits of the id (the part W3C trace context level 2 requires to be
   random) are compared with the rate. Every span of a trace gets the same
   answer, whichever request carries it and whichever instance receives it,
   so traces are never stored half. ``service_sample_rates`` overrides the
   default rate for the service that sent the span.
3. **Redaction** runs before anything is written: every string the span
   carries (name, status message, attribute and event values, resource
   values, messages) goes through the same ``Redactor`` as run outputs, and
   attributes named in ``drop_attributes`` are removed. Ids, keys and
   numbers are kept.
4. **Writing** is idempotent: ``(day, trace_id, span_id)`` is the key and a
   span already stored is skipped, so an exporter's retry stores nothing new.
   The per-trace summary row in ``traces`` only counts spans that were new.

On PostgreSQL the rows go to a temporary staging table with one ``COPY``,
and one statement moves the new ones into ``spans`` and folds them into
``traces``. Day partitions are created on first use, under an advisory lock
so that concurrent instances do not race. SQLite gets the same result from a
multi-row ``INSERT ... ON CONFLICT DO NOTHING RETURNING``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any

import psycopg
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import case, func, select, text
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session, sessionmaker

from evalkit import audit
from evalkit.db.models import Trace, TraceSpan
from evalkit.db.scoped import project_of
from evalkit.online import OnlineEvaluator, SpanKey, enqueue, queue_rows
from evalkit.otlp import Parsed, Rejected, Span
from evalkit.redaction import Redactor

NS_PER_DAY = 86_400 * 10**9
EPOCH = date(1970, 1, 1)
FUTURE_NS = NS_PER_DAY  # clock skew allowed for spans that start in the future
_RANDOM_BITS = 56
_PARTITION_LOCK = 0x65766B74  # "evkt": the advisory lock key for partition DDL
_SQLITE_CHUNK = 500  # rows per statement, under SQLite's 32,766 bound variables

SPAN_COLUMNS = (
    "day",
    "trace_id",
    "span_id",
    "parent_span_id",
    "name",
    "kind",
    "service",
    "scope",
    "start_ns",
    "end_ns",
    "status",
    "status_message",
    "operation",
    "provider",
    "request_model",
    "response_model",
    "input_tokens",
    "output_tokens",
    "finish_reasons",
    "input_text",
    "output_text",
    "messages",
    "attributes",
    "resource",
    "events",
    "links",
    "redactions",
    "ingested_at",
)
_JSON_COLUMNS = frozenset(
    ("finish_reasons", "messages", "attributes", "resource", "events", "links", "redactions")
)


class TraceConfig(BaseModel):
    """The ``[traces]`` table of ``EVALKIT_TRACES_FILE``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_rate: float = Field(default=1.0, ge=0, le=1)
    service_sample_rates: dict[str, float] = Field(default_factory=dict, max_length=1_000)
    # Exact attribute keys, or prefixes ending in "*", removed before storage.
    drop_attributes: tuple[str, ...] = Field(default=(), max_length=256)
    max_age_days: int = Field(default=30, ge=1, le=3_650)

    @field_validator("service_sample_rates")
    @classmethod
    def _rates(cls, value: dict[str, float]) -> dict[str, float]:
        for service, rate in value.items():
            if not 0 <= rate <= 1:
                raise ValueError(f"sample rate for {service!r} must be between 0 and 1")
        return value

    @field_validator("drop_attributes")
    @classmethod
    def _keys(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for key in value:
            if not key or len(key) > 256 or "*" in key[:-1]:
                raise ValueError(f"{key!r}: a key, or a prefix ending in '*'")
        return value


def sampled(trace_id: str, rate: float) -> bool:
    """Whether a trace is kept at ``rate``; the same answer for every span of it."""
    if rate >= 1:
        return True
    if rate <= 0:
        return False
    return int(trace_id[-14:], 16) < rate * (1 << _RANDOM_BITS)


def day_of(ns: int) -> date:
    return EPOCH + timedelta(days=ns // NS_PER_DAY)


@dataclass
class IngestResult:
    received: int = 0
    stored: int = 0
    duplicates: int = 0
    sampled_out: int = 0
    queued: int = 0  # online evaluation rows queued for the new spans
    rejected: list[Rejected] = field(default_factory=list)

    def partial_success(self) -> dict[str, Any]:
        """The OTLP ``ExportTraceServiceResponse`` body. Sampled-out spans
        were accepted and are not rejections."""
        if not self.rejected:
            return {}
        first = self.rejected[0]
        more = f" (and {len(self.rejected) - 1} more)" if len(self.rejected) > 1 else ""
        return {
            "partialSuccess": {
                "rejectedSpans": str(len(self.rejected)),
                "errorMessage": f"span {first.index}: {first.reason}{more}",
            }
        }


class Ingestor:
    def __init__(
        self,
        sessions: sessionmaker[Session],
        config: TraceConfig | None = None,
        redactor: Redactor | None = None,
        *,
        evaluators: Sequence[OnlineEvaluator] = (),
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.sessions = sessions
        self.config = config or TraceConfig()
        self.redactor = redactor or Redactor()
        # Online evaluators: new spans they select are queued as they are stored.
        self.evaluators = tuple(evaluators)
        self.clock = clock
        self._partitions: set[date] = set()
        self._exact_drops = {k for k in self.config.drop_attributes if not k.endswith("*")}
        self._prefix_drops = tuple(k[:-1] for k in self.config.drop_attributes if k.endswith("*"))

    def ingest(self, parsed: Parsed) -> IngestResult:
        result = IngestResult(
            received=len(parsed.spans) + len(parsed.rejected), rejected=list(parsed.rejected)
        )
        now = self.clock()
        now_ns = int(now * 1e9)
        oldest = now_ns - self.config.max_age_days * NS_PER_DAY
        ingested_at = datetime.fromtimestamp(now, UTC)
        rows: list[dict[str, Any]] = []
        for span in parsed.spans:
            if span.start_ns < oldest:
                too_old = f"span started more than {self.config.max_age_days} days ago"
                result.rejected.append(Rejected(span.index, too_old))
                continue
            if span.start_ns > now_ns + FUTURE_NS:
                result.rejected.append(Rejected(span.index, "span starts more than a day from now"))
                continue
            rate = self.config.service_sample_rates.get(span.service, self.config.sample_rate)
            if not sampled(span.trace_id, rate):
                result.sampled_out += 1
                continue
            rows.append(self.row(span, ingested_at))
        # The span index of a rejection counts every span in the request, but
        # parse rejections and window rejections are found in different passes.
        result.rejected.sort(key=lambda r: r.index)
        if rows:
            result.stored, result.queued = self.write(rows)
        result.duplicates = len(rows) - result.stored
        return result

    def row(self, span: Span, ingested_at: datetime) -> dict[str, Any]:
        """The ``spans`` row for one kept span, redacted."""
        counts: dict[str, int] = {}
        redact = self._redact_into(counts)
        g = span.genai
        messages = None
        if g is not None and (g.system or g.input_messages or g.output_messages):
            messages = {
                "system": [_redact_message(m, redact) for m in g.system],
                "input": [_redact_message(m, redact) for m in g.input_messages],
                "output": [_redact_message(m, redact) for m in g.output_messages],
            }
        input_text = None if g is None or g.input_text is None else redact(g.input_text)
        output_text = None if g is None or g.output_text is None else redact(g.output_text)
        return {
            "day": day_of(span.start_ns),
            "trace_id": span.trace_id,
            "span_id": span.span_id,
            "parent_span_id": span.parent_span_id,
            "name": redact(span.name),
            "kind": span.kind,
            "service": span.service,
            "scope": span.scope,
            "start_ns": span.start_ns,
            "end_ns": span.end_ns,
            "status": span.status,
            "status_message": redact(span.status_message),
            "operation": (g.operation or None) if g else None,
            "provider": (g.provider or None) if g else None,
            "request_model": (g.request_model or None) if g else None,
            "response_model": (g.response_model or None) if g else None,
            "input_tokens": g.input_tokens if g else None,
            "output_tokens": g.output_tokens if g else None,
            "finish_reasons": g.finish_reasons if g and g.finish_reasons else None,
            "input_text": input_text,
            "output_text": output_text,
            "messages": messages,
            "attributes": self._clean(span.attributes, redact),
            "resource": self._clean(span.resource, redact),
            "events": [
                {**e, "attributes": self._clean(e["attributes"], redact)} for e in span.events
            ],
            "links": [
                {**k, "attributes": self._clean(k["attributes"], redact)} for k in span.links
            ],
            "redactions": counts,
            "ingested_at": ingested_at,
        }

    def _redact_into(self, counts: dict[str, int]) -> Callable[[str], str]:
        def redact(value: str) -> str:
            if not value:
                return value
            r = self.redactor.redact(value)
            for label, n in r.counts.items():
                counts[label] = counts.get(label, 0) + n
            return r.text

        return redact

    def _clean(self, attrs: dict[str, Any], redact: Callable[[str], str]) -> dict[str, Any]:
        return {
            key: _redact_value(value, redact)
            for key, value in attrs.items()
            if key not in self._exact_drops and not key.startswith(self._prefix_drops or ("\0",))
        }

    def write(self, rows: Sequence[dict[str, Any]]) -> tuple[int, int]:
        """Store ``rows``, and queue the new ones online evaluators select, in
        one transaction. Returns how many spans were new and how many
        evaluation rows were queued."""
        with self.sessions() as session:
            if session.get_bind().dialect.name == "postgresql":
                return self._write_postgres(session, rows)
            new = self._write_sqlite(session, rows)
            queued = self._enqueue(session, rows, new)
            session.commit()
            return len(new), queued

    def _enqueue(self, session: Session, rows: Sequence[dict[str, Any]], new: set[SpanKey]) -> int:
        if not self.evaluators or not new:
            return 0
        now = rows[0]["ingested_at"]
        return enqueue(session, queue_rows(self.evaluators, rows, new, now))

    # PostgreSQL ------------------------------------------------------------

    def _write_postgres(self, session: Session, rows: Sequence[dict[str, Any]]) -> tuple[int, int]:
        days = {row["day"] for row in rows}
        self.ensure_partitions(session, days)
        try:
            new = _copy_and_merge(session, rows)
        except psycopg.errors.CheckViolation:
            # A day's partition was dropped after this process created it
            # (retention, or another instance's operator): make it again.
            session.rollback()
            self._partitions.clear()
            self.ensure_partitions(session, days)
            new = _copy_and_merge(session, rows)
        queued = self._enqueue(session, rows, new)
        session.commit()
        return len(new), queued

    def ensure_partitions(self, session: Session, days: Iterable[date]) -> None:
        missing = sorted(set(days) - self._partitions)
        if not missing:
            return
        # Partition DDL in its own short transaction, serialised across
        # instances; IF NOT EXISTS makes the loser of a race a no-op.
        session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": _PARTITION_LOCK})
        for day in missing:
            for table in ("traces", "spans"):
                session.execute(text(partition_ddl(table, day)))
        session.commit()
        self._partitions.update(missing)

    # SQLite ----------------------------------------------------------------

    def _write_sqlite(self, session: Session, rows: Sequence[dict[str, Any]]) -> set[SpanKey]:
        new: list[Any] = []
        for start in range(0, len(rows), _SQLITE_CHUNK):
            stmt = (
                sqlite_insert(TraceSpan)
                .values(list(rows[start : start + _SQLITE_CHUNK]))
                .on_conflict_do_nothing()
                .returning(
                    TraceSpan.day,
                    TraceSpan.trace_id,
                    TraceSpan.span_id,
                    TraceSpan.parent_span_id,
                    TraceSpan.name,
                    TraceSpan.service,
                    TraceSpan.start_ns,
                    TraceSpan.end_ns,
                    TraceSpan.status,
                    TraceSpan.input_tokens,
                    TraceSpan.output_tokens,
                )
            )
            new.extend(session.execute(stmt).all())
        if not new:
            return set()
        summaries: dict[tuple[date, str], dict[str, Any]] = {}
        now = rows[0]["ingested_at"]
        for s in sorted(new, key=lambda s: (s.parent_span_id is not None, s.start_ns)):
            t = summaries.get((s.day, s.trace_id))
            if t is None:
                t = summaries[(s.day, s.trace_id)] = {
                    "day": s.day,
                    "trace_id": s.trace_id,
                    "service": s.service,
                    "root_name": s.name if s.parent_span_id is None else None,
                    "start_ns": s.start_ns,
                    "end_ns": s.end_ns,
                    "span_count": 0,
                    "error_count": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "created_at": now,
                    "updated_at": now,
                }
            t["start_ns"] = min(t["start_ns"], s.start_ns)
            t["end_ns"] = max(t["end_ns"], s.end_ns)
            t["span_count"] += 1
            t["error_count"] += s.status == "error"
            t["input_tokens"] += s.input_tokens or 0
            t["output_tokens"] += s.output_tokens or 0
        summary = sqlite_insert(Trace)
        ex = summary.excluded
        upsert = summary.on_conflict_do_update(
            index_elements=[Trace.project_id, Trace.day, Trace.trace_id],
            set_={
                "service": case(
                    (Trace.root_name.is_(None) & ex.root_name.is_not(None), ex.service),
                    else_=Trace.service,
                ),
                "root_name": func.coalesce(Trace.root_name, ex.root_name),
                "start_ns": func.min(Trace.start_ns, ex.start_ns),
                "end_ns": func.max(Trace.end_ns, ex.end_ns),
                "span_count": Trace.span_count + ex.span_count,
                "error_count": Trace.error_count + ex.error_count,
                "input_tokens": Trace.input_tokens + ex.input_tokens,
                "output_tokens": Trace.output_tokens + ex.output_tokens,
                "updated_at": ex.updated_at,
            },
        )
        session.execute(upsert, list(summaries.values()))
        return {(s.day, s.trace_id, s.span_id) for s in new}


def partition_ddl(table: str, day: date) -> str:
    if table not in ("traces", "spans"):
        raise ValueError(table)
    upper = day + timedelta(days=1)
    return (
        f"CREATE TABLE IF NOT EXISTS {table}_p{day:%Y%m%d} PARTITION OF {table} "
        f"FOR VALUES FROM ('{day.isoformat()}') TO ('{upper.isoformat()}')"
    )


_STAGE = "CREATE TEMP TABLE IF NOT EXISTS spans_stage (LIKE spans) ON COMMIT DELETE ROWS"
# The rows are written with the session's project, so the stage holds it too.
_COLUMN_LIST = ", ".join(("project_id", *SPAN_COLUMNS))
# Data-modifying CTEs always run, so "merged" folds the new spans into the
# summaries although the outer query only lists their keys. A span already stored
# is not RETURNed by the first insert and counts nowhere.
_MERGE = f"""
WITH new AS (
    INSERT INTO spans ({_COLUMN_LIST})
    SELECT {_COLUMN_LIST} FROM spans_stage
    ON CONFLICT DO NOTHING
    RETURNING project_id, day, trace_id, span_id, parent_span_id, name, service, start_ns,
              end_ns, status, input_tokens, output_tokens, ingested_at
), merged AS (
    INSERT INTO traces AS t (project_id, day, trace_id, service, root_name, start_ns, end_ns,
                             span_count, error_count, input_tokens, output_tokens, created_at,
                             updated_at)
    SELECT project_id, day, trace_id,
           coalesce(min(service) FILTER (WHERE parent_span_id IS NULL),
                    (array_agg(service ORDER BY start_ns))[1]),
           min(name) FILTER (WHERE parent_span_id IS NULL),
           min(start_ns), max(end_ns), count(*),
           count(*) FILTER (WHERE status = 'error'),
           coalesce(sum(input_tokens), 0), coalesce(sum(output_tokens), 0),
           max(ingested_at), max(ingested_at)
    FROM new GROUP BY project_id, day, trace_id
    ON CONFLICT (project_id, day, trace_id) DO UPDATE SET
        service = CASE WHEN t.root_name IS NULL AND excluded.root_name IS NOT NULL
                       THEN excluded.service ELSE t.service END,
        root_name = coalesce(t.root_name, excluded.root_name),
        start_ns = least(t.start_ns, excluded.start_ns),
        end_ns = greatest(t.end_ns, excluded.end_ns),
        span_count = t.span_count + excluded.span_count,
        error_count = t.error_count + excluded.error_count,
        input_tokens = t.input_tokens + excluded.input_tokens,
        output_tokens = t.output_tokens + excluded.output_tokens,
        updated_at = excluded.updated_at
)
SELECT day, trace_id, span_id FROM new
"""  # noqa: S608 - only constant column names are interpolated


def _copy_and_merge(session: Session, rows: Sequence[dict[str, Any]]) -> set[SpanKey]:
    # Raw SQL is not scoped by the session (``evalkit.db.scoped``): write its
    # project into every row here.
    project = project_of(session)
    raw = session.connection().connection.driver_connection
    if not isinstance(raw, psycopg.Connection):
        raise TypeError("trace ingestion on PostgreSQL needs the psycopg driver")
    with raw.cursor() as cur:
        cur.execute(_STAGE)
        with cur.copy(f"COPY spans_stage ({_COLUMN_LIST}) FROM STDIN") as copy:
            for row in rows:
                copy.write_row(
                    [project]
                    + [
                        json.dumps(row[c], ensure_ascii=False, separators=(",", ":"))
                        if c in _JSON_COLUMNS and row[c] is not None
                        else row[c]
                        for c in SPAN_COLUMNS
                    ]
                )
        cur.execute(_MERGE)
        new = {(day, trace_id, span_id) for day, trace_id, span_id in cur.fetchall()}
    # Raw SQL is not seen by the audit listeners either.
    audit.note(session, "spans", "insert", count=len(new))
    return new


def _redact_value(value: Any, redact: Callable[[str], str]) -> Any:
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, list):
        return [_redact_value(v, redact) for v in value]
    if isinstance(value, dict):
        return {k: _redact_value(v, redact) for k, v in value.items()}
    return value


def _redact_message(message: dict[str, str], redact: Callable[[str], str]) -> dict[str, str]:
    return {"role": message["role"], "content": redact(message["content"])}


def stored_spans(session: Session, trace_id: str) -> list[TraceSpan]:
    """A trace's stored spans in start order."""
    return list(
        session.scalars(
            select(TraceSpan)
            .where(TraceSpan.trace_id == trace_id)
            .order_by(TraceSpan.start_ns, TraceSpan.span_id)
        )
    )


__all__ = [
    "SPAN_COLUMNS",
    "IngestResult",
    "Ingestor",
    "TraceConfig",
    "day_of",
    "partition_ddl",
    "sampled",
    "stored_spans",
]
