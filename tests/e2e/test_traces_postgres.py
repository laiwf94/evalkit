"""Trace storage on PostgreSQL: day partitions, COPY through a staging table,
and the same stored rows as the SQLite path for the same requests."""

import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Engine, select, text
from sqlalchemy.orm import Session, sessionmaker

from evalkit.db import make_engine, make_session_factory, upgrade
from evalkit.db.models import Base, Trace, TraceSpan
from evalkit.otlp import parse_export
from evalkit.redaction import Redactor
from evalkit.traces import NS_PER_DAY, Ingestor, TraceConfig, day_of
from tests.otlp_payloads import NOW, NOW_NS, chat_span, export, span, traffic

pytestmark = pytest.mark.e2e


@pytest.fixture(scope="module")
def pg(postgres_url: str) -> Iterator[Engine]:
    engine = make_engine(postgres_url)
    yield engine
    engine.dispose()


def make(sessions: sessionmaker[Session], **config: Any) -> Ingestor:
    return Ingestor(sessions, TraceConfig(**config), Redactor(), clock=lambda: NOW + 3600)


def body(*spans: dict[str, Any], service: str = "support-bot") -> bytes:
    return json.dumps(export(*spans, service=service)).encode()


def forget(pg: Engine, trace_ids: set[str]) -> None:
    """Remove this test's traces, so it can run again on the same database."""
    with pg.begin() as conn:
        for table in ("spans", "traces"):
            conn.execute(
                text(f"DELETE FROM {table} WHERE trace_id = ANY(:ids)"),  # noqa: S608
                {"ids": sorted(trace_ids)},
            )


def hex_ids(*numbers: int) -> set[str]:
    return {f"{n:032x}" for n in numbers}


def snapshot(sessions: sessionmaker[Session], trace_ids: set[str]) -> tuple[list[Any], list[Any]]:
    """Every stored column except the ingestion times, for comparing backends."""
    with sessions() as s:
        spans = s.scalars(
            select(TraceSpan)
            .where(TraceSpan.trace_id.in_(trace_ids))
            .order_by(TraceSpan.trace_id, TraceSpan.span_id)
        ).all()
        traces = s.scalars(
            select(Trace).where(Trace.trace_id.in_(trace_ids)).order_by(Trace.trace_id, Trace.day)
        ).all()
    span_columns = [c.name for c in TraceSpan.__table__.columns if c.name != "ingested_at"]
    trace_columns = [
        c.name for c in Trace.__table__.columns if c.name not in ("created_at", "updated_at")
    ]
    span_rows = [{c: getattr(r, c) for c in span_columns} for r in spans]
    # PostgreSQL sums bigints as numeric; compare the values.
    trace_rows = [
        {c: int(getattr(r, c)) if c.endswith("tokens") else getattr(r, c) for c in trace_columns}
        for r in traces
    ]
    return span_rows, trace_rows


def test_schema_matches_the_models_apart_from_partitions(pg: Engine) -> None:
    def ours(obj: Any, name: str | None, type_: str, reflected: bool, compare_to: Any) -> bool:
        # Day partitions are made at run time and are not in the models.
        return not (type_ == "table" and reflected and name and "_p20" in name)

    with pg.connect() as conn:
        ctx = MigrationContext.configure(conn, opts={"compare_type": True, "include_object": ours})
        assert compare_metadata(ctx, Base.metadata) == []
        kinds: dict[str, str] = dict(
            conn.execute(
                text("SELECT relname, relkind FROM pg_class WHERE relname IN ('spans', 'traces')")
            ).all()
        )
    assert kinds == {"spans": "p", "traces": "p"}


def test_postgres_stores_what_sqlite_stores(pg: Engine, tmp_path: Path) -> None:
    lite = make_engine(f"sqlite:///{tmp_path / 'traces.db'}")
    try:
        upgrade(lite)
        check_equivalence(pg, lite)
    finally:
        lite.dispose()


def check_equivalence(pg: Engine, lite: Engine) -> None:
    backends = [make_session_factory(pg), make_session_factory(lite)]
    midnight = (NOW_NS // NS_PER_DAY + 1) * NS_PER_DAY
    spans = traffic(120, seed=11, spans_per_trace=4)
    extra = [
        # A trace across midnight, a late root, unicode, NUL and a lone surrogate.
        span(0xE1, 1, start_ns=midnight - 10, duration_ns=100),
        chat_span(0xE1, 2, parent=1, start_ns=midnight + 10, question="naïve \u0000 \ud800 ☃"),
        chat_span(0xE2, 2, parent=1, question="mail jo@example.com", status=2),
    ]
    root = span(0xE2, 1, name="POST /chat", kind=2, start_ns=NOW_NS - 1)
    forget(pg, {s["traceId"] for s in [*spans, *extra]})
    requests = [
        body(*spans[:200]),
        body(*spans[150:], *extra),  # overlaps the first request
        body(root, service="web"),
        body(*spans[:50]),  # a full retry
    ]
    results = []
    for sessions in backends:
        ing = make(sessions, sample_rate=0.8)
        results.append([ing.ingest(parse_export(b)) for b in requests])
    counts = [[(r.stored, r.duplicates, r.sampled_out) for r in rs] for rs in results]
    assert counts[0] == counts[1]
    assert sum(r.stored for r in results[0]) > 0
    assert sum(r.duplicates for r in results[0]) >= 50
    ids = {s["traceId"] for s in [*spans, *extra]}
    pg_rows, lite_rows = snapshot(backends[0], ids), snapshot(backends[1], ids)
    assert pg_rows == lite_rows
    assert any(r["day"] == day_of(midnight) for r in pg_rows[1])
    e2 = next(t for t in pg_rows[1] if t["trace_id"] == f"{0xE2:032x}")
    assert (e2["service"], e2["root_name"], e2["span_count"], e2["error_count"]) == (
        "web",
        "POST /chat",
        2,
        1,
    )


def test_each_day_gets_its_own_partitions(pg: Engine) -> None:
    forget(pg, hex_ids(0xD0, 0xD1))
    sessions = make_session_factory(pg)
    ing = make(sessions)
    days = [NOW_NS - k * NS_PER_DAY for k in (3, 4)]
    r = ing.ingest(parse_export(body(*(span(0xD0 + i, 1, start_ns=d) for i, d in enumerate(days)))))
    assert r.stored == 2
    with pg.connect() as conn:
        children = {
            row[0]
            for row in conn.execute(
                text(
                    "SELECT c.relname FROM pg_inherits i JOIN pg_class c ON c.oid = i.inhrelid "
                    "JOIN pg_class p ON p.oid = i.inhparent WHERE p.relname IN ('spans', 'traces')"
                )
            )
        }
        where = conn.execute(
            text("SELECT tableoid::regclass::text FROM spans WHERE trace_id = :t"),
            {"t": f"{0xD0:032x}"},
        ).scalar_one()
    for d in days:
        stamp = f"{day_of(d):%Y%m%d}"
        assert {f"spans_p{stamp}", f"traces_p{stamp}"} <= children
    assert where == f"spans_p{day_of(days[0]):%Y%m%d}"


def test_a_dropped_partition_is_made_again(pg: Engine) -> None:
    forget(pg, hex_ids(0xF1))
    sessions = make_session_factory(pg)
    ing = make(sessions)
    start = NOW_NS - 20 * NS_PER_DAY
    assert ing.ingest(parse_export(body(span(0xF1, 1, start_ns=start)))).stored == 1
    stamp = f"{day_of(start):%Y%m%d}"
    with pg.begin() as conn:  # what a retention job does
        conn.execute(text(f"DROP TABLE spans_p{stamp}"))
        conn.execute(text(f"DROP TABLE traces_p{stamp}"))
    # This process still believes the partitions exist; the insert finds out.
    r = ing.ingest(parse_export(body(span(0xF1, 1, start_ns=start), span(0xF1, 2, start_ns=start))))
    assert (r.stored, r.duplicates) == (2, 0)
    with sessions() as s:
        (t,) = s.scalars(select(Trace).where(Trace.trace_id == f"{0xF1:032x}")).all()
    assert t.span_count == 2


def test_concurrent_instances_store_each_span_once(pg: Engine) -> None:
    spans = traffic(300, seed=23, spans_per_trace=3, start_ns=NOW_NS - 2 * NS_PER_DAY)
    # Eight instances, each sent an overlapping window, so every span arrives
    # at two of them at about the same time; a day partition is new to all.
    windows = [spans[i * 100 : i * 100 + 225] for i in range(8)]
    forget(pg, {s["traceId"] for s in spans})
    results: list[Any] = []
    errors: list[BaseException] = []
    gate = threading.Barrier(len(windows))

    def instance(window: list[dict[str, Any]]) -> None:
        try:
            engine = make_engine(str(pg.url.render_as_string(hide_password=False)))
            ing = make(make_session_factory(engine))
            parsed = parse_export(body(*window))
            gate.wait()
            results.append(ing.ingest(parsed))
            engine.dispose()
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=instance, args=(w,)) for w in windows]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    sent = sum(len(w) for w in windows)
    unique = {s["spanId"] for w in windows for s in w}
    assert sum(r.stored for r in results) == len(unique)
    assert sum(r.duplicates for r in results) == sent - len(unique)
    ids = {s["traceId"] for w in windows for s in w}
    with make_session_factory(pg)() as s:
        traces = s.scalars(select(Trace).where(Trace.trace_id.in_(ids))).all()
    assert len(traces) == len(ids)
    assert sum(t.span_count for t in traces) == len(unique)
    assert all(t.root_name == "invoke_agent" for t in traces)
