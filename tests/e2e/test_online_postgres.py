"""Online evaluation on PostgreSQL: spans queued in the COPY transaction, SKIP
LOCKED claims by concurrent workers, and budget reservations racing on one row."""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import Engine, delete, select
from sqlalchemy.orm import Session, sessionmaker

from evalkit.db import make_engine, make_session_factory
from evalkit.db.models import OnlineBudget, OnlineScore, TraceSpan
from evalkit.online import (
    MICROS,
    BudgetedProvider,
    BudgetLedger,
    OnlineConfig,
    OnlineEvaluator,
    OnlineScorer,
    Task,
    claim,
    utc_day,
)
from evalkit.otlp import parse_export
from evalkit.pricing import PriceBook
from evalkit.providers.registry import ProviderRegistry
from evalkit.redaction import Redactor
from evalkit.traces import Ingestor, TraceConfig
from tests import budget_calls as races
from tests.fake_anthropic import FakeAnthropic, json_reply, message
from tests.otlp_payloads import NOW, export, traffic

pytestmark = pytest.mark.e2e


@pytest.fixture(scope="module")
def pg(postgres_url: str) -> Iterator[Engine]:
    engine = make_engine(postgres_url)
    yield engine
    engine.dispose()


@pytest.fixture
def sessions(pg: Engine) -> sessionmaker[Session]:
    return make_session_factory(pg)


def evaluator(name: str, **kw: Any) -> OnlineEvaluator:
    spec = {
        "name": name,
        "sample_rate": 1.0,
        "daily_budget_usd": 10.0,
        "scorer": {"type": "judge", "rubric": "Helpful?", "max_tokens": 256},
        **kw,
    }
    return OnlineEvaluator.model_validate(spec)


def unique(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def forget(sessions: sessionmaker[Session], names: list[str], spans: list[dict[str, Any]]) -> None:
    with sessions() as s:
        s.execute(delete(OnlineScore).where(OnlineScore.evaluator.in_(names)))
        s.execute(delete(OnlineBudget).where(OnlineBudget.evaluator.in_(names)))
        s.execute(delete(TraceSpan).where(TraceSpan.trace_id.in_({x["traceId"] for x in spans})))
        s.commit()


def ingestor(sessions: sessionmaker[Session], *evaluators: OnlineEvaluator) -> Ingestor:
    return Ingestor(
        sessions, TraceConfig(), Redactor(), evaluators=evaluators, clock=lambda: NOW + 3600
    )


def rows(sessions: sessionmaker[Session], name: str) -> list[OnlineScore]:
    with sessions() as s:
        return list(
            s.scalars(
                select(OnlineScore)
                .where(OnlineScore.evaluator == name)
                .order_by(OnlineScore.trace_id, OnlineScore.span_id)
            )
        )


def test_spans_are_queued_in_the_copy_transaction_once(
    sessions: sessionmaker[Session], tmp_path: Any
) -> None:
    name, errors = unique("pg_queue"), unique("pg_errors")
    evaluators = (evaluator(name), evaluator(errors, filter={"statuses": ["error"]}))
    spans = traffic(60, spans_per_trace=3, seed=101)
    body = json.dumps(export(*spans)).encode()
    try:
        first = ingestor(sessions, *evaluators).ingest(parse_export(body))
        chat = [s for s in spans if s["name"] != "invoke_agent"]
        failing = [s for s in chat if s.get("status")]
        assert first.queued == len(chat) + len(failing)
        assert {r.span_id for r in rows(sessions, name)} == {s["spanId"] for s in chat}
        assert {r.span_id for r in rows(sessions, errors)} == {s["spanId"] for s in failing}
        # Retried by the exporter, and sent to four instances at once.
        results: list[Any] = []

        def send() -> None:
            results.append(ingestor(sessions, *evaluators).ingest(parse_export(body)))

        threads = [threading.Thread(target=send) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert [r.queued for r in results] == [0, 0, 0, 0]
        assert len(rows(sessions, name)) == len(chat)
        # The same request on SQLite queues the same rows.
        from evalkit.db import upgrade

        lite = make_engine(f"sqlite:///{tmp_path / 'lite.db'}")
        upgrade(lite)
        lite_sessions = make_session_factory(lite)
        ingestor(lite_sessions, *evaluators).ingest(parse_export(body))
        keys = [(r.evaluator, r.day, r.trace_id, r.span_id, r.state) for r in rows(sessions, name)]
        lite_keys = [
            (r.evaluator, r.day, r.trace_id, r.span_id, r.state) for r in rows(lite_sessions, name)
        ]
        assert keys == lite_keys
        lite.dispose()
    finally:
        forget(sessions, [name, errors], spans)


def test_concurrent_workers_claim_disjoint_batches(sessions: sessionmaker[Session]) -> None:
    name = unique("pg_claims")
    spans = traffic(150, spans_per_trace=3, seed=202)
    try:
        ingestor(sessions, evaluator(name)).ingest(parse_export(json.dumps(export(*spans))))
        total = len(rows(sessions, name))
        assert total == 300
        now = datetime(2025, 12, 15, 13, tzinfo=UTC)
        claimed: dict[str, list[Task]] = {}
        barrier = threading.Barrier(8)

        def worker(owner: str) -> None:
            mine: list[Task] = []
            barrier.wait()
            while True:
                with sessions() as s:
                    batch = claim(s, owner, {name}, 7, ttl=timedelta(minutes=5), now=now)
                    s.commit()
                if not batch:
                    break
                mine.extend(batch)
            claimed[owner] = mine

        threads = [threading.Thread(target=worker, args=(f"w{i}",)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        keys = [t.key for batch in claimed.values() for t in batch]
        assert len(keys) == len(set(keys)) == total
        assert sum(1 for batch in claimed.values() if batch) > 1
        owners = {r.span_id: r.owner for r in rows(sessions, name)}
        for owner, batch in claimed.items():
            assert all(owners[t.span_id] == owner for t in batch)
    finally:
        forget(sessions, [name], spans)


def test_concurrent_reservations_never_overdraw(sessions: sessionmaker[Session]) -> None:
    name = unique("pg_budget")
    ledger = BudgetLedger(sessions, lambda: NOW + 3600)
    results: list[date | None] = []
    barrier = threading.Barrier(32)

    def take() -> None:
        barrier.wait()  # the row does not exist yet: every thread races to create it
        results.append(ledger.reserve(name, 0.1, 9_000))

    try:
        threads = [threading.Thread(target=take) for _ in range(32)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert sum(r is not None for r in results) == 11  # 11 x 9,000 <= 100,000
        spend = ledger.spend(name, 0.1)
        assert (spend.reserved_micros, spend.calls, spend.refused) == (99_000, 11, 21)
    finally:
        forget(sessions, [name], [])


def test_four_workers_scoring_at_once_stay_within_the_budget(
    sessions: sessionmaker[Session],
) -> None:
    name = unique("pg_scoring")
    budget = 0.06
    spans = traffic(60, spans_per_trace=2, seed=303)
    e = evaluator(name, daily_budget_usd=budget)
    cfg = OnlineConfig(evaluators=(e,), batch_size=5, concurrency=5)
    fake = FakeAnthropic()

    def reply(body: dict[str, Any]) -> Any:
        return json_reply(
            message(
                json.dumps({"reasoning": "ok", "score": 4}),
                usage={"input_tokens": 900, "output_tokens": 250},
            )
        )

    fake.default = reply
    try:
        ingestor(sessions, e).ingest(parse_export(json.dumps(export(*spans))))
        scorers = [
            OnlineScorer(
                sessions,
                cfg,
                ProviderRegistry({}, PriceBook(), claude=fake.client()),
                owner=f"w{i}",
                clock=lambda: NOW + 3600,
            )
            for i in range(4)
        ]

        async def drain(online: OnlineScorer) -> None:
            while await online.run_once():
                pass

        async def all_of_them() -> None:
            await asyncio.gather(*(drain(o) for o in scorers))

        asyncio.run(all_of_them())
        found = rows(sessions, name)
        spend = BudgetLedger(sessions, lambda: NOW + 3600).spend(name, budget)
        assert {r.state for r in found} == {"scored", "over_budget"}
        scored = [r for r in found if r.state == "scored"]
        assert len(fake.requests) == len(scored) == spend.calls
        assert spend.reserved_micros == 0
        assert spend.spent_micros <= budget * MICROS
        assert sum(r.cost_usd for r in found) == pytest.approx(spend.spent_micros / MICROS)
    finally:
        forget(sessions, [name], spans)


def test_workers_with_mixed_outcomes_spend_exactly_what_they_cost(
    sessions: sessionmaker[Session],
) -> None:
    """Four workers, each with its own event loop and provider, share one
    evaluator's budget on PostgreSQL row locks; a sampler reads the row
    throughout. The SQLite version is in tests/test_budget_races.py."""
    name = unique("pg_mixed")
    budget = 0.004

    def clock() -> float:
        return NOW + 3600

    ledger = BudgetLedger(sessions, clock)
    texts = races.prompts(120)
    shares = [texts[i::4] for i in range(4)]
    outcomes: dict[str, str] = {}
    sent: list[str] = []
    barrier = threading.Barrier(4)

    def worker(share: list[str]) -> None:
        async def run() -> dict[str, str]:
            inner = races.Mixed()
            provider = BudgetedProvider(inner, ledger, races.evaluator(name, budget))
            barrier.wait()
            got = await races.call_all(provider, inner, share)
            sent.extend(inner.sent)
            return got

        outcomes.update(asyncio.run(run()))

    try:
        day = utc_day(clock())
        with races.Sampler(ledger, name, budget, day) as sampler:
            threads = [threading.Thread(target=worker, args=(s,)) for s in shares]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        spend = ledger.spend(name, budget, day)
        admitted = [t for t in texts if outcomes[t] != "refused"]
        assert sorted(sent) == sorted(admitted)
        assert 0 < len(admitted) < len(texts)
        assert spend.reserved_micros == 0
        assert spend.spent_micros == sum(races.expected_spend(t) for t in admitted)
        assert (spend.calls, spend.refused) == (len(admitted), len(texts) - len(admitted))
        assert spend.spent_micros <= spend.limit_micros
        assert sampler.reads > 0
        assert sampler.peak <= spend.limit_micros
    finally:
        forget(sessions, [name], [])
