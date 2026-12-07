"""Online evaluators: queueing at ingestion, claiming, scoring, budgets and lag.

These run on SQLite; tests/e2e/test_online_postgres.py runs the COPY path, the
SKIP LOCKED claims and concurrent budget reservations on PostgreSQL.
"""

from __future__ import annotations

import asyncio
import io
import json
import threading
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic import ValidationError
from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session, sessionmaker

from evalkit import metrics
from evalkit.cli import main
from evalkit.config import ConfigError, Settings
from evalkit.datasets import Message
from evalkit.db.models import OnlineBudget, OnlineScore, TraceSpan
from evalkit.errors import InvalidInputError
from evalkit.online import (
    _CALLS,
    MICROS,
    BudgetedProvider,
    BudgetExhaustedError,
    BudgetLedger,
    CallLog,
    OnlineConfig,
    OnlineEvaluator,
    OnlineScorer,
    Outcome,
    SpanFilter,
    case_for,
    claim,
    cost_bound,
    finish,
    input_bound,
    release,
    renew,
    sampled_for,
    status,
    to_micros,
)
from evalkit.otlp import parse_export
from evalkit.pricing import ModelPrice, PriceBook, PriceTable, TokenCounts
from evalkit.providers.base import Completion, ErrorKind, ProviderError
from evalkit.providers.registry import ProviderRegistry
from evalkit.redaction import Redactor
from evalkit.targets.base import Usage
from evalkit.traces import Ingestor, TraceConfig, sampled
from evalkit.worker import Worker
from tests.fake_anthropic import FakeAnthropic, json_reply, message
from tests.otlp_payloads import NOW, NOW_NS, chat_span, export, span, traffic

OPUS = PriceTable().require("claude-opus-5-5")
RUBRIC = "Is the answer helpful and polite?"


def evaluator(name: str = "helpful", **kw: Any) -> OnlineEvaluator:
    spec: dict[str, Any] = {
        "name": name,
        "sample_rate": 1.0,
        "daily_budget_usd": 10.0,
        "scorer": {"type": "judge", "rubric": RUBRIC, "max_tokens": 256},
        **kw,
    }
    return OnlineEvaluator.model_validate(spec)


def config(*evaluators: OnlineEvaluator, **kw: Any) -> OnlineConfig:
    return OnlineConfig(evaluators=evaluators or (evaluator(),), **kw)


class Clock:
    def __init__(self, t: float = NOW + 3600) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def ingest(
    sessions: sessionmaker[Session],
    evaluators: tuple[OnlineEvaluator, ...],
    *spans: dict[str, Any],
    **kw: Any,
) -> Any:
    ing = Ingestor(
        sessions,
        TraceConfig(**kw.pop("traces", {})),
        Redactor(),
        evaluators=evaluators,
        clock=lambda: NOW + 3600,
    )
    return ing.ingest(parse_export(json.dumps(export(*spans, **kw))))


def queued(sessions: sessionmaker[Session], **where: Any) -> list[OnlineScore]:
    with sessions() as s:
        q = select(OnlineScore).order_by(OnlineScore.trace_id, OnlineScore.span_id)
        for k, v in where.items():
            q = q.where(getattr(OnlineScore, k) == v)
        return list(s.scalars(q))


def verdict(score: int = 4, **kw: Any) -> httpx2.Response:
    return json_reply(message(json.dumps({"reasoning": "fine", "score": score}), **kw))


def scorer(
    sessions: sessionmaker[Session],
    fake: FakeAnthropic,
    cfg: OnlineConfig | None = None,
    clock: Callable[[], float] | None = None,
    owner: str = "worker-a",
) -> OnlineScorer:
    providers = ProviderRegistry({}, PriceBook(), claude=fake.client())
    return OnlineScorer(sessions, cfg or config(), providers, owner=owner, clock=clock or Clock())


# --- Configuration -------------------------------------------------------------


def test_config_validates_names_rates_budgets_and_patterns() -> None:
    with pytest.raises(ValidationError, match="unique"):
        OnlineConfig(evaluators=(evaluator("a"), evaluator("a")))
    with pytest.raises(ValidationError):
        evaluator("Bad Name")
    with pytest.raises(ValidationError):
        evaluator(sample_rate=1.5)
    with pytest.raises(ValidationError):
        evaluator(daily_budget_usd=-1)
    with pytest.raises(ValidationError, match="prefix ending"):
        SpanFilter(names=("a*b",))
    with pytest.raises(ValidationError):
        evaluator(scorer={"type": "nope"})
    with pytest.raises(ValidationError):
        OnlineEvaluator.model_validate(
            {"name": "x", "sample_rate": 0.1, "scorer": {"type": "exact"}}
        )  # a budget is required
    assert config().evaluator("helpful").sample_rate == 1.0
    with pytest.raises(KeyError):
        config().evaluator("other")


def test_settings_read_the_online_file(tmp_path: Path) -> None:
    path = tmp_path / "online.toml"
    path.write_text(
        """
[online]
batch_size = 16

[[online.evaluators]]
name = "helpful"
sample_rate = 0.05
daily_budget_usd = 2.5
filter = { services = ["support-bot"], operations = ["chat"], models = ["claude-*"] }
scorer = { type = "judge", rubric = "Helpful?", model = "claude-haiku-5-5" }
"""
    )
    settings = Settings.from_env({"EVALKIT_ONLINE_FILE": str(path)})
    (e,) = settings.online.evaluators
    assert (e.name, e.sample_rate, e.daily_budget_usd) == ("helpful", 0.05, 2.5)
    assert e.filter.models == ("claude-*",)
    assert settings.online.batch_size == 16
    path.write_text("[online]\nevaluators = [{ name = 'x' }]\n")
    with pytest.raises(ConfigError, match="online"):
        Settings.from_env({"EVALKIT_ONLINE_FILE": str(path)})


# --- Filters and sampling ------------------------------------------------------

ROW: dict[str, Any] = {
    "service": "support-bot",
    "name": "chat claude-sonnet-5-5",
    "operation": "chat",
    "request_model": "claude-sonnet-5-5",
    "response_model": "claude-sonnet-5-5-20261101",
    "status": "ok",
    "attributes": {"tier": "gold", "retries": 1, "beta": True},
    "output_text": "Hello",
}


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ({}, True),
        ({"services": ["support-bot", "other"]}, True),
        ({"services": ["other"]}, False),
        ({"names": ["chat *"]}, True),
        ({"names": ["chat"]}, False),
        ({"names": ["chat claude-sonnet-5-5"]}, True),
        ({"operations": ["embeddings"]}, False),
        ({"models": ["claude-sonnet-5-5-2026*"]}, True),  # the response model
        ({"models": ["claude-sonnet-5-5"]}, True),  # the request model
        ({"models": ["gpt-*"]}, False),
        ({"statuses": ["error"]}, False),
        ({"statuses": ["ok", "error"]}, True),
        ({"attributes": {"tier": "gold"}}, True),
        ({"attributes": {"tier": "silver"}}, False),
        ({"attributes": {"retries": 1}}, True),
        ({"attributes": {"beta": 1}}, False),  # True is not 1 here
        ({"attributes": {"retries": True}}, False),
        ({"attributes": {"missing": "x"}}, False),
    ],
)
def test_span_filters(spec: dict[str, Any], expected: bool) -> None:
    assert SpanFilter.model_validate(spec).matches(ROW) is expected


def test_filters_need_output_unless_told_otherwise() -> None:
    row = {**ROW, "output_text": None}
    assert not SpanFilter().matches(row)
    assert SpanFilter(require_output=False).matches(row)
    assert not SpanFilter(require_output=False, models=("x",)).matches(
        {**row, "request_model": None, "response_model": None}
    )


def test_sampling_is_per_trace_deterministic_and_independent() -> None:
    ids = [f"{i * 2654435761 % 2**128:032x}" for i in range(1, 20_001)]
    picked = [t for t in ids if sampled_for("helpful", t, 0.05)]
    assert 0.045 < len(picked) / len(ids) < 0.055
    assert picked == [t for t in ids if sampled_for("helpful", t, 0.05)]
    other = {t for t in ids if sampled_for("concise", t, 0.5)}
    both = len(other & set(picked)) / len(picked)
    assert 0.42 < both < 0.58  # independent choices, not nested ones
    assert all(sampled_for("x", t, 1.0) for t in ids[:10])
    assert not any(sampled_for("x", t, 0.0) for t in ids[:10])
    # A fraction of what ingestion kept, not a subset of its bits.
    kept = [t for t in ids if sampled(t, 0.1)]
    rate = sum(sampled_for("helpful", t, 0.5) for t in kept) / len(kept)
    assert 0.44 < rate < 0.56


# --- Queueing at ingestion -----------------------------------------------------


def test_new_matching_spans_are_queued_once_as_they_are_stored(
    sessions: sessionmaker[Session],
) -> None:
    evaluators = (evaluator(), evaluator("errors", filter={"statuses": ["error"]}))
    spans = traffic(30, spans_per_trace=3)
    result = ingest(sessions, evaluators, *spans)
    chat = [s for s in spans if s["name"] != "invoke_agent"]
    errors = [s for s in chat if s.get("status")]
    assert result.stored == len(spans)
    assert result.queued == len(chat) + len(errors)
    assert len(queued(sessions, evaluator="helpful")) == len(chat)
    assert {r.span_id for r in queued(sessions, evaluator="errors")} == {
        s["spanId"] for s in errors
    }
    row = queued(sessions)[0]
    assert (row.state, row.fence, row.attempts, row.value) == ("pending", 0, 0, None)
    # The exporter retries: nothing is stored or queued again.
    again = ingest(sessions, evaluators, *spans)
    assert (again.stored, again.queued) == (0, 0)
    assert len(queued(sessions)) == len(chat) + len(errors)


def test_only_sampled_traces_are_queued_and_none_by_default(
    sessions: sessionmaker[Session],
) -> None:
    spans = traffic(400, spans_per_trace=2, seed=3)
    assert ingest(sessions, (), *spans).queued == 0
    with sessions() as s:
        s.execute(delete(TraceSpan))
        s.commit()
    e = evaluator(sample_rate=0.25)
    result = ingest(sessions, (e,), *spans)
    rows = queued(sessions)
    expected = {s["traceId"] for s in spans if sampled_for("helpful", s["traceId"], 0.25)}
    assert {r.trace_id for r in rows} == expected
    assert result.queued == len(rows)
    assert 0.18 < len(expected) / 400 < 0.32


def test_spans_dropped_by_ingestion_sampling_are_never_queued(
    sessions: sessionmaker[Session],
) -> None:
    spans = traffic(200, spans_per_trace=2, seed=5)
    ingest(sessions, (evaluator(),), *spans, traces={"sample_rate": 0.2})
    with sessions() as s:
        stored = {t for (t,) in s.execute(select(TraceSpan.trace_id))}
    assert {r.trace_id for r in queued(sessions)} == stored


# --- Claims ----------------------------------------------------------------------


T0 = datetime(2025, 12, 15, 13, 0, tzinfo=UTC)
TTL = timedelta(seconds=60)


def seed_queue(sessions: sessionmaker[Session], traces: int = 10) -> None:
    ingest(sessions, (evaluator(),), *traffic(traces, spans_per_trace=2, seed=11))


def test_claims_are_disjoint_oldest_first_and_fenced(sessions: sessionmaker[Session]) -> None:
    seed_queue(sessions, 10)
    with sessions() as s:
        a = claim(s, "a", {"helpful"}, 4, ttl=TTL, now=T0)
        b = claim(s, "b", {"helpful"}, 100, ttl=TTL, now=T0)
        none = claim(s, "c", {"helpful"}, 10, ttl=TTL, now=T0)
        other = claim(s, "c", {"other"}, 10, ttl=TTL, now=T0 + TTL * 2)
        s.commit()
    assert (len(a), len(b), none, other) == (4, 6, [], [])
    assert not {t.key for t in a} & {t.key for t in b}
    assert all(t.fence == 1 and t.attempts == 1 for t in a + b)
    with sessions() as s:
        assert claim(s, "a", {"helpful"}, 0, ttl=TTL, now=T0) == []
        assert claim(s, "a", set(), 5, ttl=TTL, now=T0) == []
    # a stalls past its expiry; c takes its spans with a higher fence.
    with sessions() as s:
        assert renew(s, "b", b, ttl=TTL, now=T0 + TTL / 2) == 6
        taken = claim(s, "c", {"helpful"}, 100, ttl=TTL, now=T0 + TTL + timedelta(seconds=1))
        s.commit()
    assert {t.key for t in taken} == {t.key for t in a}
    assert all(t.fence == 2 and t.attempts == 2 for t in taken)
    late = Outcome("scored", 1.0, "late")
    with sessions() as s:
        assert not finish(s, "a", a[0], late, T0)
        assert renew(s, "a", a, ttl=TTL, now=T0) == 0
        assert finish(s, "c", taken[0], Outcome("scored", 0.5, "ok", 10, 2, 0.01), T0)
        assert not finish(s, "c", taken[0], late, T0)  # already final
        s.commit()
    (row,) = queued(sessions, span_id=taken[0].span_id)
    assert (row.state, row.value, row.detail, row.owner, row.cost_usd) == (
        "scored",
        0.5,
        "ok",
        None,
        0.01,
    )


def test_release_puts_spans_back_without_counting_the_attempt(
    sessions: sessionmaker[Session],
) -> None:
    seed_queue(sessions, 3)
    with sessions() as s:
        tasks = claim(s, "a", {"helpful"}, 10, ttl=TTL, now=T0)
        assert release(s, "b", tasks) == 0
        assert release(s, "a", tasks) == len(tasks)
        s.commit()
    rows = queued(sessions)
    assert {(r.state, r.attempts, r.owner) for r in rows} == {("pending", 0, None)}
    with sessions() as s:
        again = claim(s, "b", {"helpful"}, 10, ttl=TTL, now=T0)
    assert {t.fence for t in again} == {2}


# --- Budgets ---------------------------------------------------------------------


def test_micros_round_up() -> None:
    assert to_micros(0.0000011) == 2
    assert to_micros(0.1 + 0.2) == 300_000
    assert to_micros(1e-11) == 1  # a hundred-thousandth of a micro-dollar still counts
    assert to_micros(1e-13) == 0  # float noise does not
    assert to_micros(0) == 0


def test_the_ledger_never_reserves_past_the_limit(sessions: sessionmaker[Session]) -> None:
    clock = Clock()
    ledger = BudgetLedger(sessions, clock)
    day = ledger.reserve("e", 0.01, 4000)
    assert day == date(2025, 12, 15)
    assert ledger.reserve("e", 0.01, 4000) == day
    assert ledger.reserve("e", 0.01, 4000) is None  # 12,000 > 10,000
    ledger.settle("e", day, 4000, 1000)
    assert ledger.reserve("e", 0.01, 4000) == day  # 1,000 + 4,000 + 4,000
    spend = ledger.spend("e", 0.01)
    assert (spend.spent_micros, spend.reserved_micros, spend.calls, spend.refused) == (
        1000,
        8000,
        3,
        1,
    )
    assert ledger.reserve("free", 0.0, 0) == day  # a free call fits a zero budget
    assert ledger.reserve("free", 0.0, 1) is None
    # A new UTC day starts from nothing; the old reservation still settles on its day.
    clock.t += 86_400
    assert ledger.reserve("e", 0.01, 9000) == date(2025, 12, 16)
    ledger.settle("e", day, 4000, 4000)
    assert ledger.spend("e", 0.01, day).spent_micros == 5000
    assert ledger.spend("other", 1.0).calls == 0


def test_concurrent_reservations_share_the_budget_exactly(
    sessions: sessionmaker[Session],
) -> None:
    ledger = BudgetLedger(sessions, Clock())
    ledger.reserve("e", 0.05, 0)  # create the row first: SQLite has no row locks
    results: list[date | None] = []
    barrier = threading.Barrier(16)

    def take() -> None:
        barrier.wait()
        results.append(ledger.reserve("e", 0.05, 7000))

    threads = [threading.Thread(target=take) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(r is not None for r in results) == 7  # 7 x 7,000 <= 50,000 < 8 x 7,000
    assert ledger.spend("e", 0.05).reserved_micros == 49_000


def test_the_bound_covers_any_tokenisation_and_caching() -> None:
    assert input_bound("abc") == 3 + 16
    assert input_bound("héllo", "sys") == 6 + 16 + 3 + 16
    convo = [
        Message(role="user", content="hi"),
        Message(role="assistant", content="yo"),
        Message(role="user", content="ok?"),
    ]
    assert input_bound(convo) == 2 + 2 + 3 + 3 * 16
    schema = {"type": "object"}
    assert input_bound("a", schema=schema) == 1 + 16 + len(json.dumps(schema)) + 1024
    prices = PriceTable()
    bound = cost_bound(prices, "claude-opus-5-5", 1000, 100)
    for tokens in (
        TokenCounts(input_tokens=1000, output_tokens=100),
        TokenCounts(cache_read_tokens=1000, output_tokens=100),
        TokenCounts(cache_write_tokens=1000, output_tokens=100),
        TokenCounts(input_tokens=400, cache_write_tokens=300, cache_read_tokens=300),
    ):
        assert prices.cost("claude-opus-5-5", tokens) <= bound
    long = PriceTable(
        {
            "m": ModelPrice(
                input=1, output=2, long_context_threshold=500, long_input=3, long_output=6
            )
        }
    )
    assert cost_bound(long, "m", 1000, 10) >= long.cost("m", TokenCounts(1000, 10))
    with pytest.raises(InvalidInputError, match="unknown model"):
        cost_bound(prices, "nobody", 1, 1)


class Inner:
    """A provider double: answers, raises or blocks, and records each call."""

    name = "anthropic"

    def __init__(self, behaviour: Any = None) -> None:
        self.prices = PriceTable()
        self.behaviour = behaviour
        self.calls: list[dict[str, Any]] = []

    async def complete(self, **kw: Any) -> Completion:
        self.calls.append(kw)
        if isinstance(self.behaviour, BaseException):
            raise self.behaviour
        if self.behaviour == "block":
            await asyncio.Event().wait()
        return Completion("{}", "end_turn", Usage(100, 20, cost_usd=0.0008), kw["model"])

    async def embed(self, **kw: Any) -> Any:
        self.calls.append(kw)
        from evalkit.providers.base import Embeddings

        return Embeddings([[1.0]], Usage(5, cost_usd=0.000001), kw["model"])

    async def count_tokens(self, **kw: Any) -> int:
        return 7

    def price(self, model: str, tokens: TokenCounts, *, batch: bool = False) -> float:
        return 1.5

    def classify_error(self, exc: BaseException) -> ProviderError:
        return ProviderError("x", kind=ErrorKind.UNKNOWN, provider=self.name)

    async def aclose(self) -> None:
        raise AssertionError("the budgeted wrapper must not close the client")


def budgeted(
    sessions: sessionmaker[Session], inner: Inner, budget: float = 1.0
) -> tuple[BudgetedProvider, BudgetLedger]:
    ledger = BudgetLedger(sessions, Clock())
    return BudgetedProvider(inner, ledger, evaluator(daily_budget_usd=budget)), ledger


def test_a_call_is_reserved_then_settled_at_its_cost(sessions: sessionmaker[Session]) -> None:
    inner = Inner()
    provider, ledger = budgeted(sessions, inner)
    calls = CallLog()
    token = _CALLS.set(calls)
    try:
        answer = asyncio.run(
            provider.complete(model="claude-opus-5-5", prompt="hi", max_tokens=300)
        )
    finally:
        _CALLS.reset(token)
    assert answer.text == "{}"
    assert inner.calls[0]["fallbacks"] is False
    bound = to_micros(cost_bound(PriceTable(), "claude-opus-5-5", input_bound("hi"), 300))
    assert (calls.calls, calls.reserved_micros, calls.spent_micros) == (1, bound, 800)
    spend = ledger.spend("helpful", 1.0)
    assert (spend.spent_micros, spend.reserved_micros) == (800, 0)
    # Everything else passes straight through.
    assert asyncio.run(provider.count_tokens(model="m", prompt="p")) == 7
    assert provider.price("m", TokenCounts()) == 1.5
    assert provider.classify_error(ValueError()).kind is ErrorKind.UNKNOWN
    asyncio.run(provider.aclose())
    vectors = asyncio.run(provider.embed(model="claude-opus-5-5", texts=["a", "b"]))
    assert vectors.vectors == [[1.0]]
    assert ledger.spend("helpful", 1.0).spent_micros == 801


@pytest.mark.parametrize(
    ("error", "charged"),
    [
        (ProviderError("slow down", kind=ErrorKind.RATE_LIMITED, provider="a"), False),
        (ProviderError("busy", kind=ErrorKind.OVERLOADED, provider="a"), False),
        (ProviderError("bad", kind=ErrorKind.INVALID_REQUEST, provider="a"), False),
        (ProviderError("no route", kind=ErrorKind.CONNECTION, provider="a"), False),
        (ProviderError("late", kind=ErrorKind.TIMEOUT, provider="a"), True),
        (ProviderError("boom", kind=ErrorKind.SERVER, provider="a"), True),
        (RuntimeError("a bug"), True),
    ],
)
def test_failed_calls_are_refunded_only_when_nothing_was_billed(
    sessions: sessionmaker[Session], error: BaseException, charged: bool
) -> None:
    provider, ledger = budgeted(sessions, Inner(error))
    with pytest.raises(type(error)):
        asyncio.run(provider.complete(model="claude-opus-5-5", prompt="hi", max_tokens=300))
    spend = ledger.spend("helpful", 1.0)
    bound = to_micros(cost_bound(PriceTable(), "claude-opus-5-5", input_bound("hi"), 300))
    assert spend.reserved_micros == 0
    assert spend.spent_micros == (bound if charged else 0)


def test_a_cancelled_call_keeps_its_reservation(sessions: sessionmaker[Session]) -> None:
    provider, ledger = budgeted(sessions, Inner("block"))

    async def go() -> None:
        task = asyncio.create_task(
            provider.complete(model="claude-opus-5-5", prompt="hi", max_tokens=300)
        )
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.05)

    asyncio.run(go())
    spend = ledger.spend("helpful", 1.0)
    assert spend.reserved_micros == 0
    assert spend.spent_micros == to_micros(
        cost_bound(PriceTable(), "claude-opus-5-5", input_bound("hi"), 300)
    )


def test_a_refused_call_sends_nothing(sessions: sessionmaker[Session]) -> None:
    inner = Inner()
    provider, ledger = budgeted(sessions, inner, budget=0.001)
    calls = CallLog()
    token = _CALLS.set(calls)
    try:
        with pytest.raises(BudgetExhaustedError, match=r"\$0.001 for online evaluator helpful"):
            asyncio.run(provider.complete(model="claude-opus-5-5", prompt="hi", max_tokens=300))
    finally:
        _CALLS.reset(token)
    assert inner.calls == []
    assert calls.refused
    assert calls.calls == 0
    assert ledger.spend("helpful", 0.001).refused == 1


# --- Scoring -----------------------------------------------------------------------


def test_case_for_a_span_uses_its_text_then_its_messages() -> None:
    def row(**kw: Any) -> TraceSpan:
        base = {"trace_id": "t" * 32, "span_id": "s" * 16, "service": "svc", "name": "chat"}
        return TraceSpan(**{**base, **kw})

    c = case_for(row(input_text="q", response_model="m"))
    assert (c.id, c.input, c.metadata["model"]) == ("t" * 32 + "/" + "s" * 16, "q", "m")
    msgs = [{"role": "user", "content": "hello"}]
    assert case_for(row(messages={"input": msgs, "output": []})).input == msgs
    assert case_for(row(messages=None)).input == "chat"
    assert case_for(row(name="")).input == "(no input)"


def lag_count(name: str) -> float:
    found = metrics.REGISTRY.get_sample_value(
        "evalkit_online_lag_seconds_count", {"evaluator": name}
    )
    return found or 0.0


def test_a_worker_scores_the_queue_and_pays_for_it(sessions: sessionmaker[Session]) -> None:
    ingest(sessions, (evaluator(),), *traffic(6, spans_per_trace=2, seed=1))
    fake = FakeAnthropic()
    fake.default = lambda body: verdict(5 if "answer 0.0" in json.dumps(body) else 3)
    clock = Clock(NOW + 3600 + 42)
    online = scorer(sessions, fake, clock=clock)
    before = lag_count("helpful")
    assert asyncio.run(online.run_once()) == 6
    rows = queued(sessions)
    assert {r.state for r in rows} == {"scored"}
    assert sorted(r.value or 0.0 for r in rows) == [0.5] * 5 + [1.0]
    assert all(r.cost_usd == pytest.approx(0.0008) for r in rows)
    assert all(r.input_tokens == 100 and r.output_tokens == 20 for r in rows)
    assert lag_count("helpful") - before == 6
    # Each judge call carried the span's text and its answer, without fallbacks.
    assert len(fake.requests) == 6
    assert all("fallbacks" not in r for r in fake.requests)
    assert any("question 0.0" in json.dumps(r) for r in fake.requests)
    spend = online.ledger.spend("helpful", 10.0)
    assert (spend.spent_micros, spend.reserved_micros, spend.calls) == (4800, 0, 6)
    assert asyncio.run(online.run_once()) == 0
    with sessions() as session:
        (s,) = status(session, online.config, online.ledger, online.now())
    assert (s.pending, s.today, s.spent_usd, s.lag_sample) == (0, {"scored": 6}, 0.0048, 6)
    assert s.mean_today == pytest.approx((5 * 0.5 + 1.0) / 6)
    assert s.lag_p50_seconds == s.lag_p95_seconds == 42.0
    assert online.publish_backlog() == {}
    gauge = metrics.REGISTRY.get_sample_value("evalkit_online_backlog", {"evaluator": "helpful"})
    assert gauge == 0


def test_the_daily_budget_is_never_exceeded(sessions: sessionmaker[Session]) -> None:
    ingest(sessions, (evaluator(),), *traffic(40, spans_per_trace=2, seed=2))
    fake = FakeAnthropic()
    # Each answer costs far more than the fake's default, near the bound.
    fake.default = lambda body: verdict(usage={"input_tokens": 900, "output_tokens": 250})
    budget = 0.05
    cfg = config(evaluator(daily_budget_usd=budget), batch_size=7, concurrency=7)
    clock = Clock()
    online = scorer(sessions, fake, cfg, clock=clock)
    while asyncio.run(online.run_once()):
        pass
    rows = queued(sessions)
    spend = online.ledger.spend("helpful", budget)
    scored = [r for r in rows if r.state == "scored"]
    over = [r for r in rows if r.state == "over_budget"]
    assert len(scored) + len(over) == 40
    assert scored
    assert over
    assert len(fake.requests) == len(scored) == spend.calls
    assert spend.reserved_micros == 0
    assert spend.spent_micros <= budget * MICROS
    assert sum(r.cost_usd for r in rows) == pytest.approx(spend.spent_micros / MICROS)
    assert all("daily budget" in r.detail and r.value is None for r in over)
    refusals = metrics.REGISTRY.get_sample_value(
        "evalkit_online_budget_refusals_total", {"evaluator": "helpful"}
    )
    assert refusals
    assert refusals >= len(over)
    # Tomorrow there is money again.
    ingest(sessions, (evaluator(),), *traffic(2, spans_per_trace=2, seed=99))
    clock.t += 86_400
    assert asyncio.run(online.run_once()) == 2
    assert len(queued(sessions, state="scored")) == len(scored) + 2


def test_unscorable_missing_and_abandoned_spans(sessions: sessionmaker[Session]) -> None:
    ingest(sessions, (evaluator(),), *traffic(3, spans_per_trace=2, seed=4))
    rows = queued(sessions)
    with sessions() as s:
        # One span is gone (its day was dropped); one was claimed too often.
        s.execute(delete(TraceSpan).where(TraceSpan.span_id == rows[0].span_id))
        s.execute(
            update(OnlineScore).where(OnlineScore.span_id == rows[1].span_id).values(attempts=3)
        )
        s.commit()
    fake = FakeAnthropic(json_reply(message("not json")))
    online = scorer(sessions, fake)
    assert asyncio.run(online.run_once()) == 3
    by_span = {r.span_id: r for r in queued(sessions)}
    assert by_span[rows[0].span_id].state == "failed"
    assert by_span[rows[0].span_id].detail == "the span is no longer stored"
    assert by_span[rows[1].span_id].state == "failed"
    assert "no result after 3 claims" in by_span[rows[1].span_id].detail
    third = by_span[rows[2].span_id]
    assert (third.state, third.value) == ("unscorable", None)
    assert "does not match the schema" in third.detail


def test_a_scorer_that_raises_fails_the_span(sessions: sessionmaker[Session]) -> None:
    ingest(sessions, (evaluator(),), *traffic(1, spans_per_trace=2, seed=4))
    online = scorer(sessions, FakeAnthropic())

    class Broken:
        async def score(self, *_: Any) -> Any:
            raise ZeroDivisionError

    online.scorers["helpful"] = Broken()  # type: ignore[assignment]
    asyncio.run(online.run_once())
    (row,) = queued(sessions)
    assert (row.state, row.detail) == ("failed", "scorer raised ZeroDivisionError")


def test_a_score_for_a_span_taken_over_is_not_saved(sessions: sessionmaker[Session]) -> None:
    ingest(sessions, (evaluator(),), *traffic(1, spans_per_trace=2, seed=8))
    fake = FakeAnthropic()
    online = scorer(sessions, fake, owner="slow")

    def steal(body: dict[str, Any]) -> httpx2.Response:
        with sessions() as s:  # the claim expired and another worker took the span
            s.execute(update(OnlineScore).values(owner="fast", fence=OnlineScore.fence + 1))
            s.commit()
        return verdict(4)

    fake.default = steal
    before = metrics.REGISTRY.get_sample_value(
        "evalkit_online_scores_total", {"evaluator": "helpful", "outcome": "refused"}
    )
    asyncio.run(online.run_once())
    (row,) = queued(sessions)
    assert (row.state, row.owner, row.value) == ("claimed", "fast", None)
    after = metrics.REGISTRY.get_sample_value(
        "evalkit_online_scores_total", {"evaluator": "helpful", "outcome": "refused"}
    )
    assert after == (before or 0) + 1


def test_stopping_mid_batch_gives_the_spans_back(sessions: sessionmaker[Session]) -> None:
    ingest(sessions, (evaluator(),), *traffic(4, spans_per_trace=2, seed=6))
    started = threading.Event()

    def hang(body: dict[str, Any]) -> httpx2.Response:
        started.set()
        threading.Event().wait(0.3)
        return verdict(4)

    fake = FakeAnthropic()
    fake.default = hang
    online = scorer(sessions, fake, config(evaluator(), concurrency=1))

    async def go() -> None:
        task = asyncio.create_task(online.run_once())
        while not started.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    rows = queued(sessions)
    assert {(r.state, r.owner, r.attempts) for r in rows} <= {
        ("pending", None, 0),
        ("scored", None, 1),
    }
    assert any(r.state == "pending" for r in rows)
    # The interrupted call's reservation is charged, never left dangling.
    assert online.ledger.spend("helpful", 10.0).reserved_micros == 0


def test_the_heartbeat_keeps_long_claims(sessions: sessionmaker[Session]) -> None:
    ingest(sessions, (evaluator(),), *traffic(1, spans_per_trace=2, seed=6))
    clock = Clock()
    online = scorer(sessions, FakeAnthropic(), config(evaluator(), lease_seconds=3), clock=clock)
    (task,) = online._claim()
    online._held[task.key] = task
    clock.t += 2
    online._renew()
    (row,) = queued(sessions)
    assert row.expires_at is not None
    assert row.expires_at.replace(tzinfo=UTC) == datetime.fromtimestamp(clock.t + 3, UTC)
    online._held.clear()
    online._renew()  # nothing held: nothing to do


def test_a_worker_daemon_scores_online_alongside_runs(sessions: sessionmaker[Session]) -> None:
    from evalkit.runner import Runner

    ingest(sessions, (evaluator(),), *traffic(5, spans_per_trace=2, seed=12))
    fake = FakeAnthropic()
    fake.default = lambda body: verdict(4)
    online = scorer(sessions, fake, config(evaluator(), poll_seconds=0.05))
    runner = Runner(sessions, Settings(), claude=fake.client())
    worker = Worker(sessions, runner, slots=1, poll_seconds=0.05, drain_seconds=0, online=online)

    async def go() -> None:
        stop = asyncio.Event()
        serving = asyncio.create_task(worker.serve(stop))
        for _ in range(200):
            if len(queued(sessions, state="scored")) == 5:
                break
            await asyncio.sleep(0.02)
        stop.set()
        await serving

    asyncio.run(go())
    assert len(queued(sessions, state="scored")) == 5


def test_serve_keeps_going_after_a_database_error(
    sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    online = scorer(sessions, FakeAnthropic(), config(evaluator(), poll_seconds=0.05))
    calls = 0

    async def flaky() -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("database went away")
        return 0

    monkeypatch.setattr(online, "run_once", flaky)

    async def go() -> None:
        stop = asyncio.Event()
        serving = asyncio.create_task(online.serve(stop))
        while calls < 3:
            await asyncio.sleep(0.01)
        stop.set()
        await serving

    asyncio.run(go())
    assert calls >= 3


def test_no_evaluators_means_nothing_to_claim(sessions: sessionmaker[Session]) -> None:
    online = scorer(sessions, FakeAnthropic(), OnlineConfig())
    assert asyncio.run(online.run_once()) == 0


# --- Status and the CLI -------------------------------------------------------------


def test_status_reports_backlog_outcomes_spend_and_lag(sessions: sessionmaker[Session]) -> None:
    ingest(sessions, (evaluator(), evaluator("idle")), *traffic(4, spans_per_trace=2, seed=7))
    cfg = config(evaluator(), evaluator("idle"))
    ledger = BudgetLedger(sessions, Clock())
    with sessions() as s:
        (t1, t2) = claim(s, "a", {"helpful"}, 2, ttl=TTL, now=T0)
        finish(s, "a", t1, Outcome("scored", 1.0, cost_usd=0.002), T0 + timedelta(seconds=10))
        finish(s, "a", t2, Outcome("over_budget"), T0 + timedelta(seconds=30))
        s.commit()
    with sessions() as s:
        found = {x.evaluator: x for x in status(s, cfg, ledger, T0 + timedelta(minutes=5))}
    h = found["helpful"]
    assert h.pending == 2
    assert h.today == {"scored": 1, "over_budget": 1}
    assert h.mean_today == 1.0
    enqueued = datetime.fromtimestamp(NOW + 3600, UTC)
    assert h.oldest_pending_seconds == (T0 + timedelta(minutes=5) - enqueued).total_seconds()
    assert h.lag_sample == 2
    assert h.lag_p50_seconds == (T0 + timedelta(seconds=10) - enqueued).total_seconds()
    assert h.lag_p95_seconds == (T0 + timedelta(seconds=30) - enqueued).total_seconds()
    i = found["idle"]
    assert (i.pending, i.today, i.lag_p50_seconds) == (4, {}, None)
    assert i.record()["budget_usd"] == 10.0


def test_online_status_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = f"sqlite:///{tmp_path / 'cli.db'}"
    for var in ("ANTHROPIC_API_KEY", "EVALKIT_DATABASE_URL"):
        monkeypatch.delenv(var, raising=False)
    out = io.StringIO()
    assert main(["--database-url", db, "online", "status"], out=out) == 2
    path = tmp_path / "online.toml"
    path.write_text(
        "[online]\n[[online.evaluators]]\nname = 'helpful'\nsample_rate = 0.1\n"
        "daily_budget_usd = 3\nscorer = { type = 'regex', pattern = 'ship' }\n"
    )
    monkeypatch.setenv("EVALKIT_ONLINE_FILE", str(path))
    out = io.StringIO()
    assert main(["--database-url", db, "online", "status"], out=out) == 0
    text = out.getvalue()
    assert "helpful (sample 10.0%)" in text
    assert "queued    0, oldest -" in text
    assert "of $3; 0 calls refused" in text
    out = io.StringIO()
    assert main(["--database-url", db, "online", "status", "--json"], out=out) == 0
    (record,) = json.loads(out.getvalue())
    assert (record["evaluator"], record["pending"], record["budget_usd"]) == ("helpful", 0, 3.0)


def test_backlog_gauges_count_what_is_still_queued(sessions: sessionmaker[Session]) -> None:
    ingest(sessions, (evaluator(),), *traffic(3, spans_per_trace=2, seed=13))
    clock = Clock(NOW + 3600 + 90)
    online = scorer(sessions, FakeAnthropic(), clock=clock)
    assert online.publish_backlog() == {"helpful": (3, 90.0)}
    labels = {"evaluator": "helpful"}
    assert metrics.REGISTRY.get_sample_value("evalkit_online_backlog", labels) == 3
    oldest = metrics.REGISTRY.get_sample_value("evalkit_online_oldest_pending_seconds", labels)
    assert oldest == 90.0


def test_status_durations_read_naturally() -> None:
    from evalkit.cli import _seconds_text

    assert [_seconds_text(v) for v in (None, 5, 600, 10_800)] == ["-", "5.0s", "10.0m", "3.0h"]


def test_a_worker_with_a_judge_it_cannot_build_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "online.toml"
    path.write_text(
        "[online]\n[[online.evaluators]]\nname = 'helpful'\nsample_rate = 0.1\n"
        "daily_budget_usd = 3\nscorer = { type = 'judge', rubric = 'r', provider = 'nowhere' }\n"
    )
    monkeypatch.setenv("EVALKIT_ONLINE_FILE", str(path))
    db = f"sqlite:///{tmp_path / 'cli.db'}"
    assert main(["--database-url", db, "worker", "--runs", "1"], out=io.StringIO()) == 2


# --- Through the API ---------------------------------------------------------------


TOKEN = "test-token-0123456789"


@pytest.mark.anyio
async def test_the_receiver_queues_spans_for_online_evaluators(
    sessions: sessionmaker[Session], tmp_path: Path
) -> None:
    from evalkit.api import create_app

    path = tmp_path / "online.toml"
    path.write_text(
        "[online]\npoll_seconds = 0.05\n[[online.evaluators]]\nname = 'shipping'\n"
        "sample_rate = 1.0\ndaily_budget_usd = 1\n"
        "scorer = { type = 'regex', pattern = 'ships' }\n"
    )
    settings = Settings.from_env(
        {
            "EVALKIT_API_TOKENS": TOKEN,
            "EVALKIT_MAX_ACTIVE_RUNS": "1",
            "EVALKIT_WORKER_POLL_SECONDS": "0.05",
            "EVALKIT_ONLINE_FILE": str(path),
        }
    )
    app = create_app(settings, sessions=sessions, claude=FakeAnthropic().client())
    app.state.services.traces.clock = lambda: NOW + 60
    before = metrics.REGISTRY.get_sample_value("evalkit_online_queued_total") or 0
    transport = httpx2.ASGITransport(app=app)
    body = export(
        chat_span(1, 1, answer="It ships tomorrow."),
        chat_span(2, 2, answer="Sorry, no idea."),
        span(3, 3, name="invoke_agent"),
    )
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://test") as c,
    ):
        r = await c.post(
            "/v1/traces",
            content=json.dumps(body),
            headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"},
        )
        assert r.status_code == 200
        for _ in range(200):
            if len(queued(sessions, state="scored")) == 2:
                break
            await asyncio.sleep(0.02)
    after = metrics.REGISTRY.get_sample_value("evalkit_online_queued_total") or 0
    assert after - before == 2
    values = {r.trace_id[-1]: r.value for r in queued(sessions)}
    assert values == {"1": 1.0, "2": 0.0}
    with sessions() as s:
        assert s.scalar(select(func.count()).select_from(OnlineBudget)) == 0  # no model calls


def test_enqueue_is_noop_for_no_rows(sessions: sessionmaker[Session]) -> None:
    from evalkit.online import enqueue

    with sessions() as s:
        assert enqueue(s, []) == 0


def test_span_timestamps_in_rows_are_from_the_ingest_clock(
    sessions: sessionmaker[Session],
) -> None:
    ingest(sessions, (evaluator(),), chat_span(9, 9, start_ns=NOW_NS))
    (row,) = queued(sessions)
    assert row.enqueued_at.replace(tzinfo=UTC) == datetime.fromtimestamp(NOW + 3600, UTC)
