"""Online evaluators' daily budgets under interleavings and races.

A model-based Hypothesis test drives ``BudgetLedger`` through random
sequences of reservations, settlements (refunds, partial costs, overruns) and
clock moves across UTC midnight, and checks every row against a plain Python
model after each step. Then many concurrent judge calls with mixed outcomes
(answered, billed failures, unbilled failures, cancellations, bugs) go
through ``BudgetedProvider`` at once, while a sampler watches the row, to
check that the budget is never overdrawn at any moment, that nothing stays
reserved afterwards, and that what was spent is exactly what the outcomes
say. The PostgreSQL version of the concurrent test is in
``tests/e2e/test_online_postgres.py``.
"""

from __future__ import annotations

import asyncio
import atexit
import math
import shutil
import tempfile
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    Bundle,
    RuleBasedStateMachine,
    consumes,
    initialize,
    invariant,
    rule,
)
from sqlalchemy.orm import Session, sessionmaker

from evalkit.db import make_engine, make_session_factory, upgrade
from evalkit.online import (
    MICROS,
    BudgetedProvider,
    BudgetExhaustedError,
    BudgetLedger,
    utc_day,
)
from evalkit.providers.base import Completion
from evalkit.targets.base import Usage
from tests.budget_calls import (
    MAX_TOKENS,
    MODEL,
    Mixed,
    Sampler,
    answered_cost,
    bound_for,
    call_all,
    evaluator,
    expected_spend,
    prompts,
)
from tests.otlp_payloads import NOW

MIDNIGHT = 1_765_843_200.0  # Tue 16 Dec 2025 00:00:00 UTC
LIMITS = {"a": 0.01, "b": 0.0123}  # 10,000 and 12,300 micro-dollars


class Clock:
    def __init__(self, t: float) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


# --- The ledger against a model -------------------------------------------------

_shared: dict[str, sessionmaker[Session]] = {}


def shared_sessions() -> sessionmaker[Session]:
    """One SQLite database for every example (each uses its own evaluator
    names), since building the schema per example would dominate the run."""
    if "sessions" not in _shared:
        directory = Path(tempfile.mkdtemp(prefix="evalkit-budget-"))
        engine = make_engine(f"sqlite:///{directory / 'ledger.db'}")
        upgrade(engine)

        def remove() -> None:
            engine.dispose()
            shutil.rmtree(directory, ignore_errors=True)

        atexit.register(remove)
        _shared["sessions"] = make_session_factory(engine)
    return _shared["sessions"]


@dataclass
class Row:
    spent: int = 0
    reserved: int = 0
    calls: int = 0
    refused: int = 0
    overrun: int = 0  # cost settled beyond reservations: the only way past the limit


@dataclass(frozen=True)
class Reservation:
    evaluator: str
    day: date
    micros: int


@dataclass
class Model:
    rows: dict[tuple[str, date], Row] = field(default_factory=dict)

    def row(self, evaluator: str, day: date) -> Row:
        return self.rows.setdefault((evaluator, day), Row())


class LedgerMachine(RuleBasedStateMachine):
    reservations = Bundle("reservations")

    @initialize()
    def start(self) -> None:
        self.clock = Clock(MIDNIGHT - 120)
        self.ledger = BudgetLedger(shared_sessions(), self.clock)
        self.prefix = uuid.uuid4().hex[:8]
        self.model = Model()

    def name(self, evaluator: str) -> str:
        return f"{self.prefix}_{evaluator}"

    def limit(self, evaluator: str) -> int:
        return math.floor(round(LIMITS[evaluator] * MICROS, 6))

    @rule(
        target=reservations,
        evaluator=st.sampled_from(sorted(LIMITS)),
        micros=st.one_of(st.integers(0, 6_000), st.sampled_from([0, 10_000, 12_300, 12_301])),
    )
    def reserve(self, evaluator: str, micros: int) -> Any:
        day = utc_day(self.clock())
        row = self.model.row(evaluator, day)
        fits = row.spent + row.reserved + micros <= self.limit(evaluator)
        got = self.ledger.reserve(self.name(evaluator), LIMITS[evaluator], micros)
        if not fits:
            assert got is None
            row.refused += 1
            return None
        assert got == day
        row.reserved += micros
        row.calls += 1
        return Reservation(evaluator, day, micros)

    @rule(
        r=consumes(reservations),
        outcome=st.sampled_from(["refund", "keep", "part", "overrun"]),
        fraction=st.floats(0, 1),
    )
    def settle(self, r: Reservation | None, outcome: str, fraction: float) -> None:
        if r is None:  # the reservation was refused: nothing to settle
            return
        spent = {
            "refund": 0,
            "keep": r.micros,
            "part": int(r.micros * fraction),
            "overrun": r.micros + 1 + int(500 * fraction),
        }[outcome]
        self.ledger.settle(self.name(r.evaluator), r.day, r.micros, spent)
        row = self.model.row(r.evaluator, r.day)
        row.reserved -= r.micros
        row.spent += spent
        row.overrun += max(0, spent - r.micros)

    @rule(seconds=st.one_of(st.floats(0.001, 90.0), st.sampled_from([86_400.0, 3 * 3600.0])))
    def wait(self, seconds: float) -> None:
        self.clock.t += seconds

    @invariant()
    def rows_match_the_model(self) -> None:
        if not hasattr(self, "model"):
            return
        for (who, day), want in self.model.rows.items():
            spend = self.ledger.spend(self.name(who), LIMITS[who], day)
            assert (spend.spent_micros, spend.reserved_micros, spend.calls, spend.refused) == (
                want.spent,
                want.reserved,
                want.calls,
                want.refused,
            )
            assert spend.limit_micros == self.limit(who)
            assert want.reserved >= 0
            # Reserved plus spent stays within the limit, except by what calls
            # cost beyond their own bounds (which the provider logs).
            assert spend.spent_micros + spend.reserved_micros <= spend.limit_micros + want.overrun


LedgerMachine.TestCase.settings = settings(
    max_examples=60,
    stateful_step_count=30,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
test_the_ledger_matches_a_model_through_any_interleaving = LedgerMachine.TestCase


# --- Concurrent calls with mixed outcomes ----------------------------------------


@pytest.fixture
def ledger_sessions(tmp_path: Path) -> Iterator[sessionmaker[Session]]:
    engine = make_engine(f"sqlite:///{tmp_path / 'race.db'}")
    upgrade(engine)
    yield make_session_factory(engine)
    engine.dispose()


@pytest.mark.parametrize(("budget", "count"), [(0.004, 60), (1.0, 40), (0.0005, 30)])
def test_concurrent_calls_with_mixed_outcomes_spend_exactly_what_they_cost(
    ledger_sessions: sessionmaker[Session], budget: float, count: int
) -> None:
    clock = Clock(NOW + 3600)
    ledger = BudgetLedger(ledger_sessions, clock)
    inner = Mixed()
    provider = BudgetedProvider(inner, ledger, evaluator("racy", budget))
    texts = prompts(count)
    day = utc_day(clock())
    with Sampler(ledger, "racy", budget, day) as sampler:
        outcomes = asyncio.run(call_all(provider, inner, texts))
    spend = ledger.spend("racy", budget, day)
    limit = spend.limit_micros
    admitted = [t for t in texts if outcomes[t] != "refused"]
    # Every admitted call reached the provider; no refused call did.
    assert sorted(inner.sent) == sorted(admitted)
    seen = {"ok": "answered", "billed": "timeout", "unbilled": "rate_limited", "bug": "bug"}
    for text in admitted:
        assert outcomes[text] == seen.get(text.split()[0], "cancelled")
    assert spend.reserved_micros == 0
    assert spend.spent_micros == sum(expected_spend(t) for t in admitted)
    assert (spend.calls, spend.refused) == (len(admitted), count - len(admitted))
    assert spend.spent_micros <= limit
    assert sampler.reads > 0
    assert sampler.peak <= limit
    if budget >= 1.0:
        assert len(admitted) == count  # a budget this size refuses nothing
    else:
        assert 0 < len(admitted) < count  # the budget actually binds


def test_calls_in_flight_at_midnight_settle_on_the_day_they_reserved(
    ledger_sessions: sessionmaker[Session],
) -> None:
    clock = Clock(MIDNIGHT - 0.5)
    ledger = BudgetLedger(ledger_sessions, clock)
    budget = 0.001
    limit = round(budget * MICROS)
    gate = asyncio.Event()

    class Slow(Mixed):
        async def complete(self, *, prompt: Any, model: str, **kw: Any) -> Completion:
            self.sent.append(prompt)
            await gate.wait()
            cost = answered_cost(prompt) / MICROS
            return Completion("{}", "end_turn", Usage(len(prompt), 40, cost_usd=cost), model)

    inner = Slow()
    provider = BudgetedProvider(inner, ledger, evaluator("night", budget))
    before = [f"ok before {'y' * (30 + 11 * i)}" for i in range(12)]
    after = [f"ok after {'z' * (30 + 11 * i)}" for i in range(12)]

    old, new = utc_day(MIDNIGHT - 0.5), utc_day(MIDNIGHT + 0.5)

    def refused(day: date) -> int:
        return ledger.spend("night", budget, day).refused

    async def scenario() -> tuple[list[Any], list[Any]]:
        late = [
            asyncio.create_task(provider.complete(model=MODEL, prompt=t, max_tokens=MAX_TOKENS))
            for t in before
        ]
        while len(inner.sent) + refused(old) < len(before):
            await asyncio.sleep(0.001)
        clock.t = MIDNIGHT + 0.5  # the day turns while those calls wait
        early = [
            asyncio.create_task(provider.complete(model=MODEL, prompt=t, max_tokens=MAX_TOKENS))
            for t in after
        ]
        while len(inner.sent) + refused(old) + refused(new) < len(before) + len(after):
            await asyncio.sleep(0.001)
        gate.set()
        return (
            await asyncio.gather(*late, return_exceptions=True),
            await asyncio.gather(*early, return_exceptions=True),
        )

    late, early = asyncio.run(scenario())
    assert new != old
    for results, texts, day in ((late, before, old), (early, after, new)):
        spend = ledger.spend("night", budget, day)
        answered = [t for t, r in zip(texts, results, strict=True) if isinstance(r, Completion)]
        turned_away = [r for r in results if isinstance(r, BudgetExhaustedError)]
        assert len(answered) + len(turned_away) == len(texts)
        # Each day admits calls against its own full budget, in parallel with
        # the other day's calls settling.
        assert 0 < len(answered) < len(texts)
        assert sum(bound_for(t) for t in answered) <= limit
        assert spend.reserved_micros == 0
        assert spend.spent_micros == sum(answered_cost(t) for t in answered)
        assert (spend.calls, spend.refused) == (len(answered), len(turned_away))


def test_a_call_cancelled_while_reserving_never_lets_spend_pass_the_limit(
    ledger_sessions: sessionmaker[Session],
) -> None:
    """Cancelling a caller while its reservation is being written may leave
    that reservation counted for the day (the thread commits it, nobody
    settles it). That errs on the side of spending less, never more."""
    clock = Clock(NOW + 3600)
    ledger = BudgetLedger(ledger_sessions, clock)
    budget = 0.003
    inner = Mixed()
    provider = BudgetedProvider(inner, ledger, evaluator("cut", budget))
    texts = [f"ok {'w' * (50 + i)}" for i in range(40)]

    async def scenario() -> None:
        tasks = [
            asyncio.create_task(provider.complete(model=MODEL, prompt=t, max_tokens=MAX_TOKENS))
            for t in texts
        ]
        await asyncio.sleep(0)
        for t in tasks[::3]:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(scenario())
    spend = ledger.spend("cut", budget)
    answered = list(inner.sent)
    assert spend.spent_micros + spend.reserved_micros <= spend.limit_micros
    assert spend.spent_micros == sum(answered_cost(t) for t in answered)
    # Whatever is still reserved belongs to calls that never reached the provider.
    assert spend.calls >= len(answered)
    assert spend.reserved_micros <= sum(bound_for(t) for t in texts if t not in answered)
