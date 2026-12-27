"""Run budgets (``evalkit.budget``) under 16 concurrent workers.

Two races on one project's month row:

* **The ledger.** 16 threads, each standing for a worker with its own
  ``Ledger`` and database connections, make calls for runs of their own
  until the month refuses them. Some runs also have a per-run limit, so
  refusals by the run row (which undo the month's reservation in the same
  transaction) race with reservations on the month. Calls settle at their
  whole reservation, at part of it, or are refunded. A sampler reads every
  row throughout and checks that no row ever holds more than its limit.
  Afterwards nothing is reserved, every row's spend and call count is exactly
  what the workers recorded, and the month refuses one micro-dollar more
  than is left while accepting exactly what is left.
* **Runs.** 16 runs of the same project execute at once, each in its own
  thread and event loop as a separate worker process would, with four cases
  in flight each, under a monthly limit far below what they would spend.
  Every run stops as ``paused_budget`` (or completes), spend never passes the
  limit, and every call that was paid for has its result written.

The same two races run on PostgreSQL in
``tests/e2e/test_run_budget_postgres.py``.
"""

from __future__ import annotations

import asyncio
import random
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from evalkit import budget
from evalkit.budget import Ledger, Refusal, Reservation
from evalkit.config import Settings
from evalkit.datasets import Case, import_dataset
from evalkit.db.models import CostLedger, Result
from evalkit.online import to_micros
from evalkit.runner import Runner
from tests.fake_anthropic import FakeAnthropic
from tests.test_budget import ANSWER, BOUND, echo, run_config, usd

WORKERS = 16
JUNE = 1_813_017_600.0  # Tue 15 Jun 2027 00:00:00 UTC


@dataclass
class Worker:
    """What one worker did, as it saw it."""

    run_id: str
    run_limit: int | None
    taken: int = 0
    spent: int = 0
    refused: dict[str, int] = field(default_factory=lambda: {"month": 0, "run": 0})


class Sampler(threading.Thread):
    """Reads every ledger row until stopped, recording any row found holding
    more than its limit."""

    def __init__(self, sessions: sessionmaker[Session], limits: dict[tuple[str, str], int]):
        super().__init__(daemon=True)
        self.sessions = sessions
        self.limits = limits
        self.stop = threading.Event()
        self.reads = 0
        self.overdrawn: list[tuple[str, str, int, int]] = []

    def run(self) -> None:
        while not self.stop.is_set():
            with self.sessions() as s:
                for row in s.scalars(select(CostLedger)):
                    limit = self.limits.get((row.scope, row.key))
                    held = row.spent_micros + row.reserved_micros
                    if limit is not None and held > limit:
                        self.overdrawn.append((row.scope, row.key, held, limit))
            self.reads += 1


def ledger_race(sessions: sessionmaker[Session], seed: int = 0) -> None:
    """16 workers reserving and settling on one month row, with some runs
    held by their own limits too. See the module docstring."""
    bounds = (BOUND, 2 * BOUND, 5 * BOUND)
    monthly = 300 * BOUND + 7
    with sessions() as s:
        budget.set_limits(s, monthly_usd=usd(monthly))
        s.commit()
    clock = lambda: JUNE  # noqa: E731
    month = budget.month_of(JUNE)
    workers = [
        Worker(uuid.uuid4().hex, None if i % 2 else (4 + i) * BOUND + i) for i in range(WORKERS)
    ]
    limits = {("month", month): monthly}
    limits |= {("run", w.run_id): w.run_limit for w in workers if w.run_limit is not None}
    sampler = Sampler(sessions, limits)
    start = threading.Barrier(WORKERS)
    errors: list[BaseException] = []

    def work(w: Worker, rng: random.Random) -> None:
        ledger = Ledger(sessions, clock)
        start.wait()
        while True:
            bound = rng.choice(bounds)
            got = ledger.reserve(w.run_id, w.run_limit, bound)
            if isinstance(got, Refusal):
                w.refused[got.scope] += 1
                # The month is spent for everyone; a full run row only for this
                # run, which stops after a few refusals, as a paused run does.
                if got.scope == "month" or w.refused["run"] >= 3:
                    return
                continue
            assert isinstance(got, Reservation)
            assert (got.month, got.micros, got.limited) == (month, bound, True)
            w.taken += 1
            outcome = rng.random()
            cost = bound if outcome < 0.4 else 0 if outcome < 0.6 else rng.randrange(1, bound)
            if rng.random() < 0.3:
                time.sleep(0.001)  # a call in flight while others reserve
            ledger.settle(w.run_id, got.month, bound, cost)
            w.spent += cost

    def guarded(w: Worker, rng: random.Random) -> None:
        try:
            work(w, rng)
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [
        threading.Thread(target=guarded, args=(w, random.Random(seed * 100 + i)))
        for i, w in enumerate(workers)
    ]
    sampler.start()
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    sampler.stop.set()
    sampler.join(timeout=30)
    assert not errors, errors
    assert not any(t.is_alive() for t in threads)
    assert sampler.reads > 0
    assert sampler.overdrawn == []
    check_ledger(sessions, workers, monthly, clock)


def check_ledger(
    sessions: sessionmaker[Session],
    workers: list[Worker],
    monthly: int,
    clock: Callable[[], float],
) -> None:
    """Every row holds exactly what the workers recorded, nothing reserved."""
    month = budget.month_of(clock())
    with sessions() as s:
        rows = {(r.scope, r.key): r for r in s.scalars(select(CostLedger))}
    total = rows[("month", month)]
    assert total.reserved_micros == 0
    assert total.spent_micros == sum(w.spent for w in workers) <= monthly
    # A refusal by the run row took back the month's call as well.
    assert total.calls == sum(w.taken for w in workers)
    assert total.refused == sum(w.refused["month"] for w in workers)
    assert total.refused >= 1
    for w in workers:
        own = rows[("run", w.run_id)]
        assert (own.spent_micros, own.reserved_micros, own.calls) == (w.spent, 0, w.taken)
        assert own.refused == w.refused["run"]
        if w.run_limit is not None:
            assert own.spent_micros <= w.run_limit
    assert any(w.refused["run"] for w in workers)

    # The arithmetic is exact: one micro-dollar more than is left is refused,
    # exactly what is left is taken.
    left = monthly - total.spent_micros
    ledger = Ledger(sessions, clock)
    assert ledger.reserve("last", None, left + 1) == Refusal("month", monthly)
    if left:
        assert ledger.reserve("last", None, left) == Reservation(month, left, True)


def runs_race(sessions: sessionmaker[Session]) -> None:
    """16 runs of one project executing at once under its monthly limit, each
    in a thread and event loop of its own. See the module docstring."""
    items = [Case(id=f"case {i}", input={"q": f"a{i}"}, expected=f"a{i}") for i in range(10)]
    with sessions() as s:
        import_dataset(s, "qa", items)
        # Room for 40 answers of the 160 the runs would make, less one bound
        # so the last reservation cannot fit exactly.
        budget.set_limits(s, monthly_usd=usd(40 * ANSWER + BOUND - 1))
        s.commit()
    fake = FakeAnthropic()
    fake.default = echo
    created = Runner(sessions, Settings(), claude=fake.client())
    run_ids = [
        created.create_run(run_config(concurrency=4, use_cache=False)).id for _ in range(WORKERS)
    ]
    statuses: dict[str, str] = {}
    errors: list[BaseException] = []
    start = threading.Barrier(WORKERS)

    def work(run_id: str) -> None:
        try:
            runner = Runner(sessions, Settings(), claude=fake.client())
            start.wait()
            statuses[run_id] = asyncio.run(runner.execute(run_id)).status
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(r,)) for r in run_ids]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=300)
    assert not errors, errors
    assert sorted(statuses) == sorted(run_ids)
    assert set(statuses.values()) <= {"paused_budget", "completed"}
    assert "paused_budget" in statuses.values()

    with sessions() as s:
        month = budget.project_spend(s, budget.month_of(time.time())).month
        saved = list(s.scalars(select(Result).where(Result.run_id.in_(run_ids))))
        per_run = {r: budget.run_spend(s, r, None) for r in run_ids}
    assert month.reserved_micros == 0
    assert month.spent_micros <= 40 * ANSWER + BOUND - 1
    # Every call the provider answered was reserved, paid for and written.
    assert len(saved) == len(fake.requests) == month.calls
    assert month.spent_micros == len(saved) * ANSWER
    assert month.spent_micros == sum(to_micros(r.cost_usd) for r in saved)
    # The month refused calls. (It may end with room for another answer: a
    # call in flight when a run was refused settles below its bound, and the
    # paused runs do not ask again.)
    assert month.refused >= 1
    for run_id, spend in per_run.items():
        mine = [r for r in saved if r.run_id == run_id]
        assert (spend.spent_micros, spend.reserved_micros) == (len(mine) * ANSWER, 0)
        assert spend.calls == len(mine)
        assert statuses[run_id] == ("completed" if len(mine) == len(items) else "paused_budget")


def test_sixteen_workers_never_overdraw_the_month_or_a_run(
    sessions: sessionmaker[Session],
) -> None:
    ledger_race(sessions)


def test_sixteen_runs_at_once_pause_at_the_monthly_budget(
    sessions: sessionmaker[Session],
) -> None:
    runs_race(sessions)
