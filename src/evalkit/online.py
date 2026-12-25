"""Online evaluation: scorers that grade a sample of production traces as they arrive.

An online evaluator (``[[online.evaluators]]`` in ``EVALKIT_ONLINE_FILE``) names
a span filter, a sample rate, a daily budget and one scorer, of any type a run
config accepts. It works in four steps:

1. **Queueing.** When the trace receiver stores spans (``evalkit.traces``), the
   same transaction queues a row in ``online_scores`` for every new span that
   an evaluator's filter matches and whose trace its sample keeps. Nothing is
   scanned later to find new work, a span stored twice is queued once, and a
   span is never queued unless it was stored.
2. **Sampling** is decided per trace from a hash of the evaluator's name and
   the trace id, so every matching span of a sampled trace is scored, the
   choice is the same on every instance, and two evaluators at 5% pick
   independent traces. It is a fraction of the traces that were stored: it
   does not reuse the bits the ingestion sample read, which would make a 5%
   evaluator behind a 10% ingestion sample score half of what was kept.
3. **Claiming.** Workers (``evalkit worker``, or the API's embedded worker)
   claim batches with ``SELECT ... FOR UPDATE SKIP LOCKED`` inside the claiming
   UPDATE, as case leases do (``evalkit.leases``): concurrent workers take
   disjoint batches without waiting on each other. A claim sets an owner, an
   expiry that a heartbeat renews and a new fence token; a worker that dies
   loses its rows when they expire, and a result written under a stale fence
   is refused. A row claimed ``max_attempts`` times without a result is
   marked failed rather than retried for ever.
4. **Scoring** runs the scorer on a case built from the span (its input and
   output text, or its input messages), with ``concurrency`` scorers at a time.

Every model call a scorer makes goes through ``BudgetedProvider``, which first
reserves the most the call could cost in ``online_budgets`` (the evaluator's
row for the current UTC day) with an UPDATE that succeeds only while ``spent +
reserved + this call`` stays within the daily budget. On PostgreSQL the row
lock makes concurrent reservations queue and re-check; on SQLite the write
lock does. After the call the reservation becomes what the call actually cost.
A refused call sends nothing and the span is recorded as ``over_budget``, so
the queue does not grow while the budget is spent.

The most a call could cost is computed so that the real bill cannot be higher:
every input byte counted as a token (byte-level tokenizers never produce more
tokens than bytes), plus a per-message allowance and, for structured output,
the schema and a fixed allowance for the instructions providers add; all of it
priced as prompt-cache writes, the dearest kind of input; and ``max_tokens`` of
output. Server-side fallbacks are switched off, since a fallback model is a
second, separately billed answer. A call that fails before the provider could
have done any work (rate limited, overloaded, refused, unreachable) is
refunded; one that may have been billed (a timeout, a server error, a
cancellation) keeps its whole reservation. A process that dies between
reserving and settling leaves its reservation counted for that day: the
budget can be under-spent that way, never over-spent.

Spans belong to projects (``evalkit.db.scoped``). A worker claims queued spans
of every project in one statement (its session is scoped to ``ALL_PROJECTS``)
and scores each inside ``using(<the span's project>)``: the span is read, the
budget reserved and the score written in that project alone. Budgets are kept
per project, so an evaluator's daily budget applies to each project separately.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import hashlib
import json
import logging
import math
import time
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import ColumnElement, and_, func, or_, select, tuple_, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session, sessionmaker

from evalkit import metrics
from evalkit.datasets import Case
from evalkit.db.models import OnlineBudget, OnlineScore, TraceSpan, as_utc
from evalkit.db.scoped import project_of, using
from evalkit.pricing import PriceTable, TokenCounts, price_cost
from evalkit.providers.base import (
    Completion,
    Embeddings,
    ErrorKind,
    Prompt,
    Provider,
    ProviderError,
)
from evalkit.providers.registry import ProviderRegistry
from evalkit.scorers.base import Scorer
from evalkit.scorers.registry import ScorerSpec, build_scorers

log = logging.getLogger(__name__)

NAME_PATTERN = r"^[a-z][a-z0-9_]{0,47}$"
MICROS = 1_000_000
# Chat-format tokens around each message (role markers, separators), generously.
MESSAGE_ALLOWANCE_TOKENS = 16
# Instructions a provider adds to the prompt for structured output or tools.
SCHEMA_ALLOWANCE_TOKENS = 1024
MAX_EVALUATORS = 64
WRITE_CHUNK = 500
LAG_SAMPLE = 1000
# How often a worker refreshes its backlog gauges.
BACKLOG_SECONDS = 15.0

State = Literal["pending", "claimed", "scored", "unscorable", "over_budget", "failed"]
FINAL_STATES: tuple[State, ...] = ("scored", "unscorable", "over_budget", "failed")

# Failures that happen before a provider has done any billable work.
NOT_BILLED = frozenset(
    {
        ErrorKind.RATE_LIMITED,
        ErrorKind.OVERLOADED,
        ErrorKind.AUTH,
        ErrorKind.NOT_FOUND,
        ErrorKind.INVALID_REQUEST,
        ErrorKind.CONNECTION,
        ErrorKind.UNSUPPORTED,
        ErrorKind.BUDGET,
    }
)

Scalar = str | int | float | bool


# Configuration ---------------------------------------------------------------


def _patterns_ok(values: tuple[str, ...]) -> tuple[str, ...]:
    for value in values:
        if not value or len(value) > 1024 or "*" in value[:-1]:
            raise ValueError(f"{value!r}: a value, or a prefix ending in '*'")
    return values


def _match(patterns: tuple[str, ...], value: str | None) -> bool:
    """Whether ``value`` equals a pattern or starts with a ``prefix*`` one."""
    if value is None:
        return False
    for p in patterns:
        if p.endswith("*"):
            if value.startswith(p[:-1]):
                return True
        elif value == p:
            return True
    return False


class SpanFilter(BaseModel):
    """Which stored spans an evaluator scores. Every field that is set must
    match; within a field, any listed value may. Names and models take exact
    values or prefixes ending in ``*``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    services: tuple[str, ...] = Field(default=(), max_length=256)
    names: tuple[str, ...] = Field(default=(), max_length=256)
    operations: tuple[str, ...] = Field(default=(), max_length=64)
    # The request or the response model.
    models: tuple[str, ...] = Field(default=(), max_length=256)
    statuses: tuple[Literal["unset", "ok", "error"], ...] = ()
    # Attribute values the span must carry, compared after redaction.
    attributes: dict[str, Scalar] = Field(default_factory=dict, max_length=64)
    # Only spans with output text: there is nothing else to grade.
    require_output: bool = True

    @field_validator("names", "models")
    @classmethod
    def _patterns(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _patterns_ok(value)

    def matches(self, span: Mapping[str, Any]) -> bool:
        """Whether a ``spans`` row (as a mapping) is one this filter selects."""
        if self.require_output and not span.get("output_text"):
            return False
        if self.services and span.get("service") not in self.services:
            return False
        if self.names and not _match(self.names, span.get("name")):
            return False
        if self.operations and span.get("operation") not in self.operations:
            return False
        if self.models and not (
            _match(self.models, span.get("request_model"))
            or _match(self.models, span.get("response_model"))
        ):
            return False
        if self.statuses and span.get("status") not in self.statuses:
            return False
        if self.attributes:
            attrs = span.get("attributes") or {}
            for key, want in self.attributes.items():
                have = attrs.get(key, _MISSING)
                # True == 1 in Python; an attribute filter should not think so.
                if have is _MISSING or type(have) is not type(want) or have != want:
                    return False
        return True


_MISSING = object()


class OnlineEvaluator(BaseModel):
    """One ``[[online.evaluators]]`` table."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=NAME_PATTERN)
    # The fraction of stored traces whose matching spans are scored.
    sample_rate: float = Field(ge=0, le=1)
    daily_budget_usd: float = Field(ge=0, le=1_000_000)
    filter: SpanFilter = SpanFilter()
    scorer: ScorerSpec


class OnlineConfig(BaseModel):
    """The ``[online]`` table of ``EVALKIT_ONLINE_FILE``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    evaluators: tuple[OnlineEvaluator, ...] = Field(default=(), max_length=MAX_EVALUATORS)
    # Spans a worker claims at once, and scores at once.
    batch_size: int = Field(default=32, ge=1, le=1000)
    concurrency: int = Field(default=8, ge=1, le=256)
    # How long a claim lasts without a heartbeat (renewed every third of it).
    lease_seconds: float = Field(default=120.0, ge=2, le=3600)
    # How often an idle worker looks for queued spans.
    poll_seconds: float = Field(default=2.0, ge=0.05, le=300)
    # Claims without a result (the worker died) before a span is marked failed.
    max_attempts: int = Field(default=3, ge=1, le=20)

    @field_validator("evaluators")
    @classmethod
    def _unique(cls, value: tuple[OnlineEvaluator, ...]) -> tuple[OnlineEvaluator, ...]:
        names = [e.name for e in value]
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            raise ValueError(f"evaluator names must be unique; repeated: {', '.join(repeated)}")
        return value

    def evaluator(self, name: str) -> OnlineEvaluator:
        for e in self.evaluators:
            if e.name == name:
                return e
        raise KeyError(name)


# Queueing --------------------------------------------------------------------


def sampled_for(evaluator: str, trace_id: str, rate: float) -> bool:
    """Whether ``evaluator`` scores trace ``trace_id`` at ``rate``: the same
    answer for every span of the trace, on every instance."""
    if rate >= 1:
        return True
    if rate <= 0:
        return False
    digest = hashlib.blake2b(f"{evaluator}\0{trace_id}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") < rate * 2**64


SpanKey = tuple[date, str, str]  # (day, trace_id, span_id)


def queue_rows(
    evaluators: Sequence[OnlineEvaluator],
    spans: Iterable[Mapping[str, Any]],
    new: Collection[SpanKey],
    now: datetime,
) -> list[dict[str, Any]]:
    """``online_scores`` rows for the spans in ``new`` that evaluators select."""
    rows: list[dict[str, Any]] = []
    for span in spans:
        key = (span["day"], span["trace_id"], span["span_id"])
        if key not in new:
            continue
        for e in evaluators:
            if sampled_for(e.name, span["trace_id"], e.sample_rate) and e.filter.matches(span):
                rows.append(
                    {
                        "evaluator": e.name,
                        "day": span["day"],
                        "trace_id": span["trace_id"],
                        "span_id": span["span_id"],
                        "state": "pending",
                        "enqueued_at": now,
                        "fence": 0,
                        "attempts": 0,
                        "detail": "",
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cost_usd": 0.0,
                    }
                )
    return rows


def enqueue(session: Session, rows: Sequence[dict[str, Any]]) -> int:
    """Insert queue rows, skipping any already queued. The caller commits, in
    the transaction that stored the spans."""
    if not rows:
        return 0
    insert = pg_insert if session.get_bind().dialect.name == "postgresql" else sqlite_insert
    # One executemany: SQLAlchemy batches it into multi-row statements whose
    # RETURNING lists what was inserted (rowcount does not, on PostgreSQL).
    inserted = session.execute(
        insert(OnlineScore).on_conflict_do_nothing().returning(OnlineScore.evaluator),
        list(rows),
    ).all()
    return len(inserted)


# Claiming --------------------------------------------------------------------


@dataclass(frozen=True)
class Task:
    """A queued span a worker has claimed for one evaluator."""

    project_id: str
    evaluator: str
    day: date
    trace_id: str
    span_id: str
    fence: int
    attempts: int
    enqueued_at: datetime

    @property
    def span_key(self) -> SpanKey:
        return (self.day, self.trace_id, self.span_id)

    @property
    def key(self) -> tuple[str, str, date, str, str]:
        return (self.project_id, self.evaluator, self.day, self.trace_id, self.span_id)


def _keys() -> Any:
    # The project leads: a worker serving every project holds spans of several,
    # and two projects may store the same trace id.
    return tuple_(
        OnlineScore.project_id,
        OnlineScore.evaluator,
        OnlineScore.day,
        OnlineScore.trace_id,
        OnlineScore.span_id,
    )


def _claimable(now: datetime) -> ColumnElement[bool]:
    return or_(
        OnlineScore.state == "pending",
        and_(OnlineScore.state == "claimed", OnlineScore.expires_at < now),
    )


def claim(
    session: Session,
    owner: str,
    evaluators: Collection[str],
    limit: int,
    *,
    ttl: timedelta,
    now: datetime,
) -> list[Task]:
    """Claim up to ``limit`` queued spans, oldest first, of the session's
    project, or of every project with a session scoped to ``ALL_PROJECTS``.
    The caller commits."""
    if limit < 1 or not evaluators:
        return []
    candidates = (
        select(
            OnlineScore.project_id,
            OnlineScore.evaluator,
            OnlineScore.day,
            OnlineScore.trace_id,
            OnlineScore.span_id,
        )
        .where(OnlineScore.evaluator.in_(sorted(evaluators)), _claimable(now))
        .order_by(OnlineScore.enqueued_at)
        .limit(limit)
        .with_for_update(skip_locked=True)
        .cte("candidates")
        # The locking subquery must run exactly once.
        .prefix_with("MATERIALIZED", dialect="postgresql")
    )
    rows = session.execute(
        update(OnlineScore)
        .where(
            _keys().in_(
                select(
                    candidates.c.project_id,
                    candidates.c.evaluator,
                    candidates.c.day,
                    candidates.c.trace_id,
                    candidates.c.span_id,
                )
            )
        )
        .values(
            state="claimed",
            owner=owner,
            expires_at=now + ttl,
            fence=OnlineScore.fence + 1,
            attempts=OnlineScore.attempts + 1,
        )
        .returning(
            OnlineScore.project_id,
            OnlineScore.evaluator,
            OnlineScore.day,
            OnlineScore.trace_id,
            OnlineScore.span_id,
            OnlineScore.fence,
            OnlineScore.attempts,
            OnlineScore.enqueued_at,
        )
        .execution_options(synchronize_session=False)
    ).all()
    return sorted(
        (
            Task(
                r.project_id,
                r.evaluator,
                r.day,
                r.trace_id,
                r.span_id,
                r.fence,
                r.attempts,
                as_utc(r.enqueued_at),
            )
            for r in rows
        ),
        key=lambda t: (t.enqueued_at, t.key),
    )


def renew(
    session: Session, owner: str, tasks: Sequence[Task], *, ttl: timedelta, now: datetime
) -> int:
    """Extend the claims ``owner`` still holds on ``tasks``. Returns how many."""
    renewed = 0
    for start in range(0, len(tasks), WRITE_CHUNK):
        chunk = tasks[start : start + WRITE_CHUNK]
        result = session.execute(
            update(OnlineScore)
            .where(
                _keys().in_([t.key for t in chunk]),
                OnlineScore.owner == owner,
                OnlineScore.state == "claimed",
            )
            .values(expires_at=now + ttl)
            .execution_options(synchronize_session=False)
        )
        renewed += int(result.rowcount)  # type: ignore[attr-defined]
    return renewed


def release(session: Session, owner: str, tasks: Sequence[Task]) -> int:
    """Put claimed spans back in the queue at once (the worker is stopping);
    the attempt does not count. Returns how many."""
    released = 0
    for task in tasks:
        result = session.execute(
            update(OnlineScore)
            .where(
                _keys() == task.key,
                OnlineScore.owner == owner,
                OnlineScore.fence == task.fence,
                OnlineScore.state == "claimed",
            )
            .values(
                state="pending",
                owner=None,
                expires_at=None,
                attempts=OnlineScore.attempts - 1,
            )
            .execution_options(synchronize_session=False)
        )
        released += int(result.rowcount)  # type: ignore[attr-defined]
    return released


@dataclass(frozen=True)
class Outcome:
    state: State
    value: float | None = None
    detail: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


def finish(session: Session, owner: str, task: Task, outcome: Outcome, now: datetime) -> bool:
    """Record a result if ``owner`` still holds the claim it was made under.
    Returns False when the claim expired and another worker took the span."""
    result = session.execute(
        update(OnlineScore)
        .where(
            _keys() == task.key,
            OnlineScore.owner == owner,
            OnlineScore.fence == task.fence,
            OnlineScore.state == "claimed",
        )
        .values(
            state=outcome.state,
            value=outcome.value,
            detail=outcome.detail[:4000],
            input_tokens=outcome.input_tokens,
            output_tokens=outcome.output_tokens,
            cost_usd=outcome.cost_usd,
            scored_at=now,
            owner=None,
            expires_at=None,
        )
        .execution_options(synchronize_session=False)
    )
    return bool(result.rowcount)  # type: ignore[attr-defined]


# Budgets ---------------------------------------------------------------------


def to_micros(usd: float) -> int:
    """Whole micro-dollars, rounded up (float noise below a millionth of a micro-dollar is not)."""
    return max(0, math.ceil(round(usd * MICROS, 6)))


def utc_day(seconds: float) -> date:
    return datetime.fromtimestamp(seconds, UTC).date()


@dataclass(frozen=True)
class Spend:
    evaluator: str
    day: date
    limit_micros: int
    spent_micros: int
    reserved_micros: int
    calls: int
    refused: int


class BudgetLedger:
    """Each evaluator's daily spend, shared by every process through the database."""

    def __init__(self, sessions: sessionmaker[Session], clock: Any = time.time) -> None:
        self.sessions = sessions
        self.clock = clock

    def reserve(self, evaluator: str, limit_usd: float, micros: int) -> date | None:
        """Reserve ``micros`` of today's budget. Returns the day it was charged
        to (settle against that day), or None when the budget cannot cover it."""
        now = self.clock()
        day = utc_day(now)
        stamp = datetime.fromtimestamp(now, UTC)
        limit = math.floor(round(limit_usd * MICROS, 6))
        with self.sessions() as session:
            insert = pg_insert if session.get_bind().dialect.name == "postgresql" else sqlite_insert
            session.execute(
                insert(OnlineBudget)
                .values(
                    evaluator=evaluator,
                    day=day,
                    spent_micros=0,
                    reserved_micros=0,
                    calls=0,
                    refused=0,
                    updated_at=stamp,
                )
                .on_conflict_do_nothing()
            )
            # The condition is evaluated on the latest row version under the row
            # lock (PostgreSQL) or the write lock (SQLite): no two reservations
            # can both see the same headroom.
            taken = session.execute(
                update(OnlineBudget)
                .where(
                    OnlineBudget.evaluator == evaluator,
                    OnlineBudget.day == day,
                    OnlineBudget.spent_micros + OnlineBudget.reserved_micros + micros <= limit,
                )
                .values(
                    reserved_micros=OnlineBudget.reserved_micros + micros,
                    calls=OnlineBudget.calls + 1,
                    updated_at=stamp,
                )
                .execution_options(synchronize_session=False)
            ).rowcount  # type: ignore[attr-defined]
            if not taken:
                session.execute(
                    update(OnlineBudget)
                    .where(OnlineBudget.evaluator == evaluator, OnlineBudget.day == day)
                    .values(refused=OnlineBudget.refused + 1, updated_at=stamp)
                    .execution_options(synchronize_session=False)
                )
            session.commit()
        return day if taken else None

    def settle(self, evaluator: str, day: date, reserved: int, spent: int) -> None:
        """Replace a reservation made on ``day`` by what the call cost."""
        with self.sessions() as session:
            session.execute(
                update(OnlineBudget)
                .where(OnlineBudget.evaluator == evaluator, OnlineBudget.day == day)
                .values(
                    reserved_micros=OnlineBudget.reserved_micros - reserved,
                    spent_micros=OnlineBudget.spent_micros + spent,
                    updated_at=datetime.fromtimestamp(self.clock(), UTC),
                )
                .execution_options(synchronize_session=False)
            )
            session.commit()

    def spend(self, evaluator: str, limit_usd: float, day: date | None = None) -> Spend:
        day = day or utc_day(self.clock())
        with self.sessions() as session:
            row = session.get(OnlineBudget, (project_of(session), evaluator, day))
        limit = math.floor(round(limit_usd * MICROS, 6))
        if row is None:
            return Spend(evaluator, day, limit, 0, 0, 0, 0)
        return Spend(
            evaluator,
            day,
            limit,
            row.spent_micros,
            row.reserved_micros,
            row.calls,
            row.refused,
        )


def input_bound(prompt: Prompt, system: str = "", schema: dict[str, Any] | None = None) -> int:
    """Input tokens a request cannot exceed: a token per byte, an allowance per
    message, and the schema plus an allowance for structured output."""
    texts = [prompt] if isinstance(prompt, str) else [m.content for m in prompt]
    if system:
        texts.append(system)
    tokens = sum(len(t.encode("utf-8")) + MESSAGE_ALLOWANCE_TOKENS for t in texts)
    if schema is not None:
        tokens += len(json.dumps(schema).encode("utf-8")) + SCHEMA_ALLOWANCE_TOKENS
    return tokens


def cost_bound(prices: PriceTable, model: str, input_tokens: int, output_tokens: int) -> float:
    """The most a request of this size can cost on ``model``: input priced as
    cache writes (the dearest input), so cached or plain input only costs less.
    An unknown model raises, since its cost could not be bounded."""
    price = prices.require(model)
    return price_cost(
        price, TokenCounts(cache_write_tokens=input_tokens, output_tokens=output_tokens)
    )


@dataclass
class CallLog:
    """What one task's model calls did, read after its scorer returns."""

    calls: int = 0
    refused: bool = False
    reserved_micros: int = 0
    spent_micros: int = 0


_CALLS: contextvars.ContextVar[CallLog | None] = contextvars.ContextVar(
    "evalkit_online_calls", default=None
)


class BudgetExhaustedError(ProviderError):
    def __init__(self, evaluator: str, limit_usd: float, provider: str) -> None:
        super().__init__(
            f"the daily budget of ${limit_usd:g} for online evaluator {evaluator} is spent",
            kind=ErrorKind.BUDGET,
            provider=provider,
        )


class BudgetedProvider:
    """A provider whose every call is paid for from an evaluator's daily budget."""

    def __init__(self, inner: Provider, ledger: BudgetLedger, evaluator: OnlineEvaluator) -> None:
        self.inner = inner
        self.ledger = ledger
        self.evaluator = evaluator
        self.name = inner.name
        self.prices = inner.prices

    async def _reserve(self, micros: int) -> date:
        e = self.evaluator
        day = await asyncio.to_thread(self.ledger.reserve, e.name, e.daily_budget_usd, micros)
        calls = _CALLS.get()
        if day is None:
            if calls is not None:
                calls.refused = True
            metrics.ONLINE_REFUSED.labels(e.name).inc()
            raise BudgetExhaustedError(e.name, e.daily_budget_usd, self.name)
        if calls is not None:
            calls.calls += 1
            calls.reserved_micros += micros
        return day

    async def _settle(self, day: date, reserved: int, spent: int) -> None:
        calls = _CALLS.get()
        if calls is not None:
            calls.spent_micros += spent
        metrics.ONLINE_COST.labels(self.evaluator.name).inc(spent / MICROS)
        # Shielded: a cancelled caller must still turn its reservation into spend.
        await asyncio.shield(
            asyncio.to_thread(self.ledger.settle, self.evaluator.name, day, reserved, spent)
        )

    async def _paid(self, bound: int, call: Any) -> Any:
        day = await self._reserve(bound)
        try:
            answer = await call()
        except ProviderError as exc:
            await self._settle(day, bound, 0 if exc.kind in NOT_BILLED else bound)
            raise
        except BaseException:
            # Unknown outcome (cancelled, or a bug): it may have been billed.
            await self._settle(day, bound, bound)
            raise
        actual = to_micros(answer.usage.cost_usd)
        if actual > bound:
            log.warning(
                "an online judge call cost more than its bound",
                extra={"evaluator": self.evaluator.name, "bound": bound, "actual": actual},
            )
        await self._settle(day, bound, actual)
        return answer

    async def complete(
        self,
        *,
        model: str,
        prompt: Prompt,
        system: str = "",
        max_tokens: int = 4096,
        effort: str = "medium",
        output_schema: dict[str, Any] | None = None,
        fallbacks: bool = True,
    ) -> Completion:
        bound = to_micros(
            cost_bound(self.prices, model, input_bound(prompt, system, output_schema), max_tokens)
        )

        async def call() -> Completion:
            return await self.inner.complete(
                model=model,
                prompt=prompt,
                system=system,
                max_tokens=max_tokens,
                effort=effort,
                output_schema=output_schema,
                # A fallback answer is billed on top of the refused one.
                fallbacks=False,
            )

        answer: Completion = await self._paid(bound, call)
        return answer

    async def embed(self, *, model: str, texts: Sequence[str]) -> Embeddings:
        tokens = sum(len(t.encode("utf-8")) + MESSAGE_ALLOWANCE_TOKENS for t in texts)
        bound = to_micros(cost_bound(self.prices, model, tokens, 0))

        async def call() -> Embeddings:
            return await self.inner.embed(model=model, texts=texts)

        answer: Embeddings = await self._paid(bound, call)
        return answer

    async def count_tokens(self, *, model: str, prompt: str, system: str = "") -> int:
        return await self.inner.count_tokens(model=model, prompt=prompt, system=system)

    def price(self, model: str, tokens: TokenCounts, *, batch: bool = False) -> float:
        return self.inner.price(model, tokens, batch=batch)

    def classify_error(self, exc: BaseException) -> ProviderError:
        return self.inner.classify_error(exc)

    async def aclose(self) -> None:
        """The wrapped client belongs to the registry it came from."""


class BudgetedRegistry(ProviderRegistry):
    """The providers an online evaluator's scorer may call, each one budgeted."""

    def __init__(
        self, inner: ProviderRegistry, ledger: BudgetLedger, evaluator: OnlineEvaluator
    ) -> None:
        # Deliberately not ProviderRegistry.__init__: every lookup is delegated.
        self.inner = inner
        self.ledger = ledger
        self.evaluator = evaluator
        self._wrapped: dict[str, BudgetedProvider] = {}

    def names(self) -> list[str]:
        return self.inner.names()

    def endpoint(self, name: str) -> str | None:
        return self.inner.endpoint(name)

    def price_table(self, name: str) -> PriceTable:
        return self.inner.price_table(name)

    def get(self, name: str) -> Provider:
        wrapped = self._wrapped.get(name)
        if wrapped is None:
            wrapped = BudgetedProvider(self.inner.get(name), self.ledger, self.evaluator)
            self._wrapped[name] = wrapped
        return wrapped

    async def aclose(self) -> None:
        """The wrapped clients belong to ``inner``."""


# Scoring ---------------------------------------------------------------------


def case_for(span: TraceSpan) -> Case:
    """The case a scorer grades for one span: its input text, else its input
    messages, else its name."""
    messages = (span.messages or {}).get("input") if isinstance(span.messages, dict) else None
    source: Any = span.input_text or messages or span.name or "(no input)"
    return Case(
        id=f"{span.trace_id}/{span.span_id}",
        input=source,
        metadata={
            "trace_id": span.trace_id,
            "span_id": span.span_id,
            "service": span.service,
            "name": span.name,
            "model": span.response_model or span.request_model,
        },
    )


def outcome_of(
    value: float | None, detail: str, calls: CallLog, tokens: tuple[int, int]
) -> Outcome:
    cost = calls.spent_micros / MICROS
    if calls.refused:
        state: State = "over_budget"
    elif value is None:
        state = "unscorable"
    else:
        state = "scored"
    return Outcome(state, value if state == "scored" else None, detail, *tokens, cost)


class OnlineScorer:
    """Claims queued spans and scores them; one per worker process."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        config: OnlineConfig,
        providers: ProviderRegistry,
        *,
        owner: str,
        clock: Any = time.time,
    ) -> None:
        self.sessions = sessions
        self.config = config
        self.owner = owner
        self.clock = clock
        self.ledger = BudgetLedger(sessions, clock)
        self.ttl = timedelta(seconds=config.lease_seconds)
        self.scorers: dict[str, Scorer] = {}
        for e in config.evaluators:
            (scorer,) = build_scorers(
                [e.scorer],
                allow_import_paths=False,
                providers=BudgetedRegistry(providers, self.ledger, e),
            )
            self.scorers[e.name] = scorer
        self._held: dict[tuple[str, str, date, str, str], Task] = {}
        self._last_status = -math.inf

    def now(self) -> datetime:
        return datetime.fromtimestamp(self.clock(), UTC)

    async def serve(self, stop: asyncio.Event) -> None:
        """Score until ``stop`` is set (or the task is cancelled, which gives
        back the spans in hand)."""
        heartbeat = asyncio.create_task(self._heartbeat(), name="online-heartbeat")
        log.info("online evaluation started", extra={"evaluators": sorted(self.scorers)})
        try:
            while not stop.is_set():
                try:
                    done = await self.run_once()
                except Exception:
                    log.warning("cannot score queued spans; trying again", exc_info=True)
                    done = 0
                if done < self.config.batch_size:
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(stop.wait(), self.config.poll_seconds)
        finally:
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)

    async def run_once(self) -> int:
        """Claim one batch and score it. Returns how many spans were claimed."""
        if not self.scorers:
            return 0
        tasks = await asyncio.to_thread(self._claim)
        if self.clock() - self._last_status >= BACKLOG_SECONDS:
            await asyncio.to_thread(self.publish_backlog)
        if not tasks:
            return 0
        for t in tasks:
            self._held[t.key] = t
        try:
            spans = await asyncio.to_thread(self._load, tasks)
            gate = asyncio.Semaphore(self.config.concurrency)

            async def one(task: Task) -> None:
                # The span's project: its budget, its score.
                with using(task.project_id):
                    async with gate:
                        span = spans.get((task.project_id, *task.span_key))
                        outcome = await self.score(task, span)
                    await asyncio.to_thread(self._finish, task, outcome)

            # A task group, so one failure (the database, say) stops the rest of
            # the batch instead of letting it score spans about to be given back.
            async with asyncio.TaskGroup() as group:
                for t in tasks:
                    group.create_task(one(t))
        except BaseException:
            left = [self._held.pop(t.key) for t in tasks if t.key in self._held]
            if left:
                await asyncio.shield(asyncio.to_thread(self._release, left))
            raise
        return len(tasks)

    async def score(self, task: Task, span: TraceSpan | None) -> Outcome:
        if task.attempts > self.config.max_attempts:
            return Outcome("failed", detail=f"no result after {self.config.max_attempts} claims")
        if span is None:
            return Outcome("failed", detail="the span is no longer stored")
        scorer = self.scorers[task.evaluator]
        calls = CallLog()
        token = _CALLS.set(calls)
        try:
            result = await scorer.score(case_for(span), span.output_text or "")
        except Exception as exc:
            # Scorers raise only for programming errors; scoring the span again would too.
            log.warning(
                "online scorer raised",
                extra={"evaluator": task.evaluator, "trace_id": task.trace_id},
                exc_info=True,
            )
            return Outcome(
                "failed",
                detail=f"scorer raised {type(exc).__name__}",
                cost_usd=calls.spent_micros / MICROS,
            )
        finally:
            _CALLS.reset(token)
        return outcome_of(
            result.value, result.detail, calls, (result.input_tokens, result.output_tokens)
        )

    # Database work, run in threads ------------------------------------------------

    def _claim(self) -> list[Task]:
        with self.sessions() as session:
            tasks = claim(
                session,
                self.owner,
                self.scorers,
                self.config.batch_size,
                ttl=self.ttl,
                now=self.now(),
            )
            session.commit()
        return tasks

    def _load(self, tasks: Sequence[Task]) -> dict[tuple[str, date, str, str], TraceSpan]:
        """The tasks' spans by project and span key, each project's read in a
        session scoped to it."""
        by_project: dict[str, set[SpanKey]] = {}
        for t in tasks:
            by_project.setdefault(t.project_id, set()).add(t.span_key)
        found: dict[tuple[str, date, str, str], TraceSpan] = {}
        for project, wanted in sorted(by_project.items()):
            keys = sorted(wanted)
            with using(project), self.sessions() as session:
                for start in range(0, len(keys), WRITE_CHUNK):
                    chunk = keys[start : start + WRITE_CHUNK]
                    for span in session.scalars(
                        select(TraceSpan).where(
                            tuple_(TraceSpan.day, TraceSpan.trace_id, TraceSpan.span_id).in_(chunk)
                        )
                    ):
                        session.expunge(span)
                        found[(project, span.day, span.trace_id, span.span_id)] = span
        return found

    def _finish(self, task: Task, outcome: Outcome) -> None:
        now = self.now()
        with self.sessions() as session:
            kept = finish(session, self.owner, task, outcome, now)
            session.commit()
        self._held.pop(task.key, None)
        if not kept:
            metrics.ONLINE_SCORES.labels(task.evaluator, "refused").inc()
            log.info(
                "online score not saved: another worker took the span over",
                extra={"evaluator": task.evaluator, "trace_id": task.trace_id},
            )
            return
        metrics.ONLINE_SCORES.labels(task.evaluator, outcome.state).inc()
        metrics.ONLINE_LAG.labels(task.evaluator).observe(
            max(0.0, (now - task.enqueued_at).total_seconds())
        )

    def _release(self, tasks: Sequence[Task]) -> None:
        with self.sessions() as session:
            release(session, self.owner, tasks)
            session.commit()

    def _renew(self) -> None:
        held = list(self._held.values())
        if not held:
            return
        with self.sessions() as session:
            renew(session, self.owner, held, ttl=self.ttl, now=self.now())
            session.commit()

    async def _heartbeat(self) -> None:
        while True:
            await asyncio.sleep(self.ttl.total_seconds() / 3)
            try:
                await asyncio.to_thread(self._renew)
            except Exception:
                log.warning("could not renew online claims", exc_info=True)

    def publish_backlog(self) -> dict[str, tuple[int, float | None]]:
        """Set the backlog gauges from the queue: one grouped query on the
        queue index, cheap enough to run every few seconds on every worker."""
        self._last_status = self.clock()
        now = self.now()
        with self.sessions() as session:
            found = backlog(session, self.scorers, now)
        for name in self.scorers:
            pending, oldest = found.get(name, (0, None))
            metrics.ONLINE_BACKLOG.labels(name).set(pending)
            metrics.ONLINE_OLDEST.labels(name).set(oldest or 0.0)
        return found


# Status ----------------------------------------------------------------------


def backlog(
    session: Session, evaluators: Collection[str], now: datetime
) -> dict[str, tuple[int, float | None]]:
    """Queued or claimed spans per evaluator, and the age in seconds of the oldest."""
    rows = session.execute(
        select(OnlineScore.evaluator, func.count(), func.min(OnlineScore.enqueued_at))
        .where(
            OnlineScore.state.in_(("pending", "claimed")),
            OnlineScore.evaluator.in_(sorted(evaluators)),
        )
        .group_by(OnlineScore.evaluator)
    )
    return {
        name: (int(n), None if oldest is None else max(0.0, (now - as_utc(oldest)).total_seconds()))
        for name, n, oldest in rows
    }


@dataclass(frozen=True)
class EvaluatorStatus:
    evaluator: str
    sample_rate: float
    pending: int  # queued or claimed
    oldest_pending_seconds: float | None
    today: dict[str, int]  # final states counted for spans scored today
    mean_today: float | None
    budget_usd: float
    spent_usd: float
    reserved_usd: float
    refused_calls: int
    lag_p50_seconds: float | None  # over the latest scores
    lag_p95_seconds: float | None
    lag_sample: int = 0

    def record(self) -> dict[str, Any]:
        return {
            "evaluator": self.evaluator,
            "sample_rate": self.sample_rate,
            "pending": self.pending,
            "oldest_pending_seconds": self.oldest_pending_seconds,
            "today": self.today,
            "mean_today": self.mean_today,
            "budget_usd": self.budget_usd,
            "spent_usd": self.spent_usd,
            "reserved_usd": self.reserved_usd,
            "refused_calls": self.refused_calls,
            "lag_p50_seconds": self.lag_p50_seconds,
            "lag_p95_seconds": self.lag_p95_seconds,
            "lag_sample": self.lag_sample,
        }


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    """Nearest-rank quantile of a sorted, non-empty sequence."""
    rank = max(1, math.ceil(q * len(sorted_values)))
    return sorted_values[rank - 1]


def status(
    session: Session, config: OnlineConfig, ledger: BudgetLedger, now: datetime
) -> list[EvaluatorStatus]:
    """Backlog, today's outcomes, spend and lag for every configured evaluator."""
    midnight = datetime.combine(now.date(), datetime.min.time(), UTC)
    out = []
    for e in config.evaluators:
        pending, oldest_seconds = backlog(session, [e.name], now).get(e.name, (0, None))
        today = {
            state: int(n)
            for state, n in session.execute(
                select(OnlineScore.state, func.count())
                .where(OnlineScore.evaluator == e.name, OnlineScore.scored_at >= midnight)
                .group_by(OnlineScore.state)
            )
        }
        mean = session.scalar(
            select(func.avg(OnlineScore.value)).where(
                OnlineScore.evaluator == e.name,
                OnlineScore.scored_at >= midnight,
                OnlineScore.state == "scored",
            )
        )
        recent = session.execute(
            select(OnlineScore.enqueued_at, OnlineScore.scored_at)
            .where(OnlineScore.evaluator == e.name, OnlineScore.scored_at.is_not(None))
            .order_by(OnlineScore.scored_at.desc())
            .limit(LAG_SAMPLE)
        ).all()
        lags = sorted(
            max(0.0, (as_utc(r.scored_at) - as_utc(r.enqueued_at)).total_seconds()) for r in recent
        )
        spend = ledger.spend(e.name, e.daily_budget_usd, now.date())
        out.append(
            EvaluatorStatus(
                evaluator=e.name,
                sample_rate=e.sample_rate,
                pending=pending,
                oldest_pending_seconds=oldest_seconds,
                today=today,
                mean_today=None if mean is None else float(mean),
                budget_usd=e.daily_budget_usd,
                spent_usd=spend.spent_micros / MICROS,
                reserved_usd=spend.reserved_micros / MICROS,
                refused_calls=spend.refused,
                lag_p50_seconds=_quantile(lags, 0.5) if lags else None,
                lag_p95_seconds=_quantile(lags, 0.95) if lags else None,
                lag_sample=len(lags),
            )
        )
    return out


__all__ = [
    "BudgetExhaustedError",
    "BudgetLedger",
    "BudgetedProvider",
    "BudgetedRegistry",
    "EvaluatorStatus",
    "OnlineConfig",
    "OnlineEvaluator",
    "OnlineScorer",
    "Outcome",
    "SpanFilter",
    "Task",
    "backlog",
    "case_for",
    "claim",
    "cost_bound",
    "enqueue",
    "finish",
    "input_bound",
    "queue_rows",
    "release",
    "renew",
    "sampled_for",
    "status",
    "to_micros",
]
