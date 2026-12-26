"""Run budgets: a cost ledger per project, reserved before every model call.

A project may have two limits (``project_budgets``): a **monthly** one, on
what all of its runs spend in a UTC calendar month, and a default **per-run**
one. A run config may set its own per-run limit (``[options] budget_usd``);
the lower of the two applies. With no limit set, spend is still recorded.

The ledger (``cost_ledger``) has one row per project and month and one per
run, each holding micro-dollars ``spent`` and ``reserved``, the calls made
and the calls refused. Every model call a run makes (its target, judges,
simulated users, attackers and embedders all reach their provider through
:class:`BudgetedRegistry`) works as an online evaluator's call does
(``evalkit.online``):

1. **Reserve** the most the call could cost on both rows, in one transaction:
   each row's UPDATE succeeds only while ``spent + reserved + this call``
   stays within its limit. The month row is always updated before the run
   row, so two transactions never wait on each other in opposite orders; the
   row lock (PostgreSQL) or the write lock (SQLite) makes concurrent
   reservations queue and re-check, so no two of them can both see the last
   of a budget. If either row refuses, the transaction is rolled back and
   nothing is sent.
2. **Settle** after the call: both reservations become what the call cost.
   A call that failed before the provider did any work is refunded; one that
   may have been billed (a timeout, a server error, a cancellation) keeps its
   whole reservation.

A refused call raises :class:`BudgetRefusedError` and marks the case it was
made for. The runner (``evalkit.runner``) then writes nothing for that case,
gives it back with every case not yet started, finishes the cases already in
flight and stops the run as ``paused_budget``, with the limit that refused in
its error. A paused run resumes like an interrupted one (``evalkit run
--resume``, or ``POST /v1/runs/{id}/resume``) once the limit is raised or the
month turns; resuming while the budget is still spent pauses it again at the
first call, before anything is sent.

A process that dies between reserving and settling leaves its reservation
counted: the budget can be under-spent that way, never over-spent.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import math
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from sqlalchemy import update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session, sessionmaker

from evalkit import metrics
from evalkit.db.models import CostLedger, ProjectBudget, utcnow
from evalkit.db.scoped import project_of
from evalkit.errors import InvalidInputError
from evalkit.online import (
    MESSAGE_ALLOWANCE_TOKENS,
    MICROS,
    NOT_BILLED,
    SCHEMA_ALLOWANCE_TOKENS,
    cost_bound,
    input_bound,
    to_micros,
)
from evalkit.pricing import PriceTable, TokenCounts
from evalkit.providers.base import (
    Completion,
    Embeddings,
    ErrorKind,
    Prompt,
    Provider,
    ProviderError,
)
from evalkit.providers.registry import ProviderRegistry
from evalkit.providers.tools import AgentMessage, ToolCompletion, ToolDefinition, ToolProvider

log = logging.getLogger(__name__)

Scope = Literal["month", "run"]
# The most a limit can be: a million dollars, in micro-dollars.
MAX_LIMIT_USD = 1_000_000.0


def usd_to_limit(usd: float) -> int:
    """A limit in whole micro-dollars, rounded down."""
    if not (math.isfinite(usd) and 0 < usd <= MAX_LIMIT_USD):
        raise InvalidInputError(f"a budget is more than $0 and at most ${MAX_LIMIT_USD:,.0f}")
    return math.floor(round(usd * MICROS, 6))


def month_of(seconds: float) -> str:
    """The UTC calendar month ``seconds`` falls in, as ``YYYY-MM``."""
    return datetime.fromtimestamp(seconds, UTC).strftime("%Y-%m")


# Limits ----------------------------------------------------------------------


@dataclass(frozen=True)
class Limits:
    """A project's limits in micro-dollars; None is no limit."""

    monthly_micros: int | None = None
    run_micros: int | None = None

    def as_json(self) -> dict[str, float | None]:
        return {
            "monthly_usd": _usd(self.monthly_micros),
            "run_usd": _usd(self.run_micros),
        }


def _usd(micros: int | None) -> float | None:
    return None if micros is None else micros / MICROS


def get_limits(session: Session) -> Limits:
    row = session.get(ProjectBudget, project_of(session))
    if row is None:
        return Limits()
    return Limits(row.monthly_limit_micros, row.run_limit_micros)


# A limit ``set_limits`` leaves as it is.
KEEP: Any = object()


def set_limits(session: Session, *, monthly_usd: Any = KEEP, run_usd: Any = KEEP) -> Limits:
    """Change the project's limits. A value of None removes that limit; one not
    given is kept. The caller commits."""
    row = session.get(ProjectBudget, project_of(session))
    if row is None:
        row = ProjectBudget(monthly_limit_micros=None, run_limit_micros=None)
        session.add(row)
    if monthly_usd is not KEEP:
        row.monthly_limit_micros = None if monthly_usd is None else usd_to_limit(monthly_usd)
    if run_usd is not KEEP:
        row.run_limit_micros = None if run_usd is None else usd_to_limit(run_usd)
    row.updated_at = utcnow()
    session.flush()
    return Limits(row.monthly_limit_micros, row.run_limit_micros)


def run_limit(limits: Limits, own_usd: float | None) -> int | None:
    """The limit a run is held to: the lower of the project's per-run limit and
    the run's own."""
    own = None if own_usd is None else usd_to_limit(own_usd)
    candidates = [m for m in (limits.run_micros, own) if m is not None]
    return min(candidates) if candidates else None


# The ledger ------------------------------------------------------------------


@dataclass(frozen=True)
class Balance:
    scope: Scope
    key: str
    limit_micros: int | None
    spent_micros: int
    reserved_micros: int
    calls: int
    refused: int

    def as_json(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "key": self.key,
            "limit_usd": _usd(self.limit_micros),
            "spent_usd": self.spent_micros / MICROS,
            "reserved_usd": self.reserved_micros / MICROS,
            "calls": self.calls,
            "refused": self.refused,
        }


def balance(session: Session, scope: Scope, key: str, limit: int | None) -> Balance:
    row = session.get(CostLedger, (project_of(session), scope, key))
    if row is None:
        return Balance(scope, key, limit, 0, 0, 0, 0)
    return Balance(scope, key, limit, row.spent_micros, row.reserved_micros, row.calls, row.refused)


@dataclass(frozen=True)
class Reservation:
    """A reservation made: the month it was charged to, how much, and whether
    any limit applied (with none, a call may also use what cannot be bounded,
    such as server-side fallbacks)."""

    month: str
    micros: int
    limited: bool


@dataclass(frozen=True)
class Refusal:
    """Which limit refused a reservation."""

    scope: Scope
    limit_micros: int

    def message(self) -> str:
        what = "monthly budget" if self.scope == "month" else "run budget"
        return f"the {what} of ${self.limit_micros / MICROS:g} is spent"


class Ledger:
    """Reservations and settlements on a project's month row and a run's row."""

    def __init__(self, sessions: sessionmaker[Session], clock: Callable[[], float] = time.time):
        self.sessions = sessions
        self.clock = clock

    def reserve(
        self, run_id: str, run_limit: int | None, micros: int | None
    ) -> Reservation | Refusal:
        """Reserve ``micros`` on this month's row and the run's. Returns the
        reservation (settle against its month), or the limit that refused.
        ``micros`` is None for a call whose cost cannot be bounded (a model with
        no price): it is recorded at nothing reserved where no limit applies,
        and refused with an error where one does."""
        month = month_of(self.clock())
        stamp = utcnow()
        with self.sessions() as session:
            insert = pg_insert if session.get_bind().dialect.name == "postgresql" else sqlite_insert
            for scope, key in (("month", month), ("run", run_id)):
                session.execute(
                    insert(CostLedger)
                    .values(
                        scope=scope,
                        key=key,
                        spent_micros=0,
                        reserved_micros=0,
                        calls=0,
                        refused=0,
                        updated_at=stamp,
                    )
                    .on_conflict_do_nothing()
                )
            monthly = get_limits(session).monthly_micros
            limited = monthly is not None or run_limit is not None
            if micros is None and limited:
                session.rollback()
                raise InvalidInputError(
                    "a model with no price cannot be called under a budget, since its cost "
                    "cannot be bounded; add it to EVALKIT_PRICES_FILE"
                )
            amount = micros or 0
            if not self._take(session, "month", month, monthly, micros=amount, stamp=stamp):
                self._refused(session, "month", month, stamp)
                session.commit()
                return Refusal("month", monthly or 0)
            if not self._take(session, "run", run_id, run_limit, micros=amount, stamp=stamp):
                # Undo the month's reservation in the same transaction, so no
                # other reservation ever sees it.
                session.execute(
                    update(CostLedger)
                    .where(CostLedger.scope == "month", CostLedger.key == month)
                    .values(
                        reserved_micros=CostLedger.reserved_micros - amount,
                        calls=CostLedger.calls - 1,
                    )
                    .execution_options(synchronize_session=False)
                )
                self._refused(session, "run", run_id, stamp)
                session.commit()
                return Refusal("run", run_limit or 0)
            session.commit()
            return Reservation(month, amount, limited)

    @staticmethod
    def _refused(session: Session, scope: str, key: str, stamp: datetime) -> None:
        session.execute(
            update(CostLedger)
            .where(CostLedger.scope == scope, CostLedger.key == key)
            .values(refused=CostLedger.refused + 1, updated_at=stamp)
            .execution_options(synchronize_session=False)
        )

    @staticmethod
    def _take(
        session: Session,
        scope: str,
        key: str,
        limit: int | None,
        *,
        micros: int,
        stamp: datetime,
    ) -> bool:
        query = update(CostLedger).where(CostLedger.scope == scope, CostLedger.key == key)
        if limit is not None:
            # Evaluated on the latest row version under the row or write lock.
            query = query.where(
                CostLedger.spent_micros + CostLedger.reserved_micros + micros <= limit
            )
        taken = session.execute(
            query.values(
                reserved_micros=CostLedger.reserved_micros + micros,
                calls=CostLedger.calls + 1,
                updated_at=stamp,
            ).execution_options(synchronize_session=False)
        ).rowcount  # type: ignore[attr-defined]
        return bool(taken)

    def settle(self, run_id: str, month: str, reserved: int, spent: int) -> None:
        """Replace a reservation made in ``month`` by what the call cost. A
        negative ``spent`` with no reservation refunds an earlier charge."""
        stamp = utcnow()
        with self.sessions() as session:
            for scope, key in (("month", month), ("run", run_id)):
                session.execute(
                    update(CostLedger)
                    .where(CostLedger.scope == scope, CostLedger.key == key)
                    .values(
                        reserved_micros=CostLedger.reserved_micros - reserved,
                        spent_micros=CostLedger.spent_micros + spent,
                        updated_at=stamp,
                    )
                    .execution_options(synchronize_session=False)
                )
            session.commit()


# Calls -----------------------------------------------------------------------


@dataclass
class CaseSpend:
    """What one case's model calls did, read by the runner after the case."""

    refusal: Refusal | None = None
    spent_micros: int = 0


_CASE: contextvars.ContextVar[CaseSpend | None] = contextvars.ContextVar(
    "evalkit_case_spend", default=None
)


def track_case() -> CaseSpend:
    """Start recording the calls made from this context (one case)."""
    spend = CaseSpend()
    _CASE.set(spend)
    return spend


class BudgetRefusedError(ProviderError):
    def __init__(self, refusal: Refusal, provider: str) -> None:
        super().__init__(refusal.message(), kind=ErrorKind.BUDGET, provider=provider)
        self.refusal = refusal


class RunAccount:
    """One run's side of the ledger: reserve and settle in a worker thread."""

    def __init__(self, ledger: Ledger, run_id: str, limit_micros: int | None) -> None:
        self.ledger = ledger
        self.run_id = run_id
        self.limit_micros = limit_micros
        # The first refusal this process met, for the run's error.
        self.refusal: Refusal | None = None

    async def reserve(self, micros: int | None, provider: str) -> Reservation:
        got = await asyncio.to_thread(self.ledger.reserve, self.run_id, self.limit_micros, micros)
        if isinstance(got, Refusal):
            if self.refusal is None:
                self.refusal = got
            case = _CASE.get()
            if case is not None and case.refusal is None:
                case.refusal = got
            metrics.RUN_BUDGET_REFUSALS.labels(got.scope).inc()
            raise BudgetRefusedError(got, provider)
        return got

    async def settle(self, month: str, reserved: int, spent: int) -> None:
        case = _CASE.get()
        if case is not None:
            case.spent_micros += spent
        # Shielded: a cancelled caller must still turn its reservation into spend.
        await asyncio.shield(
            asyncio.to_thread(self.ledger.settle, self.run_id, month, reserved, spent)
        )

    async def paid[T](
        self, bound: int | None, provider: str, call: Callable[[bool], Awaitable[Any]]
    ) -> T:
        """Reserve ``bound``, make ``call`` (told whether a limit applies) and
        settle at what it cost."""
        held = await self.reserve(bound, provider)
        reserved = held.micros
        try:
            answer = await call(held.limited)
        except ProviderError as exc:
            await self.settle(held.month, reserved, 0 if exc.kind in NOT_BILLED else reserved)
            raise
        except BaseException:
            # Unknown outcome (cancelled, or a bug): it may have been billed.
            await self.settle(held.month, reserved, reserved)
            raise
        actual = to_micros(answer.usage.cost_usd)
        if held.limited and actual > reserved:
            log.warning(
                "a model call cost more than its bound",
                extra={"run_id": self.run_id, "bound": reserved, "actual": actual},
            )
        await self.settle(held.month, reserved, actual)
        result: T = answer
        return result

    async def paid_whole[T](self, held: Reservation, call: Callable[[], Awaitable[Any]]) -> T:
        """Make ``call`` under a reservation already made, and charge all of it
        unless the call failed before any work was done. For a batch, whose
        answers are read much later: a :meth:`settle` refunds the rest then."""
        try:
            answer: T = await call()
        except ProviderError as exc:
            await self.settle(held.month, held.micros, 0 if exc.kind in NOT_BILLED else held.micros)
            raise
        except BaseException:
            await self.settle(held.month, held.micros, held.micros)
            raise
        await self.settle(held.month, held.micros, held.micros)
        return answer


def _bound(prices: PriceTable, model: str, input_tokens: int, output_tokens: int) -> int | None:
    """The most a call can cost in micro-dollars, or None for a model with no price."""
    try:
        return to_micros(cost_bound(prices, model, input_tokens, output_tokens))
    except InvalidInputError:
        return None


def call_bound(
    prices: PriceTable, model: str, prompt: Prompt, system: str, max_tokens: int
) -> int | None:
    """The most one completion can cost, in micro-dollars (None: no price)."""
    return _bound(prices, model, input_bound(prompt, system), max_tokens)


class BudgetedProvider:
    """A provider whose every call is reserved on the run's ledger first."""

    def __init__(self, inner: Provider, account: RunAccount) -> None:
        self.inner = inner
        self.account = account
        self.name = inner.name
        self.prices = inner.prices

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
        bound = _bound(self.prices, model, input_bound(prompt, system, output_schema), max_tokens)

        async def call(limited: bool) -> Completion:
            return await self.inner.complete(
                model=model,
                prompt=prompt,
                system=system,
                max_tokens=max_tokens,
                effort=effort,
                output_schema=output_schema,
                # A fallback answer is billed on top of the refused one, outside
                # the bound: under a limit, the refusal is the answer.
                fallbacks=fallbacks and not limited,
            )

        return await self.account.paid(bound, self.name, call)

    async def embed(self, *, model: str, texts: Sequence[str]) -> Embeddings:
        tokens = sum(len(t.encode("utf-8")) + MESSAGE_ALLOWANCE_TOKENS for t in texts)
        bound = _bound(self.prices, model, tokens, 0)

        async def call(limited: bool) -> Embeddings:
            return await self.inner.embed(model=model, texts=texts)

        return await self.account.paid(bound, self.name, call)

    async def count_tokens(self, *, model: str, prompt: str, system: str = "") -> int:
        return await self.inner.count_tokens(model=model, prompt=prompt, system=system)

    def price(self, model: str, tokens: TokenCounts, *, batch: bool = False) -> float:
        return self.inner.price(model, tokens, batch=batch)

    def classify_error(self, exc: BaseException) -> ProviderError:
        return self.inner.classify_error(exc)

    async def aclose(self) -> None:
        """The wrapped client belongs to the registry it came from."""


def tools_bound(
    prices: PriceTable,
    model: str,
    *,
    messages: Sequence[AgentMessage],
    tools: Sequence[ToolDefinition],
    system: str,
    max_tokens: int,
) -> int | None:
    """The most one tool-loop reply can cost: the transcript as canonical JSON
    (every field that reaches the model, reasoning blocks included) and the
    tool definitions counted a token per byte, with a message allowance each
    and the schema allowance once for the provider's tool-use instructions."""
    tokens = len(system.encode("utf-8")) + MESSAGE_ALLOWANCE_TOKENS + SCHEMA_ALLOWANCE_TOKENS
    for message in messages:
        text = json.dumps(message.to_json(), ensure_ascii=False)
        tokens += len(text.encode("utf-8")) + MESSAGE_ALLOWANCE_TOKENS
    for tool in tools:
        text = json.dumps(
            {"name": tool.name, "description": tool.description, "schema": tool.input_schema},
            ensure_ascii=False,
        )
        tokens += len(text.encode("utf-8")) + MESSAGE_ALLOWANCE_TOKENS
    return _bound(prices, model, tokens, max_tokens)


class BudgetedToolProvider(BudgetedProvider):
    """A budgeted provider whose client can also call tools."""

    def __init__(self, inner: Provider, account: RunAccount) -> None:
        super().__init__(inner, account)
        if not isinstance(inner, ToolProvider):
            raise TypeError(f"provider {inner.name} cannot call tools")
        self.tool_client: ToolProvider = inner

    async def complete_tools(
        self,
        *,
        model: str,
        messages: Sequence[AgentMessage],
        tools: Sequence[ToolDefinition],
        system: str = "",
        max_tokens: int = 4096,
        effort: str = "medium",
        fallbacks: bool = True,
    ) -> ToolCompletion:
        bound = tools_bound(
            self.prices, model, messages=messages, tools=tools, system=system, max_tokens=max_tokens
        )

        async def call(limited: bool) -> ToolCompletion:
            return await self.tool_client.complete_tools(
                model=model,
                messages=messages,
                tools=tools,
                system=system,
                max_tokens=max_tokens,
                effort=effort,
                fallbacks=fallbacks and not limited,
            )

        return await self.account.paid(bound, self.name, call)


class BudgetedRegistry(ProviderRegistry):
    """The providers a run may call, each one reserving on the run's ledger."""

    def __init__(self, inner: ProviderRegistry, account: RunAccount) -> None:
        # Deliberately not ProviderRegistry.__init__: every lookup is delegated.
        self.inner = inner
        self.account = account
        self.configs = inner.configs
        self.prices = inner.prices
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
            inner = self.inner.get(name)
            kind = BudgetedToolProvider if isinstance(inner, ToolProvider) else BudgetedProvider
            wrapped = kind(inner, self.account)
            self._wrapped[name] = wrapped
        return wrapped

    async def aclose(self) -> None:
        """The wrapped clients belong to ``inner``."""


def unwrap(provider: Provider) -> Provider:
    """The client behind a budgeted provider (the batch API needs Claude's own)."""
    return provider.inner if isinstance(provider, BudgetedProvider) else provider


# Reports ---------------------------------------------------------------------


@dataclass(frozen=True)
class ProjectSpend:
    limits: Limits
    month: Balance

    def as_json(self) -> dict[str, Any]:
        return {"limits": self.limits.as_json(), "month": self.month.as_json()}


MONTH = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def project_spend(session: Session, month: str | None = None) -> ProjectSpend:
    if month is not None and not MONTH.fullmatch(month):
        raise InvalidInputError(f"month {month!r}: YYYY-MM")
    limits = get_limits(session)
    key = month or month_of(time.time())
    return ProjectSpend(limits, balance(session, "month", key, limits.monthly_micros))


def run_spend(session: Session, run_id: str, own_usd: float | None) -> Balance:
    return balance(session, "run", run_id, run_limit(get_limits(session), own_usd))


__all__ = [
    "KEEP",
    "MAX_LIMIT_USD",
    "MICROS",
    "Balance",
    "BudgetRefusedError",
    "BudgetedProvider",
    "BudgetedRegistry",
    "BudgetedToolProvider",
    "CaseSpend",
    "Ledger",
    "Limits",
    "ProjectSpend",
    "Refusal",
    "Reservation",
    "RunAccount",
    "call_bound",
    "get_limits",
    "month_of",
    "project_spend",
    "run_limit",
    "run_spend",
    "set_limits",
    "to_micros",
    "tools_bound",
    "track_case",
    "unwrap",
    "usd_to_limit",
]
