"""Judge calls with mixed outcomes for budget race tests, shared by the SQLite
tests in ``tests/test_budget_races.py`` and the PostgreSQL ones in
``tests/e2e/test_online_postgres.py``."""

from __future__ import annotations

import asyncio
import threading
from datetime import date
from typing import Any

from evalkit.online import (
    MICROS,
    BudgetedProvider,
    BudgetExhaustedError,
    BudgetLedger,
    OnlineEvaluator,
    cost_bound,
    input_bound,
    to_micros,
)
from evalkit.pricing import PriceTable, TokenCounts
from evalkit.providers.base import Completion, ErrorKind, ProviderError
from evalkit.targets.base import Usage

PRICES = PriceTable()
MODEL = "claude-haiku-5-5"
MAX_TOKENS = 256


def bound_for(prompt: str) -> int:
    return to_micros(cost_bound(PRICES, MODEL, input_bound(prompt), MAX_TOKENS))


def answered_cost(prompt: str) -> int:
    """What an answered call costs: a fraction of its bound that depends on the prompt."""
    return to_micros(PRICES.cost(MODEL, TokenCounts(input_tokens=len(prompt), output_tokens=40)))


class Mixed:
    """A provider double whose outcome is chosen by the prompt's first word."""

    name = "anthropic"

    def __init__(self) -> None:
        self.prices = PRICES
        self.sent: list[str] = []
        self.release = asyncio.Event()

    async def complete(self, *, prompt: Any, model: str, **kw: Any) -> Completion:
        self.sent.append(prompt)
        await asyncio.sleep(0)  # let the other calls interleave
        kind = prompt.split()[0]
        if kind == "ok":
            cost = answered_cost(prompt) / MICROS
            return Completion("{}", "end_turn", Usage(len(prompt), 40, cost_usd=cost), model)
        if kind == "billed":
            raise ProviderError("timed out", kind=ErrorKind.TIMEOUT, provider=self.name)
        if kind == "unbilled":
            raise ProviderError("slow down", kind=ErrorKind.RATE_LIMITED, provider=self.name)
        if kind == "bug":
            raise RuntimeError("a bug in the client")
        await self.release.wait()  # "hang": cancelled by the test
        raise AssertionError("unreachable")

    async def embed(self, **kw: Any) -> Any:
        raise NotImplementedError

    async def count_tokens(self, **kw: Any) -> int:
        return 0

    def price(self, model: str, tokens: TokenCounts, *, batch: bool = False) -> float:
        return PRICES.cost(model, tokens)

    def classify_error(self, exc: BaseException) -> ProviderError:
        return ProviderError(str(exc), kind=ErrorKind.UNKNOWN, provider=self.name)

    async def aclose(self) -> None:
        pass


def evaluator(name: str, budget: float) -> OnlineEvaluator:
    return OnlineEvaluator.model_validate(
        {
            "name": name,
            "sample_rate": 1.0,
            "daily_budget_usd": budget,
            "scorer": {"type": "judge", "rubric": "Helpful?", "max_tokens": MAX_TOKENS},
        }
    )


KINDS = ("ok", "billed", "unbilled", "bug", "hang")


def prompts(count: int) -> list[str]:
    """Prompts of every outcome, of different lengths so the bounds differ."""
    return [f"{KINDS[i % 5]} {'x' * (40 + 37 * i % 300)}" for i in range(count)]


def expected_spend(prompt: str) -> int:
    kind = prompt.split(maxsplit=1)[0]
    if kind == "ok":
        return answered_cost(prompt)
    if kind == "unbilled":
        return 0
    return bound_for(prompt)  # may have been billed: the whole reservation is kept


class Sampler:
    """Reads the budget row in a loop and keeps the largest committed total."""

    def __init__(self, ledger: BudgetLedger, name: str, budget: float, day: date) -> None:
        self.ledger, self.name, self.budget, self.day = ledger, name, budget, day
        self.peak = 0
        self.reads = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run)

    def run(self) -> None:
        while not self.stop.is_set():
            s = self.ledger.spend(self.name, self.budget, self.day)
            self.peak = max(self.peak, s.spent_micros + s.reserved_micros)
            self.reads += 1

    def __enter__(self) -> Sampler:
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop.set()
        self.thread.join()


async def call_all(provider: BudgetedProvider, inner: Mixed, texts: list[str]) -> dict[str, str]:
    """Every prompt at once; hanging calls are cancelled once the rest are done.
    Returns each prompt's outcome as the caller saw it."""

    async def one(text: str) -> str:
        try:
            await provider.complete(model=MODEL, prompt=text, max_tokens=MAX_TOKENS)
        except BudgetExhaustedError:
            return "refused"
        except ProviderError as exc:
            return exc.kind.value
        except RuntimeError:
            return "bug"
        return "answered"

    tasks = {text: asyncio.create_task(one(text)) for text in texts}
    hanging = [t for text, t in tasks.items() if text.startswith("hang")]
    others = [t for t in tasks.values() if t not in hanging]
    await asyncio.gather(*others)
    # A hanging call is either still waiting (it was admitted) or done (refused).
    while sum(text in inner.sent for text in tasks if text.startswith("hang")) < sum(
        not t.done() for t in hanging
    ):
        await asyncio.sleep(0.001)
    for t in hanging:
        t.cancel()
    out: dict[str, str] = {}
    for text, t in tasks.items():
        try:
            out[text] = await t
        except asyncio.CancelledError:
            out[text] = "cancelled"
    return out
