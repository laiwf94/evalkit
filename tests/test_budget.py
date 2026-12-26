"""Run budgets (``evalkit.budget``): the ledger, the budgeted provider, runs
that pause at a limit and resume, the CLI and the API.

Costs are worked out from the price table the same way the code does, so
every expected number is exact: an answered call costs ``ANSWER`` (100 input
and 20 output tokens on the default model) and reserves ``BOUND`` first.
"""

from __future__ import annotations

import asyncio
import io
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx2
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from evalkit import budget, cli
from evalkit.api import BodyLimit, create_app
from evalkit.budget import (
    BudgetedRegistry,
    BudgetRefusedError,
    Ledger,
    Refusal,
    Reservation,
    RunAccount,
)
from evalkit.config import Settings
from evalkit.datasets import Case, import_dataset
from evalkit.db.models import CachedResponse, CostLedger, Result
from evalkit.db.scoped import scoped_sessions
from evalkit.errors import InvalidInputError
from evalkit.online import MICROS, to_micros
from evalkit.pricing import PriceTable, TokenCounts
from evalkit.providers.base import Completion, ErrorKind, ProviderError
from evalkit.providers.registry import ProviderRegistry
from evalkit.providers.tools import AgentMessage, ToolCompletion, ToolDefinition
from evalkit.report import summarize
from evalkit.runner import Runner
from evalkit.runspec import RunConfig
from evalkit.targets.base import Usage
from tests.fake_anthropic import FakeAnthropic, json_reply, message

PRICES = PriceTable()
MODEL = "claude-opus-5-5"
TEMPLATE = "Echo: {{q}}"
SYSTEM = "Repeat the value."
MAX_TOKENS = 64
ANSWER = to_micros(PRICES.cost(MODEL, TokenCounts(input_tokens=100, output_tokens=20)))
# Every case's prompt is "Echo: aN" with N one digit, so every bound is the same.
_bound = budget.call_bound(PRICES, MODEL, "Echo: a0", SYSTEM, MAX_TOKENS)
assert _bound is not None
BOUND: int = _bound
JUNE = datetime(2027, 6, 30, 23, 59, tzinfo=UTC).timestamp()
JULY = datetime(2027, 7, 1, 0, 0, tzinfo=UTC).timestamp()


def usd(micros: int) -> float:
    return micros / MICROS


class Clock:
    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def row(sessions: sessionmaker[Session], scope: str, key: str) -> CostLedger | None:
    with sessions() as s:
        return s.scalars(
            select(CostLedger).where(CostLedger.scope == scope, CostLedger.key == key)
        ).one_or_none()


# Limits ----------------------------------------------------------------------


def test_limits_are_set_kept_and_removed(sessions: sessionmaker[Session]) -> None:
    with sessions() as s:
        assert budget.get_limits(s) == budget.Limits()
        assert budget.set_limits(s, monthly_usd=50) == budget.Limits(50 * MICROS, None)
        assert budget.set_limits(s, run_usd=2.5) == budget.Limits(50 * MICROS, 2_500_000)
        s.commit()
    with sessions() as s:
        assert budget.get_limits(s).as_json() == {"monthly_usd": 50.0, "run_usd": 2.5}
        assert budget.set_limits(s, monthly_usd=None) == budget.Limits(None, 2_500_000)


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), 1_000_001])
def test_a_limit_must_be_positive_and_bounded(bad: float) -> None:
    with pytest.raises(InvalidInputError):
        budget.usd_to_limit(bad)


def test_a_run_is_held_to_the_lower_limit() -> None:
    project = budget.Limits(run_micros=5 * MICROS)
    assert budget.run_limit(budget.Limits(), None) is None
    assert budget.run_limit(project, None) == 5 * MICROS
    assert budget.run_limit(project, 2.0) == 2 * MICROS
    assert budget.run_limit(project, 9.0) == 5 * MICROS
    assert budget.run_limit(budget.Limits(), 0.000_001_9) == 1  # rounded down


def test_month_of_is_the_utc_month() -> None:
    assert budget.month_of(JUNE) == "2027-06"
    assert budget.month_of(JULY) == "2027-07"


# The ledger ------------------------------------------------------------------


def test_reservations_stop_at_the_monthly_limit_and_the_month_turns(
    sessions: sessionmaker[Session],
) -> None:
    clock = Clock(JUNE)
    ledger = Ledger(sessions, clock)
    with sessions() as s:
        budget.set_limits(s, monthly_usd=usd(100))
        s.commit()
    first = ledger.reserve("r1", None, 60)
    assert first == Reservation("2027-06", 60, limited=True)
    assert ledger.reserve("r2", None, 41) == Refusal("month", 100)
    assert ledger.reserve("r2", None, 40) == Reservation("2027-06", 40, limited=True)
    # Settled below the reservation: the difference is free again.
    ledger.settle("r1", "2027-06", 60, 25)
    assert ledger.reserve("r1", None, 35) == Reservation("2027-06", 35, limited=True)
    june = row(sessions, "month", "2027-06")
    assert june is not None
    assert (june.spent_micros, june.reserved_micros, june.calls, june.refused) == (25, 75, 3, 1)
    clock.now = JULY
    assert ledger.reserve("r2", None, 100) == Reservation("2027-07", 100, limited=True)
    # A reservation made in June is settled against June, whenever it ends.
    ledger.settle("r1", "2027-06", 35, 35)
    june = row(sessions, "month", "2027-06")
    assert june is not None
    assert (june.spent_micros, june.reserved_micros) == (60, 40)


def test_a_run_refusal_leaves_the_month_untouched(sessions: sessionmaker[Session]) -> None:
    ledger = Ledger(sessions, Clock(JUNE))
    with sessions() as s:
        budget.set_limits(s, monthly_usd=usd(1000))
        s.commit()
    assert ledger.reserve("r1", 50, 50) == Reservation("2027-06", 50, limited=True)
    assert ledger.reserve("r1", 50, 1) == Refusal("run", 50)
    month, run = row(sessions, "month", "2027-06"), row(sessions, "run", "r1")
    assert month is not None
    assert run is not None
    assert (month.reserved_micros, month.calls, month.refused) == (50, 1, 0)
    assert (run.reserved_micros, run.calls, run.refused) == (50, 1, 1)


def test_spend_is_recorded_without_limits(sessions: sessionmaker[Session]) -> None:
    ledger = Ledger(sessions, Clock(JUNE))
    held = ledger.reserve("r1", None, 10**12)
    assert held == Reservation("2027-06", 10**12, limited=False)
    ledger.settle("r1", held.month, held.micros, 7)
    # A model with no price cannot be bounded: recorded at nothing reserved.
    assert ledger.reserve("r1", None, None) == Reservation("2027-06", 0, limited=False)
    run = row(sessions, "run", "r1")
    assert run is not None
    assert (run.spent_micros, run.reserved_micros, run.calls) == (7, 0, 2)


def test_an_unpriced_call_is_refused_under_a_limit(sessions: sessionmaker[Session]) -> None:
    ledger = Ledger(sessions, Clock(JUNE))
    with pytest.raises(InvalidInputError, match="no price"):
        ledger.reserve("r1", 100, None)
    assert row(sessions, "run", "r1") is None


def test_each_project_has_its_own_ledger(engine: Any, sessions: sessionmaker[Session]) -> None:
    from evalkit.projects import create_project

    with sessions() as s:
        create_project(s, "other")
        budget.set_limits(s, monthly_usd=usd(10))
        s.commit()
    other = scoped_sessions(engine, "other")
    assert Ledger(sessions, Clock(JUNE)).reserve("r1", None, 10) == Reservation(
        "2027-06", 10, limited=True
    )
    assert Ledger(sessions, Clock(JUNE)).reserve("r1", None, 1) == Refusal("month", 10)
    # The other project has no limit and its own rows.
    assert Ledger(other, Clock(JUNE)).reserve("r1", None, 10**6) == Reservation(
        "2027-06", 10**6, limited=False
    )
    with other() as s:
        assert budget.project_spend(s, "2027-06").month.spent_micros == 0
        assert budget.project_spend(s, "2027-06").month.reserved_micros == 10**6


def test_project_spend_checks_the_month(sessions: sessionmaker[Session]) -> None:
    with sessions() as s, pytest.raises(InvalidInputError, match="YYYY-MM"):
        budget.project_spend(s, "2027-13")


# The budgeted provider -------------------------------------------------------


class Scripted:
    """A provider double that answers, or fails, as told."""

    name = "anthropic"

    def __init__(self, *outcomes: Any) -> None:
        self.prices = PRICES
        self.outcomes = list(outcomes)
        self.sent: list[dict[str, Any]] = []

    async def complete(self, **kw: Any) -> Completion:
        self.sent.append(kw)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return Completion("ok", "end_turn", Usage(100, 20, cost_usd=outcome / MICROS), MODEL)

    async def complete_tools(self, **kw: Any) -> ToolCompletion:
        self.sent.append(kw)
        cost = self.outcomes.pop(0)
        return ToolCompletion("done", (), "end_turn", Usage(1, 1, cost_usd=cost / MICROS), MODEL)

    async def embed(self, **kw: Any) -> Any:
        raise ProviderError("no embeddings", kind=ErrorKind.UNSUPPORTED, provider=self.name)

    async def count_tokens(self, **kw: Any) -> int:
        return 3

    def price(self, model: str, tokens: TokenCounts, *, batch: bool = False) -> float:
        return PRICES.cost(model, tokens, batch=batch)

    def classify_error(self, exc: BaseException) -> ProviderError:
        return ProviderError(str(exc), kind=ErrorKind.SERVER, provider=self.name)

    async def aclose(self) -> None:
        pass


def account(sessions: sessionmaker[Session], limit: int | None = None) -> RunAccount:
    return RunAccount(Ledger(sessions, Clock(JUNE)), "r1", limit)


def registry(inner: Any, acct: RunAccount) -> BudgetedRegistry:
    base = ProviderRegistry({}, Settings().price_book(), claude=inner)
    return BudgetedRegistry(base, acct)


async def call(provider: Any) -> Completion:
    result: Completion = await provider.complete(
        model=MODEL, prompt="Echo: a0", system=SYSTEM, max_tokens=MAX_TOKENS
    )
    return result


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("outcome", "spent"),
    [
        (ProviderError("slow down", kind=ErrorKind.RATE_LIMITED, provider="x"), 0),
        (ProviderError("timed out", kind=ErrorKind.TIMEOUT, provider="x"), BOUND),
        (RuntimeError("a bug"), BOUND),
    ],
)
async def test_failed_calls_are_refunded_only_when_nothing_was_billed(
    sessions: sessionmaker[Session], outcome: BaseException, spent: int
) -> None:
    acct = account(sessions)
    provider = registry(Scripted(outcome), acct).get("anthropic")
    with pytest.raises(type(outcome)):
        await call(provider)
    run = row(sessions, "run", "r1")
    assert run is not None
    assert (run.spent_micros, run.reserved_micros) == (spent, 0)


@pytest.mark.anyio
async def test_a_cancelled_call_keeps_its_reservation(sessions: sessionmaker[Session]) -> None:
    acct = account(sessions)
    started = asyncio.Event()

    class Hanging(Scripted):
        async def complete(self, **kw: Any) -> Completion:
            started.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    task = asyncio.ensure_future(call(registry(Hanging(), acct).get("anthropic")))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    run = row(sessions, "run", "r1")
    assert run is not None
    assert (run.spent_micros, run.reserved_micros) == (BOUND, 0)


@pytest.mark.anyio
async def test_fallbacks_are_kept_without_a_limit_and_dropped_under_one(
    sessions: sessionmaker[Session],
) -> None:
    free = Scripted(ANSWER)
    await call(registry(free, account(sessions)).get("anthropic"))
    assert free.sent[0]["fallbacks"] is True
    held = Scripted(ANSWER)
    provider = registry(held, account(sessions, 10 * BOUND)).get("anthropic")
    await call(provider)
    assert held.sent[0]["fallbacks"] is False
    # A refused call is never sent, and tells the case it was made for.
    tight = registry(Scripted(), RunAccount(Ledger(sessions, Clock(JUNE)), "r2", BOUND - 1))
    spend = budget.track_case()
    with pytest.raises(BudgetRefusedError) as refused:
        await call(tight.get("anthropic"))
    assert refused.value.kind is ErrorKind.BUDGET
    assert spend.refusal == Refusal("run", BOUND - 1)
    assert "run budget of $" in str(refused.value)


@pytest.mark.anyio
async def test_tool_calls_and_embeddings_are_budgeted(sessions: sessionmaker[Session]) -> None:
    acct = account(sessions, 10**9)
    inner = Scripted(123)
    provider = registry(inner, acct).get("anthropic")
    assert isinstance(provider, budget.BudgetedToolProvider)
    messages = [AgentMessage("user", "find the order")]
    tools = [ToolDefinition("lookup", "find an order", {"type": "object"})]
    reply = await provider.complete_tools(
        model=MODEL, messages=messages, tools=tools, max_tokens=MAX_TOKENS
    )
    assert reply.text == "done"
    assert inner.sent[0]["fallbacks"] is False
    bound = budget.tools_bound(
        PRICES, MODEL, messages=messages, tools=tools, system="", max_tokens=MAX_TOKENS
    )
    assert bound is not None
    assert bound > to_micros(
        PRICES.cost(MODEL, TokenCounts(input_tokens=0, output_tokens=MAX_TOKENS))
    )
    with pytest.raises(ProviderError, match="no embeddings"):
        await provider.embed(model=MODEL, texts=["a", "b"])
    run = row(sessions, "run", "r1")
    assert run is not None
    assert (run.spent_micros, run.reserved_micros, run.calls) == (123, 0, 2)
    assert await provider.count_tokens(model=MODEL, prompt="x") == 3
    assert provider.price(MODEL, TokenCounts(input_tokens=1)) == PRICES.cost(
        MODEL, TokenCounts(input_tokens=1)
    )
    assert budget.unwrap(provider) is inner


def test_a_provider_without_tools_is_not_offered_as_one(sessions: sessionmaker[Session]) -> None:
    class Plain(Scripted):
        complete_tools = None  # type: ignore[assignment]

    with pytest.raises(TypeError, match="cannot call tools"):
        budget.BudgetedToolProvider(Plain(), account(sessions))


# Runs ------------------------------------------------------------------------


@pytest.fixture
def cases(sessions: sessionmaker[Session]) -> list[Case]:
    items = [Case(id=f"case {i}", input={"q": f"a{i}"}, expected=f"a{i}") for i in range(10)]
    with sessions() as s:
        import_dataset(s, "qa", items)
        s.commit()
    return items


def echo(body: dict[str, Any]) -> httpx2.Response:
    answer = body["messages"][-1]["content"].split(": ")[-1]
    return json_reply(message(answer))


def run_config(scorers: list[dict[str, Any]] | None = None, **options: Any) -> RunConfig:
    return RunConfig.model_validate(
        {
            "dataset": {"name": "qa"},
            "target": {
                "type": "prompt",
                "template": TEMPLATE,
                "system": SYSTEM,
                "max_tokens": MAX_TOKENS,
            },
            "scorers": scorers or [{"type": "exact"}],
            "options": {"concurrency": 1, "retry": {"base_delay": 0}, **options},
        }
    )


def fake_runner(sessions: sessionmaker[Session], fake: FakeAnthropic) -> Runner:
    return Runner(sessions, Settings(), claude=fake.client())


def results(sessions: sessionmaker[Session], run_id: str) -> list[Result]:
    with sessions() as s:
        return list(s.scalars(select(Result).where(Result.run_id == run_id)))


def test_a_run_pauses_at_its_budget_and_resumes_when_it_is_raised(
    sessions: sessionmaker[Session], cases: list[Case]
) -> None:
    fake = FakeAnthropic()
    fake.default = echo
    runner = fake_runner(sessions, fake)
    # Room for four answers: the fifth reservation (4 answers + 1 bound) does not fit.
    with sessions() as s:
        budget.set_limits(s, run_usd=usd(3 * ANSWER + BOUND))
        s.commit()
    run = runner.create_run(run_config())
    report = asyncio.run(runner.execute(run.id))
    assert report.status == "paused_budget"
    assert len(fake.requests) == 4
    saved = results(sessions, run.id)
    assert len(saved) == 4
    assert all(r.status == "ok" for r in saved)
    with sessions() as s:
        summary = summarize(s, run.id)
    assert summary.status == "paused_budget"
    assert summary.error.startswith("paused: the run budget of $")
    assert summary.error.endswith("raise it and resume the run")
    ledger = row(sessions, "run", run.id)
    assert ledger is not None
    assert (ledger.spent_micros, ledger.reserved_micros, ledger.calls, ledger.refused) == (
        4 * ANSWER,
        0,
        4,
        1,
    )
    # Resuming at the same limit sends nothing and pauses again.
    assert asyncio.run(runner.execute(run.id)).status == "paused_budget"
    assert len(fake.requests) == 4
    with sessions() as s:
        budget.set_limits(s, run_usd=None)
        s.commit()
    assert asyncio.run(runner.execute(run.id)).status == "completed"
    assert len(fake.requests) == 10
    saved = results(sessions, run.id)
    assert sorted(r.case_id for r in saved) == sorted(c.id for c in cases)
    with sessions() as s:
        assert summarize(s, run.id).error == ""
        spend = budget.run_spend(s, run.id, None)
    assert (spend.spent_micros, spend.reserved_micros, spend.calls, spend.refused) == (
        10 * ANSWER,
        0,
        10,
        2,
    )
    assert spend.spent_micros == sum(to_micros(r.cost_usd) for r in saved)


def test_the_monthly_budget_pauses_every_run_of_the_project(
    sessions: sessionmaker[Session], cases: list[Case]
) -> None:
    fake = FakeAnthropic()
    fake.default = echo
    runner = fake_runner(sessions, fake)
    first = runner.create_run(run_config())
    assert asyncio.run(runner.execute(first.id)).status == "completed"
    # The month has room for two more answers, whichever run asks.
    with sessions() as s:
        budget.set_limits(s, monthly_usd=usd(12 * ANSWER + BOUND - 1))
        s.commit()
    second = runner.create_run(run_config(use_cache=False))
    assert asyncio.run(runner.execute(second.id)).status == "paused_budget"
    assert len(results(sessions, second.id)) == 2
    with sessions() as s:
        error = summarize(s, second.id).error
        month = budget.project_spend(s).month
    assert error.startswith("paused: the monthly budget of $")
    assert error.endswith("raise it, or wait for the next month, and resume the run")
    assert (month.spent_micros, month.reserved_micros, month.calls, month.refused) == (
        12 * ANSWER,
        0,
        12,
        1,
    )
    assert month.limit_micros == 12 * ANSWER + BOUND - 1


def test_a_run_never_spends_past_its_own_limit_with_many_workers(
    sessions: sessionmaker[Session], cases: list[Case]
) -> None:
    fake = FakeAnthropic()
    fake.default = echo
    runner = fake_runner(sessions, fake)
    limit = 5 * ANSWER + BOUND
    run = runner.create_run(run_config(concurrency=16, budget_usd=usd(limit)))
    assert asyncio.run(runner.execute(run.id)).status == "paused_budget"
    ledger = row(sessions, "run", run.id)
    assert ledger is not None
    assert ledger.reserved_micros == 0
    assert ledger.spent_micros <= limit
    saved = results(sessions, run.id)
    # Every answered call is written: none was thrown away for a refusal elsewhere.
    assert len(saved) == len(fake.requests) == ledger.calls
    assert ledger.spent_micros == len(saved) * ANSWER


def test_a_case_stopped_by_its_judge_keeps_the_answer_for_the_resume(
    sessions: sessionmaker[Session], cases: list[Case]
) -> None:
    fake = FakeAnthropic()
    judged: list[dict[str, Any]] = []

    def reply(body: dict[str, Any]) -> httpx2.Response:
        if "format" in body.get("output_config", {}):
            judged.append(body)
            return json_reply(message(json.dumps({"reasoning": "fine", "score": 5})))
        return echo(body)

    fake.default = reply
    runner = fake_runner(sessions, fake)
    config = run_config(
        scorers=[{"type": "judge", "rubric": "Correct?", "model": MODEL, "max_tokens": 256}]
    )
    run = runner.create_run(config)
    # The first case's answer fits; its judge's reservation, for a longer prompt
    # with the same output limit on the same model, does not.
    with sessions() as s:
        budget.set_limits(s, run_usd=usd(BOUND + 1))
        s.commit()
    assert asyncio.run(runner.execute(run.id)).status == "paused_budget"
    assert len(fake.requests) == 1
    assert not judged
    assert results(sessions, run.id) == []
    with sessions() as s:
        assert s.scalar(select(CachedResponse.output)) == "a0"
        budget.set_limits(s, run_usd=None)
        s.commit()
    assert asyncio.run(runner.execute(run.id)).status == "completed"
    # The first answer came from the cache: 10 judge calls, 9 more answers.
    assert len(judged) == 10
    assert len(fake.requests) == 1 + 9 + 10


def test_a_batch_is_not_submitted_past_the_budget(
    sessions: sessionmaker[Session], cases: list[Case]
) -> None:
    from tests.test_batch import FakeBatchApi

    api = FakeBatchApi()
    runner = Runner(sessions, Settings(), claude=api.client())
    run = runner.create_run(
        run_config(mode="batch", batch_poll_seconds=0.01, budget_usd=usd(5 * BOUND))
    )
    assert asyncio.run(runner.execute(run.id)).status == "paused_budget"
    assert api.created == []
    assert api.online == []
    assert results(sessions, run.id) == []


def test_a_batch_is_charged_its_bound_then_what_it_cost(
    sessions: sessionmaker[Session], cases: list[Case]
) -> None:
    from tests.test_batch import USAGE, FakeBatchApi

    api = FakeBatchApi(polls_before_end=0)
    runner = Runner(sessions, Settings(), claude=api.client())
    run = runner.create_run(run_config(mode="batch", batch_poll_seconds=0.01))
    assert asyncio.run(runner.execute(run.id)).status == "completed"
    one = to_micros(
        PRICES.cost(
            MODEL,
            TokenCounts(input_tokens=USAGE["input_tokens"], output_tokens=USAGE["output_tokens"]),
            batch=True,
        )
    )
    ledger = row(sessions, "run", run.id)
    assert ledger is not None
    assert (ledger.spent_micros, ledger.reserved_micros, ledger.calls) == (10 * one, 0, 1)


# CLI and API -----------------------------------------------------------------


def cli_run(db: str, *args: str) -> tuple[int, str]:
    out = io.StringIO()
    code = cli.main(["--database-url", db, *args], out=out)
    return code, out.getvalue()


def test_cli_sets_and_shows_budgets_and_a_paused_run_exits_4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("EVALKIT_DATABASE_URL", raising=False)
    db = f"sqlite:///{tmp_path / 'cli.db'}"
    fake = FakeAnthropic()
    fake.default = echo
    monkeypatch.setattr(cli.App, "claude", lambda self: fake.client())
    data = tmp_path / "qa.jsonl"
    data.write_text(
        "\n".join(
            json.dumps({"id": f"c{i}", "input": {"q": f"a{i}"}, "expected": f"a{i}"})
            for i in range(6)
        )
    )
    config = tmp_path / "run.toml"
    config.write_text(
        '[dataset]\nname = "qa"\npath = "qa.jsonl"\n'
        f'[target]\ntype = "prompt"\ntemplate = "{TEMPLATE}"\nsystem = "{SYSTEM}"\n'
        f"max_tokens = {MAX_TOKENS}\n"
        '[[scorers]]\ntype = "exact"\n'
        f"[options]\nconcurrency = 1\nbudget_usd = {usd(2 * ANSWER + BOUND)}\n"
    )
    code, out = cli_run(db, "budget", "show")
    assert code == 0
    assert "monthly limit  no limit" in out
    assert "per-run limit  no limit" in out
    code, out = cli_run(db, "budget", "set", "--monthly", "25", "--per-run", "2", "--json")
    assert code == 0
    assert json.loads(out)["limits"] == {"monthly_usd": 25.0, "run_usd": 2.0}
    assert cli_run(db, "budget", "set", "--per-run", "none")[0] == 0
    with pytest.raises(SystemExit):
        cli_run(db, "budget", "set", "--monthly", "-3")
    assert cli_run(db, "budget", "set")[0] == 2
    code, out = cli_run(db, "run", str(config))
    assert code == 4
    err = capsys.readouterr().err
    assert "paused: the run budget of $" in err
    assert "evalkit run --resume" in err
    run_id = err.split("evalkit run --resume ")[1].split()[0]
    code, out = cli_run(db, "budget", "show", "--run", run_id)
    assert code == 0
    assert f"run {run_id}: ${usd(3 * ANSWER):,.4f} spent" in out
    assert "3 calls, 1 refused" in out
    code, out = cli_run(db, "budget", "show", "--json")
    month = json.loads(out)["month"]
    assert month["spent_usd"] == pytest.approx(usd(3 * ANSWER))
    assert month["calls"] == 3
    assert cli_run(db, "budget", "show", "--run", "nope")[0] == 2


@pytest.mark.anyio
async def test_api_budget_routes(sessions: sessionmaker[Session], cases: list[Case]) -> None:
    token = "test-token-0123456789"
    auth = {"Authorization": f"Bearer {token}"}
    app = create_app(
        Settings.from_env({"EVALKIT_API_TOKENS": token}),
        sessions=sessions,
        claude=FakeAnthropic().client(),
    )
    transport = httpx2.ASGITransport(app=BodyLimit(app, 64 * 1024), raise_app_exceptions=False)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as c:
        got = await c.get("/v1/budget", headers=auth)
        assert got.status_code == 200
        assert got.json()["limits"] == {"monthly_usd": None, "run_usd": None}
        put = await c.put("/v1/budget", headers=auth, json={"monthly_usd": 12.5})
        assert put.status_code == 200
        assert put.json()["limits"]["monthly_usd"] == 12.5
        put = await c.put("/v1/budget", headers=auth, json={"run_usd": 1})
        assert put.json()["limits"] == {"monthly_usd": 12.5, "run_usd": 1.0}
        put = await c.put("/v1/budget", headers=auth, json={"monthly_usd": None})
        assert put.json()["limits"] == {"monthly_usd": None, "run_usd": 1.0}
        bad = await c.put("/v1/budget", headers=auth, json={"run_usd": 0})
        assert bad.status_code == 400
        bad = await c.put("/v1/budget", headers=auth, json={"daily_usd": 3})
        assert bad.status_code == 400
        month = await c.get("/v1/budget", headers=auth, params={"month": "2027-06"})
        assert month.json()["month"]["key"] == "2027-06"
        assert (
            await c.get("/v1/budget", headers=auth, params={"month": "June"})
        ).status_code == 400
        Ledger(sessions, Clock(JUNE)).reserve("r1", None, 5)
        assert (await c.get("/v1/runs/r1/budget", headers=auth)).status_code == 404
        run = fake_runner(sessions, FakeAnthropic()).create_run(run_config(budget_usd=0.5))
        spend = await c.get(f"/v1/runs/{run.id}/budget", headers=auth)
        assert spend.status_code == 200
        assert spend.json() == {
            "scope": "run",
            "key": run.id,
            "limit_usd": 0.5,
            "spent_usd": 0.0,
            "reserved_usd": 0.0,
            "calls": 0,
            "refused": 0,
        }
