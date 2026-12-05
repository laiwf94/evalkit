"""Tournaments: the Bradley-Terry fit against values worked out by hand and its
score equations, the MM iteration's monotone likelihood, the covariance of a
two-candidate fit, pair selection, the three stops and the cost limit, a Monte Carlo check
that six simulated candidates come out in their true order in at least 95% of
200 trials, ``run_tournament`` over stored runs with a content-aware fake
judge (storage, replay, the verdict cache, void and interrupted
tournaments), and ``evalkit tournament``."""

import asyncio
import io
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import httpx2
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sqlalchemy.orm import Session, sessionmaker

from evalkit import cli
from evalkit.cache import VerdictStore
from evalkit.config import Settings
from evalkit.datasets import Case, import_dataset
from evalkit.db.models import Result, Tournament
from evalkit.errors import InvalidInputError, NotFoundError, PreconditionError
from evalkit.ratelimit import RetryPolicy
from evalkit.runner import Runner
from evalkit.runspec import RunConfig
from evalkit.scorers.judge import LLMJudge
from evalkit.tournament import (
    PRIOR_GAMES,
    Engine,
    Match,
    affordable,
    covariance,
    difference_se,
    fit_bradley_terry,
    games_matrix,
    get_tournament,
    ranking,
    replay,
    run_tournament,
    separation_z,
)
from tests.fake_anthropic import FakeAnthropic, json_reply, message

# The model ------------------------------------------------------------------------


def log_likelihood(points: np.ndarray, theta: np.ndarray, prior: float = PRIOR_GAMES) -> float:
    n = len(theta)
    total = 0.0
    for i in range(n):
        for j in range(n):
            if i != j:
                w = points[i, j] + prior / 2
                total += w * -math.log1p(math.exp(-(theta[i] - theta[j])))
    return total


def test_two_candidates_by_hand() -> None:
    # 3 wins of 4, plus the virtual tie: 3.5 to 1.5 in 5 games, so
    # p0 / p1 = 3.5 / 1.5 and theta = +-log(7/3) / 2.
    points = np.array([[0.0, 3.0], [1.0, 0.0]])
    theta = fit_bradley_terry(points)
    half = math.log(7 / 3) / 2
    assert theta.tolist() == pytest.approx([half, -half], abs=1e-7)
    # The variance of the difference is 1 / (n pi (1 - pi)) with n = 5, pi = 0.7.
    se = difference_se(covariance(theta, games_matrix(points)))
    assert se[0, 1] == pytest.approx(1 / math.sqrt(5 * 0.7 * 0.3), rel=1e-6)
    assert se[0, 0] == 0.0


def test_three_candidates_score_equations() -> None:
    points = np.array([[0.0, 4.0, 6.5], [2.0, 0.0, 3.0], [0.5, 3.0, 0.0]])
    theta = fit_bradley_terry(points)
    assert theta.sum() == pytest.approx(0.0, abs=1e-12)
    assert ranking(theta) == [0, 1, 2]
    games = games_matrix(points)
    wins = points.sum(axis=1) + PRIOR_GAMES / 2 * 2
    pi = 1 / (1 + np.exp(-(theta[:, None] - theta[None, :])))
    np.fill_diagonal(pi, 0.0)
    # At the maximum, each candidate's expected wins equal its wins.
    assert (games * pi).sum(axis=1) == pytest.approx(wins, rel=1e-6)


@settings(max_examples=60, deadline=None)
@given(
    st.integers(2, 7).flatmap(
        lambda n: st.lists(
            st.lists(st.integers(0, 12), min_size=n, max_size=n), min_size=n, max_size=n
        )
    )
)
def test_fit_solves_the_score_equations(raw: list[list[int]]) -> None:
    points = np.array(raw, dtype=float) / 2  # half points: ties
    np.fill_diagonal(points, 0.0)
    theta = fit_bradley_terry(points, tol=1e-11)
    n = len(theta)
    games = games_matrix(points)
    pi = 1 / (1 + np.exp(-(theta[:, None] - theta[None, :])))
    np.fill_diagonal(pi, 0.0)
    wins = points.sum(axis=1) + PRIOR_GAMES / 2 * (n - 1)
    assert np.allclose((games * pi).sum(axis=1), wins, rtol=1e-6, atol=1e-6)
    # The same maximum from any start: it is unique.
    again = fit_bradley_terry(points, start=np.linspace(-3, 3, n), tol=1e-11)
    assert np.allclose(theta, again, atol=1e-6)


def test_each_mm_step_increases_the_likelihood() -> None:
    points = np.array([[0, 9, 7, 12], [3, 0, 6, 8], [5, 6, 0, 1], [0, 4, 11, 0]], dtype=float)
    previous = -math.inf
    for steps in range(1, 40):
        theta = fit_bradley_terry(points, max_iter=steps, tol=0.0)
        current = log_likelihood(points, theta)
        assert current >= previous - 1e-12
        previous = current
    best = log_likelihood(points, fit_bradley_terry(points))
    assert best >= previous - 1e-9


def test_fit_input_errors() -> None:
    with pytest.raises(ValueError, match="square"):
        fit_bradley_terry(np.zeros((1, 1)))
    with pytest.raises(ValueError, match="square"):
        fit_bradley_terry(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="prior"):
        fit_bradley_terry(np.zeros((2, 2)), prior=0)


def test_separation_z_is_bonferroni_over_neighbours() -> None:
    assert separation_z(0.05, 2) == pytest.approx(1.959964, abs=1e-6)
    assert separation_z(0.05, 6) == pytest.approx(2.575829, abs=1e-6)  # 0.05 / 10


# The engine -----------------------------------------------------------------------


def bt_outcome(strengths: list[float], seed: int, ties: float = 0.0) -> Any:
    """A simulated judge: both orders drawn from the Bradley-Terry chance."""
    rng = np.random.default_rng(seed)
    theta = np.array(strengths)

    def outcome(m: Match) -> float:
        if rng.random() < ties:
            return 0.5
        p = 1 / (1 + math.exp(-(theta[m.a] - theta[m.b])))
        return (float(rng.random() < p) + float(rng.random() < p)) / 2

    return outcome


def everything(n: int, cases: int) -> np.ndarray:
    return np.ones((n, cases), dtype=np.bool_)


def test_settings_are_checked() -> None:
    ok = everything(3, 10)
    with pytest.raises(InvalidInputError, match="2 to 32 candidates"):
        Engine(1, everything(1, 10))
    with pytest.raises(InvalidInputError, match="alpha"):
        Engine(3, ok, alpha=1.0)
    with pytest.raises(InvalidInputError, match="budget"):
        Engine(3, ok, budget=0)
    with pytest.raises(InvalidInputError, match="batch"):
        Engine(3, ok, batch=0)
    with pytest.raises(ValueError, match="one row per candidate"):
        Engine(3, everything(2, 10))
    engine = Engine(2, everything(2, 3))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        engine.record([(Match(0, 1, 0), 1.5)])


def test_batches_are_dealt_over_open_pairs_and_never_repeat_a_case() -> None:
    n, cases = 5, 40
    available = everything(n, cases)
    available[2, ::3] = False  # candidate 2 has no output for every third case
    engine = Engine(n, available, batch=25, budget=600, seed=3)
    outcome = bt_outcome([0.0] * n, 1)  # all equal: nothing separates, cases run out
    seen: Counter[tuple[int, int, int]] = Counter()
    sizes = []
    while batch := engine.next_batch():
        sizes.append(len(batch))
        per_pair = Counter((m.a, m.b) for m in batch)
        if engine.comparisons < 100:
            # While every pair has cases left, the batch is dealt evenly: 25
            # comparisons over the 10 open pairs, two or three each.
            assert len(per_pair) == 10
            assert set(per_pair.values()) == {2, 3}
        for m in batch:
            assert m.a < m.b
            assert available[m.a, m.case]
            assert available[m.b, m.case]
            seen[(m.a, m.b, m.case)] += 1
        engine.record([(m, outcome(m)) for m in batch])
    assert max(seen.values()) == 1
    assert engine.stop_reason in {"budget", "exhausted"}
    # Every batch is full until the cases or the budget run out.
    assert all(size == 25 for size in sizes[:-1])


def test_the_first_batch_spreads_over_pairs_by_seed() -> None:
    first = Engine(6, everything(6, 50), batch=8, seed=1).next_batch()
    second = Engine(6, everything(6, 50), batch=8, seed=2).next_batch()
    again = Engine(6, everything(6, 50), batch=8, seed=1).next_batch()
    assert first == again
    assert {(m.a, m.b) for m in first} != {(m.a, m.b) for m in second}
    # Not all from candidate 0: ties are broken by the seed, not by index.
    assert {m.a for m in first} != {0}


def test_budget_stop_is_exact() -> None:
    engine = Engine(4, everything(4, 500), budget=21, batch=8, seed=0)
    stop = engine.run(bt_outcome([0.0, 0.0, 0.0, 0.0], 4))
    assert stop == "budget"
    assert engine.comparisons == 21
    assert engine.next_batch() == []


def test_affordable_comparisons_under_a_cost_limit() -> None:
    # Nothing paid yet: one at a time, until a comparison has cost something.
    assert affordable(1.0, 0.0, 0.0) == 1
    assert affordable(1.0, 0.4, 0.0) == 1
    # Then what is left, at the dearest comparison so far.
    assert affordable(1.0, 0.3, 0.2) == 3
    assert affordable(1.0, 0.85, 0.2) == 0
    assert affordable(1.0, 1.0, 0.0) == 0
    assert affordable(1.0, 1.2, 0.1) == 0


def test_a_cost_limit_cuts_batches_and_stops() -> None:
    engine = Engine(4, everything(4, 500), budget=100, batch=8, seed=0)
    assert len(engine.next_batch(3)) == 3
    assert len(engine.next_batch(50)) == 8  # never more than a batch
    assert engine.stop_reason is None
    assert engine.next_batch(0) == []
    assert engine.stop_reason == "max_cost"
    assert engine.next_batch(10) == []  # stopped for good
    # The comparison budget still comes first.
    small = Engine(4, everything(4, 500), budget=2, batch=8, seed=0)
    assert len(small.next_batch(5)) == 2


def test_exhausted_when_unseparated_pairs_run_out_of_cases() -> None:
    engine = Engine(2, everything(2, 7), budget=100, seed=0)
    stop = engine.run(lambda m: 0.5)
    assert stop == "exhausted"
    assert engine.comparisons == 7
    assert engine.played[0, 1] == 7


def test_settled_when_every_neighbour_is_separated() -> None:
    engine = Engine(3, everything(3, 1000), budget=2000, seed=5)
    stop = engine.run(bt_outcome([3.0, 0.0, -3.0], 2))
    assert stop == "settled"
    assert ranking(engine.theta) == [0, 1, 2]
    assert all(g.separated for g in engine.gaps())
    assert engine.comparisons < 200
    standings = engine.standings()
    assert [s.rank for s in standings] == [1, 2, 3]
    top = standings[0]
    assert top.low < top.strength < top.high
    assert top.win_rate is not None
    assert top.win_rate > 0.8
    assert top.games == int(engine.played[0].sum())


def test_void_comparisons_count_against_the_budget_only() -> None:
    engine = Engine(2, everything(2, 50), budget=10, seed=0)
    stop = engine.run(lambda m: None)
    assert stop == "budget"
    assert (engine.comparisons, engine.void) == (10, 10)
    assert engine.played.sum() == 0
    assert engine.standings()[0].win_rate is None


def test_equal_candidates_do_not_hold_up_the_others() -> None:
    # 1 and 2 are equal and never separate. While 0 is still open against them
    # their pair gets its share of each batch, so 0 is separated early; after
    # that the tie is the only open question and the budget ends it.
    engine = Engine(3, everything(3, 2000), budget=400, batch=6, seed=9)
    outcome = bt_outcome([2.5, 0.0, 0.0], 3)
    separated_at = None
    while batch := engine.next_batch():
        if not engine.gaps()[0].separated:
            assert sum(1 for m in batch if (m.a, m.b) == (1, 2)) <= 2
        engine.record([(m, outcome(m)) for m in batch])
        if separated_at is None and engine.gaps()[0].separated:
            separated_at = engine.comparisons
    assert engine.stop_reason == "budget"
    assert separated_at is not None
    assert separated_at <= 100
    gaps = engine.gaps()
    assert gaps[0].separated
    assert not gaps[1].separated
    assert ranking(engine.theta)[0] == 0


TRIALS = 200


def test_six_simulated_candidates_come_out_in_their_true_order() -> None:
    """Done when: a Bradley-Terry tournament recovers the true order of simulated
    candidates in at least 95% of trials. Six candidates whose neighbours win
    62% of comparisons against each other (log-strength gap 0.5), compared by
    a judge that also gives ties, behind shuffled indexes."""
    recovered = 0
    stops: Counter[str] = Counter()
    for trial in range(TRIALS):
        rng = np.random.default_rng(10_000 + trial)
        true = np.array([1.25, 0.75, 0.25, -0.25, -0.75, -1.25])[rng.permutation(6)]
        engine = Engine(6, everything(6, 3000), budget=3000, batch=20, seed=trial)
        stops[engine.run(bt_outcome(true.tolist(), trial, ties=0.1))] += 1
        recovered += ranking(engine.theta) == ranking(true)
    assert recovered >= 0.95 * TRIALS
    assert stops["settled"] >= 0.95 * TRIALS


# Stored runs and a judge ----------------------------------------------------------

N_CASES = 60


def cases() -> list[Case]:
    return [
        Case(id=f"c{i:02d}", input={"q": f"question {i}"}, expected=f"answer {i}")
        for i in range(N_CASES)
    ]


def config(label: str, accuracy: float, seed: int, **options: Any) -> RunConfig:
    return RunConfig.model_validate(
        {
            "label": label,
            "dataset": {"name": "qa"},
            "target": {
                "type": "fake",
                "accuracy": accuracy,
                "seed": seed,
                "wrong_answer": f"no idea ({label})",
            },
            "scorers": [{"type": "exact"}],
            "options": {"concurrency": 8, **options},
        }
    )


def make_runs(sessions: sessionmaker[Session], specs: list[tuple[str, float]]) -> list[str]:
    runner = Runner(sessions, Settings.from_env({}), allow_import_paths=True)
    ids = []
    for k, (label, accuracy) in enumerate(specs):
        run = runner.create_run(config(label, accuracy, seed=k))
        asyncio.run(runner.execute(run.id))
        ids.append(run.id)
    return ids


@pytest.fixture
def dataset(sessions: sessionmaker[Session]) -> str:
    with sessions() as s:
        import_dataset(s, "qa", cases())
    return "qa"


RESPONSE = re.compile(r"<response_(a|b)>\n(.*?)\n</response_\1>", re.S)


def correctness_judge(body: dict[str, Any]) -> httpx2.Response:
    """Prefers a correct answer ("answer N") to a wrong one; a tie otherwise."""
    content = body["messages"][0]["content"]
    found = dict(RESPONSE.findall(content))
    good = {k: v.startswith("answer ") for k, v in found.items()}
    winner = "tie" if good["a"] == good["b"] else ("A" if good["a"] else "B")
    return json_reply(message(json.dumps({"reasoning": "checked", "winner": winner})))


def pair_judge(fake: FakeAnthropic, mode: str = "pairwise") -> LLMJudge:
    return LLMJudge(
        "pair",
        client=fake.client(),
        rubric="The answer is correct.",
        mode=mode,  # type: ignore[arg-type]
        retry=RetryPolicy(max_attempts=1, base_delay=0),
    )


def test_compare_judges_both_orders() -> None:
    fake = FakeAnthropic()
    fake.default = correctness_judge
    j = pair_judge(fake)
    case = cases()[0]
    won = asyncio.run(j.compare(case, "answer 0", "no idea"))
    assert (won.value, won.label) == (1.0, "win")
    assert won.detail.startswith("win vs B: ")
    first, second = (r["messages"][0]["content"] for r in fake.requests)
    assert "<response_a>\nanswer 0\n</response_a>" in first
    assert "<response_a>\nno idea\n</response_a>" in second
    lost = asyncio.run(j.compare(case, "no idea", "answer 0", against="run x"))
    assert (lost.value, lost.detail[:14]) == (0.0, "loss vs run x:")
    tie = asyncio.run(j.compare(case, "no", "nope"))
    assert tie.value == 0.5


def test_a_tournament_ranks_stored_runs(sessions: sessionmaker[Session], dataset: str) -> None:
    ids = make_runs(sessions, [("weak", 0.2), ("best", 0.95), ("middle", 0.55)])
    fake = FakeAnthropic()
    fake.default = correctness_judge
    judge = pair_judge(fake)
    judge.cache = VerdictStore(sessions)
    report = asyncio.run(
        run_tournament(sessions, judge, ids, label="nightly", budget=400, batch=6, seed=11)
    )
    assert report.status == "completed"
    assert report.stop_reason == "settled"
    assert report.order == [ids[1], ids[2], ids[0]]
    assert [c.label for c in report.candidates] == ["weak", "best", "middle"]
    assert all(c.cases == N_CASES for c in report.candidates)
    assert 0 < report.comparisons < 400
    assert report.void == 0
    assert report.cost_usd > 0
    assert report.judge["mode"] == "pairwise"
    assert all(g.separated for g in report.gaps)

    with sessions() as s:
        row = s.get_one(Tournament, report.id)
        assert (row.status, row.stop_reason, row.label) == ("completed", "settled", "nightly")
        assert row.finished_at is not None
        assert len(row.matches) == report.comparisons
        assert row.settings == {
            "alpha": 0.05,
            "budget": 400,
            "batch": 6,
            "seed": 11,
            "max_cost": None,
        }
        outputs = {
            (r.run_id, r.case_id): r.output for r in s.query(Result).filter(Result.run_id.in_(ids))
        }
        same = sum(outputs[(ids[a], c)] == outputs[(ids[b], c)] for a, b, c, _ in row.matches)
        # Two runs that gave the same answer tie without a judge call.
        assert same > 0
        assert all(
            v == 0.5 for a, b, c, v in row.matches if outputs[(ids[a], c)] == outputs[(ids[b], c)]
        )
        # The rest are judged once per distinct pair of answers: when two runs gave
        # the same answer, a third run's comparisons with them share a cache entry.
        distinct = {
            (c, outputs[(ids[a], c)], outputs[(ids[b], c)])
            for a, b, c, _ in row.matches
            if outputs[(ids[a], c)] != outputs[(ids[b], c)]
        }
        assert len(distinct) < report.comparisons - same
        assert len(fake.requests) == 2 * len(distinct)
        stored = get_tournament(s, report.id)
        # Replaying the stored comparisons gives the stored standings.
        again = replay(row)
    assert stored.order == report.order
    assert stored.standings == report.standings
    assert stored.gaps == report.gaps
    assert stored.cost_usd == pytest.approx(report.cost_usd)
    for s1, s2 in zip(again.standings(), report.standings, strict=True):
        assert s1.candidate == s2.candidate
        assert s1.strength == pytest.approx(s2.strength, abs=1e-6)
        assert s1.games == s2.games

    # The same tournament again is served from the verdict cache: free, same result.
    before = len(fake.requests)
    rerun = asyncio.run(run_tournament(sessions, judge, ids, budget=400, batch=6, seed=11))
    assert len(fake.requests) == before
    assert rerun.cost_usd == 0.0
    assert rerun.order == report.order
    assert rerun.comparisons == report.comparisons
    assert rerun.id != report.id


def test_cases_a_run_failed_on_are_not_compared(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    ids = make_runs(sessions, [("a", 0.9), ("b", 0.1)])
    with sessions() as s:
        for r in s.query(Result).filter(Result.run_id == ids[0], Result.case_id < "c10"):
            r.status, r.output = "error", None
        s.commit()
    fake = FakeAnthropic()
    fake.default = correctness_judge
    report = asyncio.run(run_tournament(sessions, pair_judge(fake), ids, budget=50, seed=1))
    assert report.candidates[0].cases == N_CASES - 10
    with sessions() as s:
        played = {m[2] for m in s.get_one(Tournament, report.id).matches}
    assert played
    assert all(c >= "c10" for c in played)


def test_void_verdicts_are_counted(sessions: sessionmaker[Session], dataset: str) -> None:
    # Always wrong, each in its own words: no two answers coincide.
    ids = make_runs(sessions, [("a", 0.0), ("b", 0.0)])
    fake = FakeAnthropic()
    fake.default = json_reply(message("", stop_reason="refusal"))
    report = asyncio.run(run_tournament(sessions, pair_judge(fake), ids, budget=10, seed=1))
    assert (report.stop_reason, report.comparisons, report.void) == ("budget", 10, 10)
    with sessions() as s:
        assert all(m[3] is None for m in s.get_one(Tournament, report.id).matches)


def test_an_interrupted_tournament_keeps_its_comparisons(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    ids = make_runs(sessions, [("a", 0.0), ("b", 0.0)])
    fake = FakeAnthropic()
    calls = 0

    def handler(body: dict[str, Any]) -> httpx2.Response:
        nonlocal calls
        calls += 1
        if calls > 8:  # the second batch of four comparisons
            raise asyncio.CancelledError
        return correctness_judge(body)

    fake.default = handler
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(run_tournament(sessions, pair_judge(fake), ids, batch=4, seed=2))
    with sessions() as s:
        (row,) = s.query(Tournament).all()
        assert (row.status, row.stop_reason) == ("interrupted", None)
        assert row.finished_at is not None
        assert len(row.matches) == row.comparisons == 4
        assert all(m[3] == 0.5 for m in row.matches)  # two wrong answers tie
        assert get_tournament(s, row.id).status == "interrupted"


def test_a_cost_limit_stops_with_the_standings_it_bought(
    sessions: sessionmaker[Session], dataset: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = make_runs(sessions, [("a", 0.5), ("b", 0.55), ("c", 0.6)])
    # Every judge call has the same usage, so every judged comparison (two calls)
    # costs the same; identical answers tie for free.
    fake = FakeAnthropic()
    fake.default = correctness_judge
    full = asyncio.run(run_tournament(sessions, pair_judge(fake), ids, budget=40, seed=3))
    each = full.cost_usd / (len(fake.requests) / 2)
    assert each > 0

    sizes: list[int] = []
    original = Engine.next_batch

    def watched(self: Engine, affordable: int | None = None) -> list[Match]:
        batch = original(self, affordable)
        sizes.append(len(batch))
        return batch

    monkeypatch.setattr(Engine, "next_batch", watched)
    limit = 10.5 * each
    fake = FakeAnthropic()
    fake.default = correctness_judge
    report = asyncio.run(
        run_tournament(sessions, pair_judge(fake), ids, budget=400, seed=3, max_cost=limit)
    )
    assert report.stop_reason == "max_cost"
    assert report.max_cost == limit
    # Stopped when not one more comparison fitted, and never past the limit.
    assert limit - each < report.cost_usd <= limit
    assert len(fake.requests) == 2 * 10
    assert report.comparisons < 400
    # The first comparison goes alone (no cost known yet); after that every batch
    # is what the rest of the limit pays for at the dearest comparison so far.
    assert sizes[0] == 1
    assert sizes[-1] == 0
    assert all(n <= 8 for n in sizes)
    # The standings at the stop are reported and stored with their intervals.
    assert len(report.standings) == 3
    assert all(st.low < st.strength < st.high for st in report.standings)
    assert len(report.gaps) == 2
    with sessions() as s:
        row = s.get_one(Tournament, report.id)
        assert (row.status, row.stop_reason) == ("completed", "max_cost")
        assert row.settings["max_cost"] == limit
        stored = get_tournament(s, report.id)
    assert stored.max_cost == limit
    assert stored.standings == report.standings
    assert "stopped: cost limit of $" in cli._format_tournament(stored)
    assert f" of ${limit:.4f}" in cli._format_tournament(stored)

    for bad in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(InvalidInputError, match="max_cost"):
            asyncio.run(run_tournament(sessions, pair_judge(fake), ids, max_cost=bad))


def test_free_comparisons_under_a_cost_limit_go_one_at_a_time(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    # Served from the verdict cache, nothing costs anything: comparisons go one
    # at a time, the limit is never reached, and the tournament ends for its own
    # reasons. Two candidates are one pair walking one seeded case order, so the
    # rerun asks for exactly the verdicts the first run paid for.
    ids = make_runs(sessions, [("weak", 0.2), ("best", 0.95)])
    fake = FakeAnthropic()
    fake.default = correctness_judge
    judge = pair_judge(fake)
    judge.cache = VerdictStore(sessions)
    first = asyncio.run(run_tournament(sessions, judge, ids, budget=60, seed=5))
    before = len(fake.requests)
    again = asyncio.run(
        run_tournament(sessions, judge, ids, budget=60, seed=5, max_cost=first.cost_usd / 100)
    )
    assert again.cost_usd == 0.0
    assert again.stop_reason in {"settled", "budget", "exhausted"}
    assert again.order == first.order
    assert len(fake.requests) == before


def test_tournament_preconditions(sessions: sessionmaker[Session], dataset: str) -> None:
    ids = make_runs(sessions, [("a", 0.6), ("b", 0.5)])
    fake = FakeAnthropic()
    judge = pair_judge(fake)

    def go(run_ids: list[str], j: LLMJudge = judge, **kw: Any) -> None:
        asyncio.run(run_tournament(sessions, j, run_ids, **kw))

    with pytest.raises(InvalidInputError, match="pairwise judge"):
        go(ids, pair_judge(fake, "rubric"))
    with pytest.raises(InvalidInputError, match="2 to 32"):
        go(ids[:1])
    with pytest.raises(InvalidInputError, match="once"):
        go([ids[0], ids[0]])
    with pytest.raises(InvalidInputError, match="label"):
        go(ids, label="x" * 129)
    with pytest.raises(NotFoundError, match="nope"):
        go([ids[0], "nope"])
    with pytest.raises(NotFoundError, match="tournament"), sessions() as s:
        get_tournament(s, "missing")

    runner = Runner(sessions, Settings.from_env({}), allow_import_paths=True)
    pending = runner.create_run(config("pending", 0.5, 7))
    with pytest.raises(PreconditionError, match="pending, not completed"):
        go([ids[0], pending.id])
    sampled = runner.create_run(config("sampled", 0.5, 8, samples=2))
    asyncio.run(runner.execute(sampled.id))
    with pytest.raises(PreconditionError, match="2 samples per case"):
        go([ids[0], sampled.id])
    with sessions() as s:
        import_dataset(s, "qa", cases()[:30])
    other = runner.create_run(config("other", 0.5, 9))
    asyncio.run(runner.execute(other.id))
    with pytest.raises(PreconditionError, match="same cases"):
        go([ids[0], other.id])
    with sessions() as s:
        s.query(Result).filter(Result.run_id == ids[1]).update({"output": None})
        s.commit()
    with pytest.raises(PreconditionError, match="no two of the runs"):
        go(ids)
    assert fake.requests == []


# The command line -----------------------------------------------------------------


def write_judge(tmp_path: Path, mode: str = "pairwise") -> Path:
    path = tmp_path / "judge.toml"
    path.write_text(f'[judge]\nmode = "{mode}"\nrubric = "The answer is correct."\n')
    return path


def test_cli_tournament(
    sessions: sessionmaker[Session],
    dataset: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ids = make_runs(sessions, [("weak", 0.2), ("best", 0.95), ("middle", 0.55)])
    fake = FakeAnthropic()
    fake.default = correctness_judge
    monkeypatch.setattr(cli.App, "claude", lambda self: fake.client())
    url = str(sessions.kw["bind"].url)
    base = ["--database-url", url, "tournament"]
    judge = str(write_judge(tmp_path))
    out = io.StringIO()
    code = cli.main(
        [*base, ids[0], "label:best", ids[2], "--judge", judge, "--seed", "4", "--budget", "300"],
        out,
    )
    text = out.getvalue()
    assert code == 0, text
    assert "settled: every neighbour separated" in text
    lines = text.splitlines()
    rows = [line for line in lines if re.match(r"^[123] ", line)]
    assert [r.split()[1] for r in rows] == [ids[1], ids[2], ids[0]]
    assert "1 over 2: P(win)" in text
    assert "2 over 3: P(win)" in text

    tid = lines[0].split()[1]
    out = io.StringIO()
    assert cli.main([*base, "--show", tid, "--json"], out) == 0
    shown = json.loads(out.getvalue())
    assert shown["order"] == [ids[1], ids[2], ids[0]]
    assert shown["stop_reason"] == "settled"
    assert len(shown["gaps"]) == 2

    # A rerun is free: every verdict comes from the cache.
    before = len(fake.requests)
    out = io.StringIO()
    args = [*base, *ids, "--judge", judge, "--seed", "4", "--budget", "300", "--json"]
    assert cli.main(args, out) == 0
    assert len(fake.requests) == before
    assert json.loads(out.getvalue())["cost_usd"] == 0.0


@pytest.mark.parametrize(
    ("extra", "message_part"),
    [
        (["RUN_A", "--show", "x"], "--show takes no runs"),
        (["RUN_A", "RUN_B"], "needs --judge"),
        (["RUN_A", "--judge", "JUDGE"], "at least two runs"),
        (["RUN_A", "RUN_B", "--judge", "RUBRIC"], 'mode = "pairwise"'),
        (["RUN_A", "RUN_B", "--judge", "EMPTY"], "no [judge] table"),
        (["RUN_A", "RUN_B", "--judge", "BAD"], "rubric"),
        (["RUN_A", "RUN_B", "--judge", "JUDGE", "--budget", "0"], "budget"),
        (["RUN_A", "RUN_B", "--judge", "JUDGE", "--max-cost", "0"], "max_cost"),
        (["--show", "missing"], "not found"),
    ],
)
def test_cli_tournament_input_errors(
    sessions: sessionmaker[Session],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    extra: list[str],
    message_part: str,
) -> None:
    (empty := tmp_path / "empty.toml").write_text("x = 1\n")
    (bad := tmp_path / "bad.toml").write_text('[judge]\nmode = "pairwise"\n')
    rubric = tmp_path / "r"
    rubric.mkdir()
    names = {
        "RUN_A": "a1",
        "RUN_B": "b2",
        "JUDGE": str(write_judge(tmp_path)),
        "RUBRIC": str(write_judge(rubric, "rubric")),
        "EMPTY": str(empty),
        "BAD": str(bad),
    }
    args = [names.get(a, a) for a in extra]
    url = str(sessions.kw["bind"].url)
    code = cli.main(["--database-url", url, "tournament", *args], io.StringIO())
    assert code == cli.EXIT_INPUT
    assert message_part in capsys.readouterr().err
