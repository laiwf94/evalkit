"""Validity suites for the decision statistics, each run against the real
method and against a deliberately broken version of it that must fail.

A Monte Carlo or property test that the real method passes says little unless
it can also fail. So every suite here is a function of an implementation, and
is run twice: the library's own method has to pass it, and a broken variant
built from the same parts with one thing wrong has to fail it. The broken
variants are the mistakes the methods exist to avoid:

=====================  ====================================  ===================================
method                 the real one                          the broken one
=====================  ====================================  ===================================
``evalkit plan``       SD of the paired differences          SD of two unpaired runs
paired intervals       one case draw for both runs           a separate case draw for each run
``evalkit gate-run``   cases read in ``random_order``        cases read in file order
pass@k and pass^k      the unbiased estimators               plugging in c / n
``evalkit tournament`` Bradley-Terry strengths               raw win rates
=====================  ====================================  ===================================

Each method has a Monte Carlo suite (a long-run rate checked against a
binomial band, or an efficiency ratio against the truth) and a Hypothesis
property. The Monte Carlo generators are seeded, so the suites are
deterministic; the bands are wide enough that the real method passes for
the right reason and narrow enough that the broken one cannot. Properties
are checked with ``hypothesis.find``: for the real method no counterexample
may exist among the examples tried, and for the broken one Hypothesis must
find one.

The data have what real evaluation data have and what the broken variants
get wrong: cases of very different difficulty that both runs share, and
datasets stored grouped by category.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import HealthCheck, find, settings
from hypothesis import strategies as st
from hypothesis.errors import NoSuchExample

from evalkit import stats
from evalkit.power import minimum_detectable_effect, plan_metric, required_cases
from evalkit.repeated import pass_at_k, pass_hat_k
from evalkit.sequential import SequentialGate, random_order
from evalkit.stats import (
    Interval,
    _compact,
    _percentile_interval,
    _resampled_case_means,
    sample_matrix,
)
from evalkit.tournament import Engine, Match, fit_bradley_terry, ranking

FloatArray = npt.NDArray[np.float64]
Z_975 = 1.959963984540054


@dataclass(frozen=True)
class Check:
    """One measured quantity and the range a valid method keeps it in."""

    name: str
    value: float
    low: float
    high: float

    @property
    def ok(self) -> bool:
        return self.low <= self.value <= self.high


def band(p: float, trials: int, z: float = 3.29) -> tuple[float, float]:
    """The range a rate of ``p`` lands in over ``trials`` with probability
    about 1 - 1e-3 (z = 3.29)."""
    half = z * math.sqrt(p * (1 - p) / trials)
    return p - half, p + half


def failing(checks: Sequence[Check]) -> list[str]:
    return [c.name for c in checks if not c.ok]


def holds(prop: Callable[[Any], bool], strategy: st.SearchStrategy[Any], examples: int) -> bool:
    """Whether ``prop`` held on every example Hypothesis tried; False as soon
    as it finds a counterexample."""
    try:
        find(
            strategy,
            lambda ex: not prop(ex),
            settings=settings(
                max_examples=examples,
                database=None,
                deadline=None,
                suppress_health_check=[HealthCheck.too_slow],
            ),
        )
    except NoSuchExample:
        return True
    return False


def difficulty_scores(
    rng: np.random.Generator, n: int, effect: float, samples: int | None = None
) -> tuple[FloatArray, FloatArray]:
    """Continuous scores for ``n`` cases: a difficulty per case shared by both
    runs (uniform on [0.2, 0.8], SD 0.17), noise of SD 0.1 per score, and the
    candidate shifted by ``effect``. One score per case, or ``samples`` each."""
    d = rng.uniform(0.2, 0.8, n)
    shape = (n,) if samples is None else (n, samples)
    centre = d if samples is None else d[:, None]
    return (
        centre + rng.normal(0, 0.1, shape),
        centre + effect + rng.normal(0, 0.1, shape),
    )


# evalkit plan ------------------------------------------------------------------------
#
# A planner reads pilot scores and answers two questions: how many cases detect
# a drop of ``effect`` with 80% power, and what drop ``cases`` cases detect.

Planner = Callable[[FloatArray, FloatArray, float | None, int], tuple[int | None, float | None]]


def plan_paired(
    base: FloatArray, cand: FloatArray, effect: float | None, cases: int
) -> tuple[int | None, float | None]:
    plan = plan_metric("m", base, cand, effect=effect, cases=cases, simulations=100)
    return plan.cases, plan.mde_planned


def plan_unpaired(
    base: FloatArray, cand: FloatArray, effect: float | None, cases: int
) -> tuple[int | None, float | None]:
    """Broken: the noise of a difference taken as the two runs' noise added,
    as if they were scored on different cases. Shared difficulty counts twice."""
    sd = math.sqrt(float(base.var(ddof=1)) + float(cand.var(ddof=1)))
    needed = required_cases(effect, sd) if effect is not None else None
    return needed, minimum_detectable_effect(cases, sd)


PLANNERS = [
    pytest.param(plan_paired, True, id="paired"),
    pytest.param(plan_unpaired, False, id="unpaired"),
]


def gate_power(n: int, effect: float, trials: int, seed: int) -> float:
    """Share of ``trials`` fresh comparisons of ``n`` cases with a true drop of
    ``effect`` that the real gate (the sign-flip permutation test at 5% and
    the mean pointing down) calls worse."""
    rng = np.random.default_rng(seed)
    worse = 0
    for i in range(trials):
        base, cand = difficulty_scores(rng, n, -effect)
        d = cand - base
        worse += int(stats.permutation_test(d, resamples=2_000, seed=i) < 0.05 and d.mean() < 0)
    return worse / trials


def plan_suite(planner: Planner) -> list[Check]:
    """The ``Done when`` check, as a suite: plan from a large pilot of two
    equal runs (so the pilot's own noise is small), then 1,000 fresh
    comparisons decided by the real gate must detect the planned drop with
    80% power +/- 3 points, at the planned size and at the planned minimum
    detectable effect."""
    rng = np.random.default_rng(31)
    base, cand = difficulty_scores(rng, 4_000, 0.0)
    effect, cases = 0.04, 150
    needed, _ = planner(base, cand, effect, cases)
    _, mde = planner(base, cand, None, cases)
    assert needed is not None
    assert mde is not None
    return [
        Check("power at the planned size", gate_power(needed, effect, 1_000, 32), 0.77, 0.83),
        Check("power at the planned MDE", gate_power(cases, mde, 1_000, 33), 0.77, 0.83),
    ]


@pytest.mark.parametrize(("planner", "valid"), PLANNERS)
def test_plan_monte_carlo(planner: Planner, valid: bool) -> None:
    checks = plan_suite(planner)
    if valid:
        assert failing(checks) == [], checks
    else:
        # Shared difficulty inflates the unpaired SD about twofold: four times
        # the cases, and an MDE twice the size, both detected almost always.
        assert failing(checks) == ["power at the planned size", "power at the planned MDE"]
        assert all(c.value > 0.95 for c in checks), checks


# Pilot scores on a 1/64 grid with shifts on the same grid: every sum and
# difference is exact in floating point, so pairing cancels a shift exactly.
pilot_rows = st.lists(
    st.tuples(st.integers(0, 64), st.integers(0, 64), st.integers(-32, 32)),
    min_size=5,
    max_size=40,
)


def plan_ignores_difficulty(planner: Planner, rows: list[tuple[int, int, int]]) -> bool:
    """Making some cases easier or harder for both runs alike leaves the
    paired comparison, and so the plan, unchanged."""
    b, c, s = (np.array(col, dtype=np.float64) / 64 for col in zip(*rows, strict=True))
    if float(np.std(c - b)) == 0:
        return True  # no noise to plan with either way
    return planner(b, c, None, 100) == planner(b + s, c + s, None, 100)


@pytest.mark.parametrize(("planner", "valid"), PLANNERS)
def test_plan_property(planner: Planner, valid: bool) -> None:
    assert holds(lambda rows: plan_ignores_difficulty(planner, rows), pilot_rows, 60) is valid


# Paired intervals --------------------------------------------------------------------
#
# The interval ``evalkit compare`` reports for a metric (one sample per case,
# the paired bootstrap of differences) and for sampled runs (the paired
# two-level bootstrap). ``paired_two_level_bootstrap_ci`` is both: with one
# sample per case it is the paired bootstrap, draw for draw.

PairedInterval = Callable[..., Interval]


def interval_unpaired(
    baseline: FloatArray, candidate: FloatArray, *, resamples: int, seed: int
) -> Interval:
    """Broken: the paired two-level bootstrap with one line changed. Each run
    draws its own cases, so the baseline's and the candidate's resampled
    means no longer share a case's difficulty."""
    b_values, b_counts = _compact(sample_matrix(baseline))
    c_values, c_counts = _compact(sample_matrix(candidate))
    diffs = np.nansum(c_values, axis=1) / c_counts - np.nansum(b_values, axis=1) / b_counts
    n = int(diffs.size)
    rng = np.random.default_rng(seed)
    b_drawn = rng.integers(0, n, size=(resamples, n))
    c_drawn = rng.integers(0, n, size=(resamples, n))  # the paired version reuses b_drawn
    draws = _resampled_case_means(c_values, c_counts, c_drawn, rng) - _resampled_case_means(
        b_values, b_counts, b_drawn, rng
    )
    return _percentile_interval(float(diffs.mean()), draws, 0.95, n)


INTERVALS = [
    pytest.param(stats.paired_two_level_bootstrap_ci, True, id="paired"),
    pytest.param(interval_unpaired, False, id="unpaired"),
]


def interval_suite(interval: PairedInterval, samples: int, sims: int = 400) -> list[Check]:
    """Coverage of the true difference over ``sims`` simulated comparisons of
    80 cases, and the mean width over the width the estimator's true spread
    calls for (2 x 1.96 x its SD across the simulations). An interval can
    cover by being too wide; the ratio catches that."""
    rng = np.random.default_rng(41 + samples)
    effect, hits, widths, means = 0.05, 0, [], []
    for s in range(sims):
        base, cand = difficulty_scores(rng, 80, effect, samples)
        ci = interval(base, cand, resamples=500, seed=s)
        hits += ci.low <= effect <= ci.high
        widths.append(ci.high - ci.low)
        means.append(ci.mean)
    low, high = band(0.95, sims)
    ratio = float(np.mean(widths)) / (2 * Z_975 * float(np.std(means, ddof=1)))
    if samples == 1:
        # The percentile bootstrap runs a little narrow at 80 cases: a point of slack below.
        coverage = Check("coverage", hits / sims, low - 0.01, high)
        width = Check("width over the true spread", ratio, 0.85, 1.15)
    else:
        # Resampling samples inside cases counts their noise a little twice, so
        # the two-level interval errs wide (docs/DESIGN.md, "Repeated samples").
        coverage = Check("coverage", hits / sims, low, 0.995)
        width = Check("width over the true spread", ratio, 0.85, 1.4)
    return [coverage, width]


@pytest.mark.parametrize("samples", [1, 4])
@pytest.mark.parametrize(("interval", "valid"), INTERVALS)
def test_interval_monte_carlo(interval: PairedInterval, valid: bool, samples: int) -> None:
    checks = interval_suite(interval, samples)
    if valid:
        assert failing(checks) == [], checks
    else:
        # Every interval covers, because each is about twice as wide or more
        # as the difference's real uncertainty.
        assert "width over the true spread" in failing(checks), checks
        assert checks[1].value > 1.8, checks


matrices = st.integers(2, 12).flatmap(
    lambda n: st.tuples(
        st.lists(st.lists(st.integers(0, 8), min_size=1, max_size=4), min_size=n, max_size=n),
        st.lists(st.lists(st.integers(0, 8), min_size=1, max_size=4), min_size=n, max_size=n),
        st.lists(st.integers(-4, 4), min_size=n, max_size=n),
    )
)


def interval_ignores_difficulty(
    interval: PairedInterval, ex: tuple[list[list[int]], list[list[int]], list[int]]
) -> bool:
    """Shifting every score of a case by the same amount in both runs (the
    case became easier or harder) leaves the interval for the difference
    unchanged, resample for resample."""
    rows_b, rows_c, shifts = ex
    b = [[v / 8 for v in row] for row in rows_b]
    c = [[v / 8 for v in row] for row in rows_c]
    bs = [[v + s / 8 for v in row] for row, s in zip(b, shifts, strict=True)]
    cs = [[v + s / 8 for v in row] for row, s in zip(c, shifts, strict=True)]
    one = interval(sample_matrix(b), sample_matrix(c), resamples=200, seed=3)
    two = interval(sample_matrix(bs), sample_matrix(cs), resamples=200, seed=3)
    return math.isclose(one.low, two.low, abs_tol=1e-9) and math.isclose(
        one.high, two.high, abs_tol=1e-9
    )


@pytest.mark.parametrize(("interval", "valid"), INTERVALS)
def test_interval_property(interval: PairedInterval, valid: bool) -> None:
    assert holds(lambda ex: interval_ignores_difficulty(interval, ex), matrices, 80) is valid


# evalkit gate-run --------------------------------------------------------------------
#
# A sequential gate reads a run's cases in an order and looks after every
# batch. Its confidence sequence assumes each difference is a fresh draw from
# the dataset; ``random_order`` makes that true, file order does not.

Order = Callable[[Sequence[str], int], list[str]]


def file_order(case_ids: Sequence[str], seed: int) -> list[str]:
    """Broken: the order the dataset file lists the cases in."""
    return list(case_ids)


ORDERS = [pytest.param(random_order, True, id="random"), pytest.param(file_order, False, id="file")]

N_CASES = 400


def run_gate(order: Order, seed: int, rng: np.random.Generator, effect: FloatArray) -> str | None:
    """One gate-run over pass/fail cases with ``effect`` per case, stored in
    file order; the decision it ends with ("fail" or "pass")."""
    ids = [f"c{i:03d}" for i in range(N_CASES)]
    p = rng.uniform(0.2, 0.8, N_CASES)
    base = (rng.random(N_CASES) < p).astype(float)
    cand = (rng.random(N_CASES) < p + effect).astype(float)
    read = order(ids, seed)
    gate = SequentialGate(read, {"m": dict(zip(ids, base.tolist(), strict=True))}, batch=20)
    by_id = dict(zip(ids, cand.tolist(), strict=True))
    for k, case_id in enumerate(read, start=1):
        gate.observe(case_id, {"m": by_id[case_id]})
        if k % gate.batch == 0:
            gate.advance()
            if gate.decided is not None:
                break
    gate.advance()
    assert gate.final is not None
    return gate.final.decision


def gate_suite(order: Order) -> list[Check]:
    """The ``Done when`` check, on a dataset stored grouped by category: the
    candidate is 15 points worse on the first half and 15 points better on
    the second, equal over the dataset. Over 1,000 such null runs it may fail
    at most alpha = 5% of the time. And a candidate 20 points worse
    everywhere must still be caught in 95% of 200 runs, so a gate that never
    decides cannot pass."""
    rng = np.random.default_rng(51)
    halves = np.where(np.arange(N_CASES) < N_CASES // 2, -0.15, 0.15)
    nulls = sum(run_gate(order, s, rng, halves) == "fail" for s in range(1_000))
    worse = np.full(N_CASES, -0.2)
    caught = sum(run_gate(order, 10_000 + s, rng, worse) == "fail" for s in range(200))
    return [
        Check("false alarms over 1,000 null runs", nulls / 1_000, 0.0, 0.05),
        Check("broken candidates caught", caught / 200, 0.95, 1.0),
    ]


@pytest.mark.parametrize(("order", "valid"), ORDERS)
def test_gate_run_monte_carlo(order: Order, valid: bool) -> None:
    checks = gate_suite(order)
    if valid:
        assert failing(checks) == [], checks
    else:
        # In file order the first half looks like a regression, and the
        # sequence (rightly, for what it was given) stops on it.
        assert failing(checks) == ["false alarms over 1,000 null runs"], checks
        assert checks[0].value > 0.3, checks


def order_is_exchangeable(order: Order, ex: tuple[int, int]) -> bool:
    """Wherever a case sits in the file, over 400 seeds it lands in the first
    quarter of the order (the first looks) about a quarter of the time."""
    n, position = ex
    ids = [f"c{i}" for i in range(n)]
    target, quarter = ids[position % n], n // 4
    early = sum(target in order(ids, seed)[:quarter] for seed in range(400))
    p = quarter / n
    low, high = band(p, 400, z=4.5)  # many examples share one seed set: a wide band
    return low <= early / 400 <= high


@pytest.mark.parametrize(("order", "valid"), ORDERS)
def test_gate_run_property(order: Order, valid: bool) -> None:
    examples = st.tuples(st.integers(8, 200), st.integers(0, 199))
    assert holds(lambda ex: order_is_exchangeable(order, ex), examples, 25) is valid


# pass@k and pass^k -------------------------------------------------------------------

Estimator = Callable[[int, int, int], float]


def plug_in_at(n: int, c: int, k: int) -> float:
    """Broken pass@k: the observed pass rate plugged into 1 - (1 - p)^k."""
    return 1.0 - (1.0 - c / n) ** k


def plug_in_hat(n: int, c: int, k: int) -> float:
    """Broken pass^k: the observed pass rate plugged into p^k."""
    return (c / n) ** k


ESTIMATORS = [
    pytest.param(pass_at_k, lambda p, k: 1 - (1 - p) ** k, True, id="pass@k"),
    pytest.param(pass_hat_k, lambda p, k: p**k, True, id="pass^k"),
    pytest.param(plug_in_at, lambda p, k: 1 - (1 - p) ** k, False, id="plug-in pass@k"),
    pytest.param(plug_in_hat, lambda p, k: p**k, False, id="plug-in pass^k"),
]


def estimator_suite(estimate: Estimator, truth: Callable[[Any, int], Any]) -> list[Check]:
    """2,000 simulated runs of 50 cases, 5 samples each, with case pass rates
    from Beta(0.7, 0.7) (some cases nearly always pass, some nearly never).
    The run's mean estimate, averaged over runs, must sit within 4 standard
    errors of the population value, for k = 2 and k = 5."""
    rng = np.random.default_rng(61)
    runs, cases, n = 2_000, 50, 5
    checks = []
    for k in (2, 5):
        table = np.array([estimate(n, c, k) for c in range(n + 1)])
        p = rng.beta(0.7, 0.7, size=(runs, cases))
        c = rng.binomial(n, p)
        run_means = table[c].mean(axis=1)
        # The population value: E over cases of the true per-case value.
        target = float(np.mean(truth(rng.beta(0.7, 0.7, size=2_000_000), k)))
        se = float(run_means.std(ddof=1)) / math.sqrt(runs)
        z = (float(run_means.mean()) - target) / math.hypot(se, 1e-4)
        checks.append(Check(f"bias in standard errors, k = {k}", z, -4.0, 4.0))
    return checks


@pytest.mark.parametrize(("estimate", "truth", "valid"), ESTIMATORS)
def test_estimator_monte_carlo(
    estimate: Estimator, truth: Callable[[Any, int], Any], valid: bool
) -> None:
    checks = estimator_suite(estimate, truth)
    if valid:
        assert failing(checks) == [], checks
    else:
        assert failing(checks) == [c.name for c in checks], checks


def estimator_is_unbiased(
    estimate: Estimator, truth: Callable[[Any, int], Any], ex: tuple[int, int, float]
) -> bool:
    """The exact expected estimate over Binomial(n, p) passes equals the true
    value, for any n, k <= n and p."""
    n, k, p = ex
    k = min(k, n)
    expected = math.fsum(
        math.comb(n, c) * p**c * (1 - p) ** (n - c) * estimate(n, c, k) for c in range(n + 1)
    )
    return math.isclose(expected, truth(p, k), abs_tol=1e-9)


@pytest.mark.parametrize(("estimate", "truth", "valid"), ESTIMATORS)
def test_estimator_property(
    estimate: Estimator, truth: Callable[[Any, int], Any], valid: bool
) -> None:
    examples = st.tuples(st.integers(2, 30), st.integers(2, 10), st.floats(0.05, 0.95))
    found = holds(lambda ex: estimator_is_unbiased(estimate, truth, ex), examples, 100)
    assert found is valid


# evalkit tournament ------------------------------------------------------------------
#
# A ranker turns a tournament's results (points[i, j]: what i scored against
# j; played[i, j]: their games) into an order. Pair selection is adaptive, so
# close candidates meet each other far more often than they meet the rest.

Ranker = Callable[[FloatArray, npt.NDArray[np.int64]], list[int]]


def rank_bradley_terry(points: FloatArray, played: npt.NDArray[np.int64]) -> list[int]:
    return ranking(fit_bradley_terry(points))


def rank_win_rate(points: FloatArray, played: npt.NDArray[np.int64]) -> list[int]:
    """Broken: rank by the share of points won, ignoring whom they were won
    against."""
    games = np.maximum(played.sum(axis=1), 1)
    return ranking(points.sum(axis=1) / games)


RANKERS = [
    pytest.param(rank_bradley_terry, True, id="bradley-terry"),
    pytest.param(rank_win_rate, False, id="win-rate"),
]


def judge(theta: FloatArray, rng: np.random.Generator, ties: float) -> Callable[[Match], float]:
    """A simulated judge: a tie with chance ``ties``, else both orders drawn
    from the Bradley-Terry chance."""

    def outcome(m: Match) -> float:
        if rng.random() < ties:
            return 0.5
        p = 1 / (1 + math.exp(-(theta[m.a] - theta[m.b])))
        return (float(rng.random() < p) + float(rng.random() < p)) / 2

    return outcome


def tournament_suite(ranker: Ranker, trials: int = 200) -> list[Check]:
    """The ``Done when`` check, as a suite: six candidates whose neighbours win
    62% of comparisons (log-strength gap 0.5), behind shuffled indexes,
    judged with 10% ties; the true order must come out in at least 95% of
    trials."""
    recovered = 0
    for trial in range(trials):
        rng = np.random.default_rng(70_000 + trial)
        true = (np.arange(6.0)[::-1] - 2.5) * 0.5
        true = true[rng.permutation(6)]
        engine = Engine(6, np.ones((6, 3_000), dtype=np.bool_), budget=3_000, batch=20, seed=trial)
        engine.run(judge(true, rng, ties=0.1))
        recovered += ranker(engine.points, engine.played) == ranking(true)
    return [Check("true order recovered", recovered / trials, 0.95, 1.0)]


@pytest.mark.parametrize(("ranker", "valid"), RANKERS)
def test_tournament_monte_carlo(ranker: Ranker, valid: bool) -> None:
    checks = tournament_suite(ranker)
    if valid:
        assert failing(checks) == [], checks
    else:
        # The leader spends its games against the runner-up and wins barely
        # more than half; a weak candidate farming weaker ones looks as good.
        assert checks[0].value < 0.5, checks


schedules = st.integers(3, 6).flatmap(
    lambda n: st.tuples(
        st.lists(st.floats(0.3, 1.0), min_size=n - 1, max_size=n - 1),
        st.lists(st.integers(10, 300), min_size=n * (n - 1) // 2, max_size=n * (n - 1) // 2),
    )
)


def ranker_recovers_expected_results(ranker: Ranker, ex: tuple[list[float], list[int]]) -> bool:
    """Whatever the schedule (any number of games between any two
    candidates), results equal to their expectation under the true strengths
    are ranked in the true order."""
    gaps, games = ex
    theta = -np.cumsum([0.0, *gaps])  # candidate 0 strongest, then 1, ...
    n = theta.size
    points = np.zeros((n, n))
    played = np.zeros((n, n), dtype=np.int64)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    for (i, j), g in zip(pairs, games, strict=True):
        p = 1 / (1 + math.exp(-(theta[i] - theta[j])))
        points[i, j], points[j, i] = g * p, g * (1 - p)
        played[i, j] = played[j, i] = g
    return ranker(points, played) == list(range(n))


@pytest.mark.parametrize(("ranker", "valid"), RANKERS)
def test_tournament_property(ranker: Ranker, valid: bool) -> None:
    found = holds(lambda ex: ranker_recovers_expected_results(ranker, ex), schedules, 150)
    assert found is valid
