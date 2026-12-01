"""Repeated samples: pass@k and pass^k against exact binomial expectations and
values worked out by hand, consistency against a brute-force pair count, the
summary of one metric, and the two-level bootstrap (single run and paired)
against hand-checkable cases and Monte Carlo coverage."""

import itertools
import math
from collections.abc import Callable
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evalkit import stats as stats_module
from evalkit.repeated import (
    CaseSamples,
    consistency,
    pass_at_k,
    pass_hat_k,
    summarise,
)
from evalkit.stats import (
    _compact,
    _resampled_case_means,
    bootstrap_ci,
    paired_two_level_bootstrap_ci,
    sample_matrix,
    two_level_bootstrap_ci,
)

# pass@k and pass^k ------------------------------------------------------------


def test_pass_at_k_and_pass_hat_k_by_hand() -> None:
    # 2 passes in 5 samples, k = 2: 1 - C(3,2)/C(5,2) = 1 - 3/10; C(2,2)/C(5,2) = 1/10.
    assert pass_at_k(5, 2, 2) == pytest.approx(0.7)
    assert pass_hat_k(5, 2, 2) == pytest.approx(0.1)
    # 7 of 10, k = 3: 1 - C(3,3)/C(10,3) = 119/120; C(7,3)/C(10,3) = 35/120.
    assert pass_at_k(10, 7, 3) == pytest.approx(119 / 120)
    assert pass_hat_k(10, 7, 3) == pytest.approx(35 / 120)
    # k = 1 is the pass rate for both.
    for n, c in [(1, 0), (1, 1), (4, 3), (20, 9)]:
        assert pass_at_k(n, c, 1) == pytest.approx(c / n)
        assert pass_hat_k(n, c, 1) == pytest.approx(c / n)
    # Edges: no pass, every sample passing, fewer failures than k, k = n.
    assert pass_at_k(6, 0, 3) == 0.0
    assert pass_hat_k(6, 6, 3) == pytest.approx(1.0)
    assert pass_at_k(6, 4, 3) == 1.0
    assert pass_hat_k(6, 2, 3) == 0.0
    assert pass_at_k(4, 1, 4) == 1.0
    assert pass_hat_k(4, 3, 4) == 0.0


def test_pass_k_rejects_impossible_counts() -> None:
    with pytest.raises(ValueError, match="at least one sample"):
        pass_at_k(0, 0, 1)
    with pytest.raises(ValueError, match="passes"):
        pass_at_k(3, 4, 1)
    with pytest.raises(ValueError, match="passes"):
        pass_hat_k(3, -1, 1)
    with pytest.raises(ValueError, match="k must be between 1 and the number of samples"):
        pass_at_k(3, 1, 4)
    with pytest.raises(ValueError, match="k must be between"):
        pass_hat_k(3, 1, 0)


def test_pass_k_matches_the_binomial_formulas_exactly() -> None:
    for n in range(1, 13):
        for c in range(n + 1):
            for k in range(1, n + 1):
                at = 1 - Fraction(math.comb(n - c, k), math.comb(n, k))
                hat = Fraction(math.comb(c, k), math.comb(n, k))
                assert pass_at_k(n, c, k) == pytest.approx(float(at), abs=1e-12)
                assert pass_hat_k(n, c, k) == pytest.approx(float(hat), abs=1e-12)


@pytest.mark.parametrize("p", [Fraction(1, 10), Fraction(1, 2), Fraction(5, 6)])
def test_estimators_are_unbiased(p: Fraction) -> None:
    """E[estimate] over Binomial(n, p) passes is exactly 1 - (1 - p)^k and p^k,
    while plugging in c / n is biased: low for pass@k, high for pass^k."""
    n, k = 10, 3

    def expected(estimate: Callable[[int], Fraction]) -> Fraction:
        return sum(
            (
                Fraction(math.comb(n, c)) * p**c * (1 - p) ** (n - c) * estimate(c)
                for c in range(n + 1)
            ),
            Fraction(0),
        )

    at = expected(lambda c: 1 - Fraction(math.comb(n - c, k), math.comb(n, k)))
    hat = expected(lambda c: Fraction(math.comb(c, k), math.comb(n, k)))
    assert at == 1 - (1 - p) ** k
    assert hat == p**k
    # The library's float estimators average to the same values.
    weights = [float(math.comb(n, c) * p**c * (1 - p) ** (n - c)) for c in range(n + 1)]
    assert sum(w * pass_at_k(n, c, k) for c, w in enumerate(weights)) == pytest.approx(
        float(1 - (1 - p) ** k), abs=1e-12
    )
    assert sum(w * pass_hat_k(n, c, k) for c, w in enumerate(weights)) == pytest.approx(
        float(p**k), abs=1e-12
    )
    plug_at = expected(lambda c: 1 - (1 - Fraction(c, n)) ** k)
    plug_hat = expected(lambda c: Fraction(c, n) ** k)
    assert plug_at < 1 - (1 - p) ** k
    assert plug_hat > p**k


def test_pass_k_is_stable_for_many_samples() -> None:
    # C(1000, 500) overflows a float; the product form does not.
    assert pass_at_k(1000, 500, 500) == pytest.approx(1.0)
    assert 0 < pass_hat_k(1000, 900, 50) < 0.01
    assert pass_hat_k(1000, 900, 50) == pytest.approx(
        math.comb(900, 50) / math.comb(1000, 50), rel=1e-9
    )


@given(st.integers(1, 40).flatmap(lambda n: st.tuples(st.just(n), st.integers(0, n))))
@settings(max_examples=100, deadline=None)
def test_pass_k_is_monotone_in_k(nc: tuple[int, int]) -> None:
    n, c = nc
    at = [pass_at_k(n, c, k) for k in range(1, n + 1)]
    hat = [pass_hat_k(n, c, k) for k in range(1, n + 1)]
    assert all(a <= b + 1e-12 for a, b in itertools.pairwise(at))
    assert all(a >= b - 1e-12 for a, b in itertools.pairwise(hat))
    assert all(h <= a + 1e-12 for h, a in zip(hat, at, strict=True))


# Consistency ----------------------------------------------------------------


def test_consistency_by_hand() -> None:
    assert consistency([1, 1, 1]) == 1.0
    assert consistency([0, 1]) == 0.0
    # Pairs differ by 0.5, 1 and 0.5: mean 2/3.
    assert consistency([0.0, 0.5, 1.0]) == pytest.approx(1 / 3)
    # 3 passes and 1 failure: 3 of the 6 pairs disagree.
    assert consistency([1, 0, 1, 1]) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="two samples"):
        consistency([1.0])
    with pytest.raises(ValueError, match="finite"):
        consistency([1.0, math.nan])


@given(st.lists(st.floats(0, 1, allow_nan=False), min_size=2, max_size=30))
@settings(max_examples=100, deadline=None)
def test_consistency_matches_the_pair_count(values: list[float]) -> None:
    pairs = list(itertools.combinations(values, 2))
    brute = 1 - math.fsum(abs(a - b) for a, b in pairs) / len(pairs)
    assert consistency(values) == pytest.approx(brute, abs=1e-9)
    assert consistency(values) == pytest.approx(consistency(values[::-1]), abs=1e-12)


@given(st.integers(2, 30).flatmap(lambda n: st.tuples(st.just(n), st.integers(0, n))))
@settings(max_examples=60, deadline=None)
def test_consistency_of_pass_fail_is_the_agreement_rate(nc: tuple[int, int]) -> None:
    n, c = nc
    agree = math.comb(c, 2) + math.comb(n - c, 2)
    assert consistency([1.0] * c + [0.0] * (n - c)) == pytest.approx(agree / math.comb(n, 2))


# The summary ----------------------------------------------------------------


def test_summary_by_hand() -> None:
    scores: dict[str, list[float]] = {
        "c": [1, 0, 1, 1],  # unstable, consistency 1/2
        "a": [1, 1, 1, 1],
        "b": [0.25, 0.75],  # one fails, one passes at threshold 0.5
        "d": [0.0],  # one sample: no consistency, never unstable
        "e": [],  # no score: skipped
    }
    summary = summarise("exact", scores, ks=(1, 2, 3, 9), resamples=500)
    assert [c.case_id for c in summary.cases] == ["a", "b", "c", "d"]
    assert summary.samples == 11
    by_id = {c.case_id: c for c in summary.cases}
    assert by_id["c"] == CaseSamples("c", 4, 3, 0.75, 0.5)
    assert by_id["b"].passes == 1
    assert by_id["b"].consistency == pytest.approx(0.5)
    assert by_id["d"].consistency is None
    assert not by_id["d"].unstable
    assert by_id["c"].pass_rate == 0.75
    # Unstable: b and c, both at consistency 0.5, so by case id.
    assert [c.case_id for c in summary.unstable] == ["b", "c"]
    assert summary.mean.mean == pytest.approx((1 + 0.5 + 0.75 + 0) / 4)
    assert summary.mean.n == 4
    assert summary.consistency == pytest.approx((1 + 0.5 + 0.5) / 3)
    ks = {p.k: p for p in summary.pass_k}
    assert sorted(ks) == [1, 2, 3]  # no case has 9 samples
    assert ks[1].cases == 4
    assert ks[1].pass_at_k.mean == pytest.approx((1 + 0.5 + 0.75 + 0) / 4)
    assert ks[1].pass_hat_k.mean == ks[1].pass_at_k.mean
    # k = 2 over a, b, c: pass@2 = (1 + 1 + 1) / 3; pass^2 = (1 + 0 + C(3,2)/C(4,2)) / 3.
    assert ks[2].cases == 3
    assert ks[2].pass_at_k.mean == pytest.approx(1.0)
    assert ks[2].pass_hat_k.mean == pytest.approx((1 + 0 + 0.5) / 3)
    # k = 3 over a and c: pass^3 = (1 + C(3,3)/C(4,3)) / 2.
    assert ks[3].cases == 2
    assert ks[3].pass_hat_k.mean == pytest.approx((1 + 0.25) / 2)


def test_summary_threshold_and_validation() -> None:
    strict = summarise("judge", {"x": [0.75, 1.0, 0.75]}, threshold=1.0, resamples=200)
    assert strict.cases[0].passes == 1
    assert strict.cases[0].unstable
    loose = summarise("judge", {"x": [0.75, 1.0, 0.75]}, resamples=200)
    assert loose.cases[0].passes == 3
    assert not loose.unstable
    single = summarise("exact", {"x": [1.0], "y": [0.0]}, resamples=200)
    assert single.consistency is None
    assert single.unstable == []
    with pytest.raises(ValueError, match="threshold"):
        summarise("m", {"x": [1.0]}, threshold=1.5)
    with pytest.raises(ValueError, match="k must be at least 1"):
        summarise("m", {"x": [1.0]}, ks=(0,))
    with pytest.raises(ValueError, match="no case has a score"):
        summarise("m", {"x": []})
    with pytest.raises(ValueError, match="'x': scores must be finite"):
        summarise("m", {"x": [1.0, math.inf]})


def test_summary_flags_the_cases_a_single_sample_decides_by_luck() -> None:
    rng = np.random.default_rng(11)
    p = np.r_[np.ones(30), np.zeros(30), np.full(20, 0.5)]
    draws = rng.random((80, 10)) < p[:, None]
    scores = {f"c{i:02d}": [float(v) for v in row] for i, row in enumerate(draws)}
    summary = summarise("exact", scores, ks=(1, 5, 10), resamples=500)
    flagged = {c.case_id for c in summary.unstable}
    # The 20 coin-flip cases are all unstable (each has 10 samples, so a run of
    # all-equal samples has probability 2 / 1024); the 60 settled ones never are.
    assert flagged == {f"c{i:02d}" for i in range(60, 80)}
    ks = {k.k: k for k in summary.pass_k}
    assert ks[1].pass_at_k.mean == pytest.approx(summary.mean.mean)
    # Best of 5 rescues nearly every coin-flip case; 5 out of 5 almost none.
    assert ks[5].pass_at_k.mean > 0.6
    assert ks[5].pass_hat_k.mean < 0.4
    assert ks[10].pass_at_k.low <= ks[10].pass_at_k.mean <= ks[10].pass_at_k.high


# The two-level bootstrap ------------------------------------------------------


def test_sample_matrix_pads_ragged_rows() -> None:
    m = sample_matrix([[1.0, 0.0, 1.0], [0.5], []])
    assert m.shape == (3, 3)
    assert np.array_equal(m[0], [1.0, 0.0, 1.0])
    assert m[1, 0] == 0.5
    assert np.isnan(m[1, 1:]).all()
    assert np.isnan(m[2]).all()
    assert np.array_equal(sample_matrix(m), m, equal_nan=True)
    with pytest.raises(ValueError, match="two-dimensional"):
        sample_matrix(np.zeros(3))
    with pytest.raises(ValueError, match="finite"):
        sample_matrix(np.array([[1.0, np.inf]]))
    with pytest.raises(ValueError, match="finite"):
        sample_matrix([[1.0, math.nan]])


def test_two_level_degenerate_and_invalid() -> None:
    same = two_level_bootstrap_ci([[0.5, 0.5], [0.5]])
    assert (same.mean, same.low, same.high, same.n) == (0.5, 0.5, 0.5, 2)
    with pytest.raises(ValueError, match="no values"):
        two_level_bootstrap_ci([[], []])
    with pytest.raises(ValueError, match="confidence"):
        two_level_bootstrap_ci([[0.0, 1.0]], confidence=0)
    with pytest.raises(ValueError, match="resamples"):
        two_level_bootstrap_ci([[0.0, 1.0]], resamples=50)


def test_two_level_with_one_sample_per_case_is_the_case_bootstrap() -> None:
    values = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.25]
    one = two_level_bootstrap_ci([[v] for v in values], seed=3)
    assert one == bootstrap_ci(values, seed=3)
    # NaN padding does not change it either.
    padded = np.array([[v, np.nan] for v in values])
    assert two_level_bootstrap_ci(padded, seed=3) == one


def test_two_level_mean_is_the_mean_of_case_means_and_skips_empty_cases() -> None:
    ci = two_level_bootstrap_ci([[1, 0, 1, 1], [0.0], [1.0, 1.0], []], resamples=2000)
    assert ci.mean == pytest.approx((0.75 + 0 + 1) / 3)
    assert ci.n == 3
    assert 0 <= ci.low < ci.mean < ci.high <= 1


def test_one_case_still_has_sampling_noise() -> None:
    # The case bootstrap of a single case mean is a point; the two-level one is not.
    ci = two_level_bootstrap_ci([[1, 0, 1, 1, 0, 1, 1, 1, 0, 1]], resamples=4000, seed=1)
    assert ci.n == 1
    assert ci.mean == pytest.approx(0.7)
    assert ci.low <= 0.5
    assert ci.high >= 0.9


def test_two_level_is_reproducible_and_chunked_identically(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(2)
    x = (rng.random((40, 6)) < 0.7).astype(float)
    x[::3, 4:] = np.nan
    a = two_level_bootstrap_ci(x, resamples=600, seed=9)
    assert a == two_level_bootstrap_ci(x, resamples=600, seed=9)
    assert a != two_level_bootstrap_ci(x, resamples=600, seed=10)
    monkeypatch.setattr(stats_module, "_CHUNK_ELEMENTS", 1)
    tiny_chunks = two_level_bootstrap_ci(x, resamples=600, seed=9)
    # Chunking changes the draw order, not the method: the same interval to MC noise.
    assert tiny_chunks.mean == a.mean
    assert abs(tiny_chunks.low - a.low) < 0.03
    assert abs(tiny_chunks.high - a.high) < 0.03


def test_resampled_samples_stay_within_their_case() -> None:
    # Case 0 only ever scores 0 and case 1 only 1, so every resample's mean is
    # (#case-1 draws) / 2: 0, 0.5 or 1. A slot borrowing a value from the other
    # case, or from the NaN padding, would produce anything else.
    x = np.array([[0.0, 0.0, 0.0], [1.0, np.nan, np.nan]])
    values, counts = _compact(x)
    rng = np.random.default_rng(0)
    drawn = rng.integers(0, 2, size=(500, 2))
    means = _resampled_case_means(values, counts, drawn, rng)
    assert set(np.unique(means)) <= {0.0, 0.5, 1.0}
    assert np.array_equal(means, drawn.sum(axis=1) / 2)


def _coverage(alpha: float, beta: float, n: int, m: int, sims: int) -> tuple[float, float, float]:
    """Coverage of the population mean score by the two-level interval, by the
    case bootstrap of case means, and by a bootstrap that treats every sample
    as an independent case."""
    rng = np.random.default_rng(7)
    truth = alpha / (alpha + beta)
    hits = np.zeros(3)
    for s in range(sims):
        p = rng.beta(alpha, beta, size=n)
        x = (rng.random((n, m)) < p[:, None]).astype(float)
        for i, ci in enumerate(
            (
                two_level_bootstrap_ci(x, resamples=500, seed=s),
                bootstrap_ci(x.mean(axis=1), resamples=500, seed=s),
                bootstrap_ci(x.ravel(), resamples=500, seed=s),
            )
        ):
            hits[i] += ci.low <= truth <= ci.high
    two, case, flat = hits / sims
    return float(two), float(case), float(flat)


def test_two_level_coverage_and_the_broken_flat_bootstrap() -> None:
    """Cases whose pass rates vary a lot (Beta(0.5, 0.5)), 5 samples each, 60
    cases, 300 simulated runs. The two-level interval covers at least the
    nominal 95% (it counts within-case noise a little twice, so it errs wide);
    treating the 300 samples as independent cases ignores that samples of one
    case are alike and covers far less (about 79%)."""
    two, case, flat = _coverage(0.5, 0.5, 60, 5, 300)
    assert two >= 0.93
    assert two <= 0.995
    assert case >= 0.92
    assert flat < 0.86


def test_paired_two_level() -> None:
    base: list[list[float]] = [[1, 1, 0], [0, 0], [1.0]]
    cand: list[list[float]] = [[1, 1, 1], [0, 1], [1.0]]
    ci = paired_two_level_bootstrap_ci(base, cand, resamples=2000)
    assert ci.n == 3
    assert ci.mean == pytest.approx(((1 - 2 / 3) + 0.5 + 0) / 3)
    assert ci.low <= ci.mean <= ci.high
    # Equal runs with no sampling noise: a point at zero.
    same = paired_two_level_bootstrap_ci([[1, 1], [0, 0]], [[1, 1], [0, 0]], resamples=200)
    assert (same.low, same.high) == (0.0, 0.0)
    # One sample per case: the paired bootstrap of differences, draw for draw.
    b, c = [0.0, 1.0, 1.0, 0.5], [1.0, 1.0, 0.0, 1.0]
    assert paired_two_level_bootstrap_ci(
        [[v] for v in b], [[v] for v in c], seed=4
    ) == bootstrap_ci(np.subtract(c, b), seed=4)
    # Cases missing from either run are left out.
    gap = paired_two_level_bootstrap_ci([[1.0], [], [0.0, 1.0]], [[0.0], [1.0], []])
    assert gap.n == 1
    assert gap.mean == -1.0
    with pytest.raises(ValueError, match="one row per case"):
        paired_two_level_bootstrap_ci([[1.0]], [[1.0], [0.0]])
    with pytest.raises(ValueError, match="share no scored cases"):
        paired_two_level_bootstrap_ci([[1.0], []], [[], [1.0]])
    with pytest.raises(ValueError, match="resamples"):
        paired_two_level_bootstrap_ci([[1.0]], [[1.0]], resamples=5)


def test_pairing_removes_case_difficulty() -> None:
    """Two runs of the same system over cases of very different difficulty: the
    paired interval for the difference covers 0 and is far narrower than one
    built from independent case draws for each run."""
    rng = np.random.default_rng(5)
    widths, unpaired_widths, covered = [], [], 0
    for s in range(60):
        p = rng.beta(0.5, 0.5, size=50)
        base = (rng.random((50, 4)) < p[:, None]).astype(float)
        cand = (rng.random((50, 4)) < p[:, None]).astype(float)
        ci = paired_two_level_bootstrap_ci(base, cand, resamples=400, seed=s)
        covered += ci.low <= 0 <= ci.high
        widths.append(ci.high - ci.low)
        b = two_level_bootstrap_ci(base, resamples=400, seed=s)
        c = two_level_bootstrap_ci(cand, resamples=400, seed=s + 1000)
        # Independent intervals combine in quadrature.
        unpaired_widths.append(math.hypot(b.high - b.low, c.high - c.low))
    assert covered >= 55
    assert np.mean(widths) < 0.75 * np.mean(unpaired_widths)
