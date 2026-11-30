"""Power analysis: analytic sizing against values worked out by hand, its
inverse (the minimum detectable effect), the simulated gate against the real
sign-flip test, Monte Carlo checks that a planned size gives the power it
promises when the real gate decides, the minimum detectable effect in every
comparison, and ``evalkit plan`` through the library, the CLI and the API."""

import asyncio
import io
import json
import math
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import httpx2
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sqlalchemy.orm import Session, sessionmaker

from evalkit import power, stats
from evalkit.api import BodyLimit, create_app
from evalkit.cli import main
from evalkit.config import Settings
from evalkit.datasets import Case, import_dataset
from evalkit.errors import InvalidInputError, PreconditionError
from evalkit.power import (
    MAX_SIMULATED_CASES,
    detection_power,
    gate_detects,
    lattice_step,
    min_testable_cases,
    minimum_detectable_effect,
    parse_effects,
    plan_metric,
    required_cases,
    simulate_power,
    simulated_required_cases,
)
from evalkit.report import compare_runs, plan_runs
from evalkit.runner import Runner
from evalkit.runspec import RunConfig
from tests.fake_anthropic import FakeAnthropic

Z95 = 1.959963984540054
Z80 = 0.8416212335729143
Draw = Callable[[np.random.Generator, int], np.ndarray]


# Analytic sizing ------------------------------------------------------------------


def test_the_fewest_cases_any_verdict_needs() -> None:
    # The exact test's smallest p-value is 2 / 2^n.
    assert min_testable_cases(0.05) == 6  # 2/64 = 0.031; 2/32 = 0.0625 is not below 0.05
    assert min_testable_cases(0.01) == 8  # 2/256 = 0.0078; 2/128 = 0.0156
    assert min_testable_cases(0.025) == 7  # two metrics at alpha 0.05
    assert min_testable_cases(0.5) == 3
    # The real test agrees: all differences one sign is significant exactly from there.
    for alpha in (0.05, 0.01, 0.025):
        n = min_testable_cases(alpha)
        assert stats.permutation_test([-1.0] * n) < alpha
        assert stats.permutation_test([-1.0] * (n - 1)) >= alpha
    assert power.EXACT_SIGN_FLIP_MAX_N == stats.EXACT_PERMUTATION_MAX_N


def test_required_cases_worked_out_by_hand() -> None:
    # sd 0.3, a 5-point drop, alpha 0.05, 80% power. Under sign flips the test's
    # scale is sqrt(sd^2 + effect^2), so
    # n = ((1.95996 * sqrt(0.09 + 0.0025) + 0.84162 * 0.3) / 0.05)^2
    #   = ((0.596101 + 0.252486) / 0.05)^2 = 16.97175^2 = 288.04, rounded up to 289.
    by_hand = ((Z95 * math.sqrt(0.09 + 0.0025) + Z80 * 0.3) / 0.05) ** 2
    assert by_hand == pytest.approx(288.04, abs=0.01)
    assert required_cases(0.05, 0.3) == 289
    assert detection_power(0.05, 0.3, 289) >= 0.8 > detection_power(0.05, 0.3, 288)
    # The textbook z formula, which ignores that inflation, would say 283.
    assert math.ceil(((Z95 + Z80) * 0.3 / 0.05) ** 2) == 283
    # 90% power and alpha 0.01 by the same formula:
    # ((2.57583 * 0.304138 + 1.28155 * 0.3) / 0.05)^2 = 23.357^2 = 545.6, so 546.
    z99, z90 = 2.5758293035489004, 1.2815515655446004
    expected = math.ceil(((z99 * math.hypot(0.3, 0.05) + z90 * 0.3) / 0.05) ** 2)
    assert required_cases(0.05, 0.3, alpha=0.01, power=0.9) == expected == 546
    # Twice the noise, four times the cases (to within the inflation term).
    assert required_cases(0.05, 0.6) == pytest.approx(4 * 289, rel=0.02)


def test_min_effect_can_bind() -> None:
    # The verdict also needs the mean past min_effect: (effect - m) sqrt(n) >= z80 sd.
    # With m = 0.04: n = (0.84162 * 0.3 / 0.01)^2 = 637.48, so 638.
    assert required_cases(0.05, 0.3, min_effect=0.04) == 638
    assert detection_power(0.05, 0.3, 638, min_effect=0.04) >= 0.8
    assert detection_power(0.05, 0.3, 637, min_effect=0.04) < 0.8
    # A small min_effect does not change the answer.
    assert required_cases(0.05, 0.3, min_effect=0.02) == 289
    # An effect not above min_effect is never a verdict.
    assert required_cases(0.05, 0.3, min_effect=0.05) is None
    assert detection_power(0.05, 0.3, 10_000, min_effect=0.05) == pytest.approx(0.5, abs=1e-9)
    mde = minimum_detectable_effect(400, 0.3, min_effect=0.04)
    assert mde == pytest.approx(0.04 + Z80 * 0.3 / 20)


def test_no_noise_and_too_few_cases() -> None:
    assert required_cases(0.05, 0.0) == 6
    assert detection_power(0.05, 0.0, 6) == 1.0
    assert detection_power(0.05, 0.0, 6, min_effect=0.05) == 0.0
    assert detection_power(0.05, 0.3, 5) == 0.0
    assert detection_power(0.0, 0.3, 100) == 0.0
    assert minimum_detectable_effect(100, 0.0) is None
    assert minimum_detectable_effect(5, 0.3) is None
    # At the floor the analytic answer exists but is large.
    found = minimum_detectable_effect(6, 0.3)
    assert found is not None
    assert found > 0.3


def test_minimum_detectable_effect_worked_out_by_hand() -> None:
    # n = 100, sd = 0.3: the larger root of (10 e - 0.84162 * 0.3)^2 = 1.95996^2 (0.09 + e^2):
    # e = 0.3 (10 * 0.84162 + 1.95996 * sqrt(100 - 3.84146 + 0.70831)) / (100 - 3.84146)
    by_hand = 0.3 * (10 * Z80 + Z95 * math.sqrt(100 - Z95**2 + Z80**2)) / (100 - Z95**2)
    assert by_hand == pytest.approx(0.0864, abs=1e-4)
    assert minimum_detectable_effect(100, 0.3) == pytest.approx(by_hand)
    assert detection_power(by_hand, 0.3, 100) == pytest.approx(0.8, abs=1e-12)


@settings(max_examples=200, deadline=None)
@given(
    n=st.integers(min_value=8, max_value=1_000_000),
    sd=st.floats(min_value=1e-3, max_value=2.0),
    target=st.sampled_from([0.5, 0.8, 0.9, 0.95]),
    alpha=st.sampled_from([0.01, 0.05, 0.1, 0.025]),
    min_effect=st.sampled_from([0.0, 0.001, 0.01]),
)
def test_minimum_detectable_effect_inverts_required_cases(
    n: int, sd: float, target: float, alpha: float, min_effect: float
) -> None:
    mde = minimum_detectable_effect(n, sd, alpha=alpha, power=target, min_effect=min_effect)
    if mde is None:
        assert n <= Z95**2 + 3 or n < min_testable_cases(alpha)
        return
    assert detection_power(mde, sd, n, alpha=alpha, min_effect=min_effect) == pytest.approx(
        target, abs=1e-9
    )
    found = required_cases(mde * (1 + 1e-9), sd, alpha=alpha, power=target, min_effect=min_effect)
    assert found is not None
    assert found <= n
    smaller = required_cases(mde * 0.99, sd, alpha=alpha, power=target, min_effect=min_effect)
    assert smaller is None or smaller > n


@settings(max_examples=200, deadline=None)
@given(
    effect=st.floats(min_value=1e-3, max_value=1.0),
    sd=st.floats(min_value=1e-3, max_value=2.0),
    n=st.integers(min_value=6, max_value=100_000),
)
def test_power_grows_with_cases_and_effect_and_falls_with_noise(
    effect: float, sd: float, n: int
) -> None:
    p = detection_power(effect, sd, n)
    assert 0.0 <= p <= 1.0
    assert detection_power(effect, sd, n + 10) >= p - 1e-12
    assert detection_power(effect * 1.1, sd, n) >= p - 1e-12
    assert detection_power(effect, sd * 1.1, n) <= p + 1e-12
    needed = required_cases(effect, sd)
    assert needed is not None
    assert detection_power(effect, sd, needed) >= 0.8
    if needed > min_testable_cases(0.05):
        assert detection_power(effect, sd, needed - 1) < 0.8


def test_arguments_are_checked() -> None:
    for call in (
        lambda: required_cases(0.05, 0.3, alpha=0.0),
        lambda: required_cases(0.05, 0.3, alpha=1.0),
        lambda: required_cases(0.05, 0.3, power=0.4),
        lambda: required_cases(0.05, 0.3, power=1.0),
        lambda: required_cases(0.0, 0.3),
        lambda: required_cases(math.inf, 0.3),
        lambda: required_cases(0.05, -0.1),
        lambda: required_cases(0.05, math.nan),
        lambda: required_cases(0.05, 0.3, min_effect=-0.01),
        lambda: detection_power(-0.05, 0.3, 100),
        lambda: minimum_detectable_effect(100, 0.3, power=0.3),
        lambda: simulate_power([0.1], 0.05, 100),
        lambda: simulate_power([0.1, math.nan], 0.05, 100),
        lambda: simulate_power([0.1, 0.2], 0.05, 100, simulations=10),
        lambda: simulate_power([0.1, 0.2], 0.05, 0),
        lambda: simulated_required_cases([0.1, 0.2], 0.0),
        lambda: gate_detects(np.zeros(3), alpha=0.05, min_effect=0.0, direction="worse"),
        lambda: plan_metric("m", np.zeros(3), np.zeros(3), tests=0),
        lambda: plan_metric("m", np.zeros(3), np.zeros(3), cases=0),
        lambda: plan_metric("m", np.zeros(3), np.zeros(3), effect=-1.0),
        lambda: plan_metric("m", np.zeros(3), np.zeros(4)),
    ):
        with pytest.raises(ValueError):  # noqa: PT011 - each call has its own message
            call()
    with pytest.raises(InvalidInputError, match="at least two cases"):
        plan_metric("m", np.array([0.0, np.nan]), np.array([1.0, 1.0]))


def test_parse_effects() -> None:
    assert parse_effects([]) == (None, {})
    assert parse_effects(["0.05", "exact=0.1", "a=b=0.2"]) == (0.05, {"exact": 0.1, "a=b": 0.2})
    for bad, message in (
        ("x", "not a number"),
        ("0", "above 0"),
        ("-0.1", "above 0"),
        ("nan", "above 0"),
        ("=0.1", "names no metric"),
    ):
        with pytest.raises(InvalidInputError, match=message):
            parse_effects([bad])


# The simulated gate ---------------------------------------------------------------


def test_simulated_decisions_equal_the_exact_test_up_to_16_pairs() -> None:
    rng = np.random.default_rng(3)
    # Enumerating 2^16 patterns per row is slow in stats, so fewer rows at 16.
    for n, rows in ((6, 150), (9, 150), (12, 100), (16, 30)):
        # Pass/fail differences: many ties and exact zeros, the hard case for the
        # floating-point slack.
        samples = np.asarray(
            rng.choice([-1.0, 0.0, 0.5, 1.0], size=(rows, n), p=[0.45, 0.2, 0.2, 0.15]),
            dtype=np.float64,
        )
        samples[0] = 0.0
        significant = [stats.permutation_test(row) < 0.05 for row in samples]
        worse = gate_detects(samples, alpha=0.05, min_effect=0.0, direction="worse")
        better = gate_detects(samples, alpha=0.05, min_effect=0.0, direction="better")
        means = samples.mean(axis=1)
        assert worse.tolist() == [p and m < 0 for p, m in zip(significant, means, strict=True)]
        assert better.tolist() == [p and m > 0 for p, m in zip(significant, means, strict=True)]
        assert any(worse)
        assert not all(worse)


def test_simulated_decisions_match_the_monte_carlo_test_above_16_pairs() -> None:
    rng = np.random.default_rng(4)
    samples = rng.normal(-0.06, 0.3, size=(300, 80))
    found = gate_detects(samples, alpha=0.05, min_effect=0.0, direction="worse")
    expected = np.array(
        [
            stats.permutation_test(row, seed=i) < 0.05 and row.mean() < 0
            for i, row in enumerate(samples)
        ]
    )
    # The gate's 10,000 random flips put its p-value within about 0.002 of the
    # limit the simulation uses, so only rows right at alpha can differ.
    assert np.mean(found == expected) >= 0.98
    assert 0.3 < found.mean() < 0.9
    # min_effect removes the small drops.
    strict = gate_detects(samples, alpha=0.05, min_effect=0.05, direction="worse")
    assert strict.tolist() == (found & (samples.mean(axis=1) < -0.05)).tolist()


def test_ties_on_a_lattice_are_counted_as_the_gate_counts_them() -> None:
    rng = np.random.default_rng(10)
    u = rng.random((400, 120))
    samples = np.where(u < 0.2, -1.0, np.where(u < 0.3, 1.0, 0.0))
    expected = np.array(
        [
            stats.permutation_test(row, seed=i) < 0.05 and row.mean() < 0
            for i, row in enumerate(samples)
        ]
    )
    corrected = gate_detects(samples, alpha=0.05, min_effect=0.0, direction="worse", step=1.0)
    plain = gate_detects(samples, alpha=0.05, min_effect=0.0, direction="worse")
    assert np.mean(corrected == expected) >= 0.98
    # Without the correction the tie at the observed sum is dropped and the
    # simulated gate rejects rows the real one does not.
    assert int(np.count_nonzero(plain & ~expected)) > int(np.count_nonzero(corrected & ~expected))


def test_lattice_step() -> None:
    assert lattice_step([-1.0, 0.0, 1.0, 1.0]) == 1.0
    assert lattice_step([0.25, -0.5, 0.75, 0.0]) == 0.25
    assert lattice_step([1 / 3, 2 / 3, -1.0]) == pytest.approx(1 / 3)
    assert lattice_step([0.0, 0.0]) == 0.0
    assert lattice_step([0.1, 0.13, -0.27]) == 0.0
    assert lattice_step(np.random.default_rng(1).normal(size=50)) == 0.0
    assert lattice_step([0.001, 2.0]) == 0.0  # 2,000 steps is not a lattice
    # The correction raises the size, and the MDE, by a little.
    assert required_cases(0.1, math.sqrt(0.29), step=1.0) == 253
    assert required_cases(0.1, math.sqrt(0.29)) == 234
    plain_mde = minimum_detectable_effect(300, 0.5)
    corrected_mde = minimum_detectable_effect(300, 0.5, step=1.0)
    assert plain_mde is not None
    assert corrected_mde is not None
    assert plain_mde < corrected_mde < plain_mde * 1.05
    assert detection_power(corrected_mde, 0.5, 300, step=1.0) == pytest.approx(0.8, abs=1e-9)
    with pytest.raises(ValueError, match="step"):
        detection_power(0.1, 0.5, 300, step=-1.0)


def test_simulated_sizing_agrees_with_the_analytic_answer_for_smooth_differences() -> None:
    rng = np.random.default_rng(5)
    diffs = rng.normal(0.0, 0.3, size=5_000)
    sd = float(diffs.std(ddof=1))
    analytic = required_cases(0.05, sd)
    assert analytic is not None
    simulated = simulated_required_cases(diffs, 0.05, start=analytic, seed=1)
    assert simulated is not None
    assert simulated == pytest.approx(analytic, rel=0.06)
    assert simulate_power(diffs, 0.05, analytic, seed=1) == pytest.approx(0.8, abs=0.03)
    # Seeded: the same search gives the same answer.
    assert simulated_required_cases(diffs, 0.05, start=analytic, seed=1) == simulated
    # Starting too low doubles up; an effect inside min_effect is never reached;
    # a size above the cap is not simulated.
    assert simulated_required_cases(diffs, 0.05, start=10, seed=1) == pytest.approx(
        simulated, rel=0.06
    )
    assert simulated_required_cases(diffs, 0.05, min_effect=0.05) is None
    assert simulated_required_cases(diffs, 0.002, simulations=200) is None
    assert simulated_required_cases(diffs, 0.05, alpha=1e-7, max_cases=20) is None


# Monte Carlo against the real gate ----------------------------------------------------


def gate_power(draw: Draw, n: int, *, trials: int, min_effect: float = 0.0) -> float:
    """Share of ``trials`` fresh comparisons of ``n`` pairs, drawn from the true
    distribution, that the real gate's test (stats.permutation_test and the
    verdict rule in stats.compare_aligned) calls worse."""
    rng = np.random.default_rng(1234)
    worse = 0
    for i in range(trials):
        d = draw(rng, n)
        p = stats.permutation_test(d, resamples=2_000, seed=i)
        worse += int(p < 0.05 and d.mean() < -min_effect)
    return worse / trials


def normal_draw(effect: float, sd: float) -> Draw:
    return lambda rng, n: rng.normal(-effect, sd, size=n)


def pass_fail_draw(lost: float, gained: float) -> Draw:
    """Pass/fail cases: a pair loses a pass with chance ``lost`` and gains one
    with chance ``gained``, so the true drop is lost - gained and the SD of the
    differences sqrt(lost + gained - (lost - gained)^2)."""

    def draw(rng: np.random.Generator, n: int) -> np.ndarray:
        u = rng.random(n)
        return np.where(u < lost, -1.0, np.where(u < lost + gained, 1.0, 0.0))

    return draw


def test_planned_sizes_give_the_promised_power_when_the_real_gate_decides() -> None:
    """The ``Done when`` check: at the size ``evalkit plan`` gives for 80% power,
    1,000 fresh comparisons decided by the real gate detect the planted drop
    80% +/- 3 points of the time, for smooth and for pass/fail scores, and with
    min_effect binding."""
    sd = 0.15 * math.sqrt(2)  # two runs with independent noise of SD 0.15 per case
    n = required_cases(0.04, sd)
    # ((1.95996 * sqrt(0.045 + 0.0016) + 0.84162 * 0.21213) / 0.04)^2 = 226.2, so 227.
    assert n == 227
    assert gate_power(normal_draw(0.04, sd), n, trials=1_000) == pytest.approx(0.8, abs=0.03)

    # Pass/fail differences lie on a lattice of step 1, so the plan corrects for
    # ties: without the correction it says 234, which the real gate detects 77%
    # of the time (outside the band), which is why the correction exists.
    lost, gained = 0.20, 0.10
    sd_pf = math.sqrt(lost + gained - (lost - gained) ** 2)
    n_pf = required_cases(0.10, sd_pf, step=1.0)
    # sd = sqrt(0.3 - 0.01) = 0.5385: ((1.95996 * 0.5477 + 0.84162 * 0.5385) / 0.1)^2
    # = 233.09, so 234 without the correction; with it, 253.
    assert n_pf == 253
    power_pf = gate_power(pass_fail_draw(lost, gained), n_pf, trials=1_000)
    assert power_pf == pytest.approx(0.8, abs=0.03)

    n_min = required_cases(0.04, sd, min_effect=0.03)
    assert n_min == 319
    found = gate_power(normal_draw(0.04, sd), n_min, trials=1_000, min_effect=0.03)
    assert found == pytest.approx(0.8, abs=0.03)


def test_the_minimum_detectable_effect_is_detected_with_the_promised_power() -> None:
    sd = 0.15 * math.sqrt(2)
    mde = minimum_detectable_effect(150, sd)
    assert mde is not None
    assert mde == pytest.approx(0.0494, abs=1e-4)
    assert gate_power(normal_draw(mde, sd), 150, trials=1_000) == pytest.approx(0.8, abs=0.03)
    # Half the MDE is detected far less often.
    assert gate_power(normal_draw(mde / 2, sd), 150, trials=400) < 0.4


def test_small_pass_fail_samples_are_sized_by_simulation() -> None:
    """At a handful of pass/fail pairs the analytic form is only a guide; the
    simulated size, replayed by the real exact test, keeps its promise."""
    lost, gained = 0.55, 0.05
    rng = np.random.default_rng(6)
    pilot_diffs = pass_fail_draw(lost, gained)(rng, 20_000)
    simulated = simulated_required_cases(pilot_diffs, 0.5, start=8, seed=2)
    assert simulated is not None
    assert simulated <= power.EXACT_SIGN_FLIP_MAX_N + 2
    found = gate_power(pass_fail_draw(lost, gained), simulated, trials=1_000)
    assert found >= 0.8 - 0.03


# Plans from pilot scores ----------------------------------------------------------------


def test_plan_metric_from_pilot_scores() -> None:
    rng = np.random.default_rng(7)
    difficulty = rng.random(200)
    base = difficulty + rng.normal(0, 0.1, 200)
    cand = difficulty + rng.normal(0, 0.1, 200) - 0.01
    base[3] = np.nan  # a case one run could not score is left out
    plan = plan_metric("acc", base, cand, effect=0.03, tests=2, cases=1_000, dataset_cases=100)
    p = plan.pilot
    keep = ~np.isnan(base)
    d = cand[keep] - base[keep]
    assert p.n_pairs == 199
    assert p.sd_difference == pytest.approx(float(d.std(ddof=1)))
    assert p.mean_difference == pytest.approx(float(d.mean()))
    assert p.correlation is not None
    assert p.correlation > 0.8  # difficulty cancels in the difference
    assert plan.alpha == 0.025
    assert plan.cases == required_cases(0.03, p.sd_difference, alpha=0.025)
    assert plan.cases is not None
    assert plan.simulated_cases == pytest.approx(plan.cases, rel=0.08)
    assert plan.simulated_power == pytest.approx(0.8, abs=0.03)
    assert plan.mde_pilot == minimum_detectable_effect(199, p.sd_difference, alpha=0.025)
    assert plan.mde_planned == minimum_detectable_effect(1_000, p.sd_difference, alpha=0.025)
    assert plan.power_planned == detection_power(0.03, p.sd_difference, 1_000, alpha=0.025)
    assert plan.notes == [
        f"the dataset has 100 cases, fewer than the {plan.cases:,} needed; add cases or "
        "accept a larger minimum detectable effect"
    ]
    # No effect asked for: only the minimum detectable effects.
    bare = plan_metric("acc", base, cand)
    assert (bare.effect, bare.cases, bare.simulated_cases, bare.simulated_power) == (
        None,
        None,
        None,
        None,
    )
    assert bare.mde_pilot is not None


def test_plan_metric_notes() -> None:
    same = np.array([0.0, 1.0, 1.0, 0.0] * 10)
    flat = plan_metric("acc", same, same, effect=0.05)
    assert flat.cases is None
    assert flat.mde_pilot is None
    assert flat.pilot.correlation == pytest.approx(1.0)
    assert any("agree on every case" in n for n in flat.notes)
    rng = np.random.default_rng(8)
    small = plan_metric("acc", rng.random(10), rng.random(10), effect=0.2)
    assert any("the pilot has 10 pairs" in n for n in small.notes)
    constant = plan_metric("acc", np.ones(40), rng.random(40), effect=0.05, min_effect=0.05)
    assert constant.pilot.correlation is None
    assert constant.cases is None
    assert any("not above min_effect" in n for n in constant.notes)
    tiny = plan_metric("acc", rng.random(50), rng.random(50), effect=0.004, simulations=100)
    assert tiny.cases is not None
    assert tiny.cases > MAX_SIMULATED_CASES
    assert (tiny.simulated_cases, tiny.simulated_power) == (None, None)
    assert any("simulation stops" in n for n in tiny.notes)


# Every comparison reports its minimum detectable effect -------------------------------


def test_every_comparison_has_a_minimum_detectable_effect() -> None:
    rng = np.random.default_rng(9)
    keys = [f"c{i:03d}" for i in range(120)]
    base = dict(zip(keys, rng.random(120).tolist(), strict=True))
    cand = {k: v + rng.normal(0, 0.2) for k, v in base.items()}
    other = {k: v + rng.normal(0, 0.1) for k, v in base.items()}
    (one,) = stats.compare_many({"a": (base, cand)}, resamples=1_000)
    d = np.array([cand[k] - base[k] for k in sorted(keys)])
    assert one.mde == pytest.approx(minimum_detectable_effect(120, float(d.std(ddof=1))))
    # Two metrics share a Holm family: each MDE is at alpha / 2, so larger.
    two = stats.compare_many({"a": (base, cand), "b": (base, other)}, resamples=1_000)
    assert two[0].mde == pytest.approx(
        minimum_detectable_effect(120, float(d.std(ddof=1)), alpha=0.025)
    )
    assert two[0].mde is not None
    assert one.mde is not None
    assert two[0].mde > one.mde
    # min_effect raises it; identical runs and too few pairs have none.
    (strict,) = stats.compare_many({"a": (base, cand)}, resamples=1_000, min_effect=0.1)
    assert strict.mde is not None
    assert strict.mde > 0.1
    (same,) = stats.compare_many({"a": (base, base)}, resamples=1_000)
    assert same.mde is None
    few = {k: base[k] for k in keys[:4]}
    (tiny,) = stats.compare_many({"a": (few, {k: v + 0.1 for k, v in few.items()})})
    assert tiny.mde is None


# evalkit plan over stored runs -----------------------------------------------------------


IDS = [f"q{i:03d}" for i in range(400)]


def run_config(seed: int) -> RunConfig:
    return RunConfig.model_validate(
        {
            "label": f"pilot{seed}",
            "dataset": {"name": "support"},
            "target": {"type": "fake", "accuracy": 0.8, "seed": seed},
            "scorers": [{"type": "exact"}, {"type": "token_f1", "gate": False}],
        }
    )


def cases() -> list[Case]:
    return [Case(id=i, input={"q": i}, expected=f"answer {i}") for i in IDS]


@pytest.fixture
def pilot_runs(sessions: sessionmaker[Session]) -> tuple[str, str]:
    with sessions() as s:
        import_dataset(s, "support", cases())
    runner = Runner(sessions, Settings.from_env({}))
    ids = []
    for seed in (1, 2):
        run = runner.create_run(run_config(seed))
        asyncio.run(runner.execute(run.id))
        ids.append(run.id)
    return ids[0], ids[1]


def test_plan_runs(sessions: sessionmaker[Session], pilot_runs: tuple[str, str]) -> None:
    base, cand = pilot_runs
    with sessions() as s:
        report = plan_runs(s, base, cand, effect=0.1, cases=2_000)
        compared = compare_runs(s, base, cand)
        both = plan_runs(s, base, cand, metrics=["exact", "token_f1"], effects={"exact": 0.05})
    assert (report.dataset, report.dataset_version, report.dataset_cases) == ("support", 1, 400)
    assert (report.tests, report.alpha, report.power) == (1, 0.05, 0.8)
    (plan,) = report.plans  # only the gated metric, as the gate would compare
    assert plan.metric == "exact"
    assert plan.pilot.n_pairs == 400
    # Two independent 80% runs: differences have variance about 2 * 0.8 * 0.2 = 0.32.
    assert plan.pilot.sd_difference == pytest.approx(math.sqrt(0.32), rel=0.1)
    assert plan.step == 1.0  # pass/fail scores
    assert plan.cases == required_cases(0.1, plan.pilot.sd_difference, step=1.0)
    assert plan.simulated_power == pytest.approx(0.8, abs=0.03)
    # The comparison of the same two runs reports the same minimum detectable effect.
    assert compared.comparisons[0].mde == pytest.approx(plan.mde_pilot)
    assert plan.mde_planned is not None
    assert plan.mde_pilot is not None
    assert plan.mde_planned < plan.mde_pilot
    assert both.tests == 2
    assert [p.metric for p in both.plans] == ["exact", "token_f1"]
    assert [p.effect for p in both.plans] == [0.05, None]
    assert both.plans[0].alpha == 0.025
    with sessions() as s:
        with pytest.raises(InvalidInputError, match="effect given for metric"):
            plan_runs(s, base, cand, effects={"nope": 0.1})
        with pytest.raises(InvalidInputError, match="at least 100 simulations"):
            plan_runs(s, base, cand, simulations=10)
        with pytest.raises(InvalidInputError, match="cases must be at least 1"):
            plan_runs(s, base, cand, cases=0)
        with pytest.raises(InvalidInputError, match="power must be"):
            plan_runs(s, base, cand, power=0.2)
        with pytest.raises(InvalidInputError, match="not in both runs"):
            plan_runs(s, base, cand, metrics=["nope"])


def test_plan_refuses_a_run_that_is_not_completed(sessions: sessionmaker[Session]) -> None:
    with sessions() as s:
        import_dataset(s, "support", cases())
    runner = Runner(sessions, Settings.from_env({}))
    done = runner.create_run(run_config(1))
    asyncio.run(runner.execute(done.id))
    queued = runner.create_run(run_config(2))
    with sessions() as s, pytest.raises(PreconditionError, match="not completed"):
        plan_runs(s, done.id, queued.id)


def cli(db: str, *args: str) -> tuple[int, str]:
    out = io.StringIO()
    return main(["--database-url", db, *args], out=out), out.getvalue()


def test_cli_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("ANTHROPIC_API_KEY", "EVALKIT_DATABASE_URL"):
        monkeypatch.delenv(var, raising=False)
    db = f"sqlite:///{tmp_path / 'cli.db'}"
    data = tmp_path / "support.jsonl"
    data.write_text("".join(c.canonical() + "\n" for c in cases()))
    assert cli(db, "dataset", "import", "support", str(data))[0] == 0
    for seed in (1, 2):
        cfg = tmp_path / f"pilot{seed}.toml"
        cfg.write_text(
            f'label = "pilot{seed}"\n[dataset]\nname = "support"\n'
            f'[target]\ntype = "fake"\naccuracy = 0.8\nseed = {seed}\n'
            '[[scorers]]\ntype = "exact"\n'
        )
        assert cli(db, "run", str(cfg))[0] == 0
    code, text = cli(
        db, "plan", "label:pilot1", "label:pilot2", "--effect", "0.1", "--cases", "1000"
    )
    assert code == 0, text
    assert "alpha 0.05  power 80%" in text
    assert "dataset support v1: 400 cases" in text
    assert "MDE@1,000" in text
    row = next(line for line in text.splitlines() if line.startswith("exact"))
    assert row.split()[1] == "400"
    assert "exact: " in text
    assert "power for 10.0% at 1,000 cases" in text
    code, raw = cli(db, "plan", "label:pilot1", "label:pilot2", "--effect", "exact=0.05", "--json")
    assert code == 0
    body = json.loads(raw)
    (plan,) = body["plans"]
    assert plan["effect"] == 0.05
    assert plan["cases"] > 400
    assert any("the dataset has 400 cases" in n for n in plan["notes"])
    assert (
        "the dataset has 400 cases"
        in cli(db, "plan", "label:pilot1", "label:pilot2", "--effect", "0.05")[1]
    )
    # The comparison of the same pilot shows the MDE column.
    compare_text = cli(db, "compare", "label:pilot1", "label:pilot2")[1]
    assert "MDE" in compare_text.splitlines()[2]
    for bad in (["--effect", "zero"], ["--effect", "nope=0.1"], ["--power", "1.5"]):
        code, _ = cli(db, "plan", "label:pilot1", "label:pilot2", *bad)
        assert code != 0


TOKEN = "test-token-0123456789"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
async def client(sessions: sessionmaker[Session]) -> AsyncIterator[httpx2.AsyncClient]:
    app = create_app(
        Settings.from_env({"EVALKIT_API_TOKENS": TOKEN}),
        sessions=sessions,
        claude=FakeAnthropic().client(),
    )
    transport = httpx2.ASGITransport(app=BodyLimit(app, 64 * 1024), raise_app_exceptions=False)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://test") as c,
    ):
        yield c


@pytest.mark.anyio
async def test_api_plan(client: httpx2.AsyncClient, pilot_runs: tuple[str, str]) -> None:
    base, cand = pilot_runs
    ok = await client.post(
        "/v1/plan",
        json={"baseline": base, "candidate": cand, "effect": 0.1, "cases": 1_000},
        headers=AUTH,
    )
    assert ok.status_code == 200, ok.text
    (plan,) = ok.json()["plans"]
    assert plan["metric"] == "exact"
    assert plan["pilot"]["n_pairs"] == 400
    assert plan["cases"] == required_cases(0.1, plan["pilot"]["sd_difference"], step=1.0)
    compared = await client.post(
        "/v1/compare", json={"baseline": base, "candidate": cand}, headers=AUTH
    )
    assert compared.json()["comparisons"][0]["mde"] == pytest.approx(plan["mde_pilot"])
    for body, status in (
        ({"baseline": base, "candidate": cand, "effects": {"nope": 0.1}}, 400),
        ({"baseline": base, "candidate": cand, "simulations": 50_000}, 400),
        ({"baseline": base, "candidate": cand, "power": 0.3}, 400),
        ({"baseline": base, "candidate": "missing"}, 404),
    ):
        bad = await client.post("/v1/plan", json=body, headers=AUTH)
        assert bad.status_code == status, bad.text
