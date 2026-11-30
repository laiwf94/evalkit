"""How many cases a comparison needs, and the smallest change it can see.

The gate (``evalkit.stats``) decides with a two-sided sign-flip permutation test
on per-case differences, adjusted by Holm across the gated metrics, and calls a
metric worse only when the adjusted p-value is below alpha *and* the mean
difference is larger than ``min_effect``. This module sizes that exact decision:

* A pilot (two runs over the same cases) gives the standard deviation of the
  paired differences, which is what the test's noise depends on. Case
  difficulty cancels in a difference, so this SD is usually far below the SD of
  either run's scores, and it is why a paired gate needs fewer cases.
* Analytic sizing. Under sign flips the mean difference has variance
  ``sum(d^2) / n^2``, so for large n the test rejects when
  ``|mean| > z * sqrt(E[d^2] / n)``, and ``E[d^2] = sd^2 + effect^2`` under the
  alternative. With the ``min_effect`` rule as well, the chance of a ``worse``
  verdict for a true drop ``effect`` is

      power = 1 - Phi((max(z * sqrt((sd^2 + effect^2) / n), min_effect) - effect)
                      / (sd / sqrt(n)))

  (the other tail rejects in the wrong direction and does not count). The
  number of cases and the minimum detectable effect are this solved for n and
  for the effect, in closed form.
* Ties. The test counts sign patterns *at least* as extreme as the observed
  sum, ties included. When the differences sit on a lattice of step h (0/1
  scores give -1, 0 and 1; a 1-5 grade scaled to [0, 1] gives multiples of
  0.25) the flipped sums do too, and the tie at the observed sum is a real
  probability mass. The continuity correction moves the threshold up by h / n;
  without it, 234 pass/fail pairs planned for 80% give 77% when the gate
  decides. The step is read from the pilot's differences.
* Simulation-based sizing. The analytic form assumes the mean is close to
  normal. For 0/1 scores at small n, or skewed differences, the pilot's own
  differences are resampled with weights tilted so their mean is the planned
  change (exponential tilting: the values stay the ones the pilot saw, so
  pass/fail differences stay -1, 0 and 1; for normal differences it is the
  same as a shift), and the gate's decision is replayed on each resample: the
  exact sign-flip test up to 16 pairs, its continuity-corrected normal limit
  above that (the 10,000-flip Monte Carlo test the gate runs converges to it).
* Several gated metrics share one Holm family of size m. Holm never adjusts a
  p-value by more than m, so each metric is planned at alpha / m. That is a
  lower bound on its power: the plan is never optimistic.

Everything is seeded, so a plan can be reproduced exactly.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Literal

import numpy as np
import numpy.typing as npt

from evalkit.errors import InvalidInputError

FloatArray = npt.NDArray[np.float64]
Direction = Literal["worse", "better"]

DEFAULT_POWER = 0.8
DEFAULT_SIMULATIONS = 2_000
# Pairs up to which the gate enumerates every sign pattern; equal to
# ``stats.EXACT_PERMUTATION_MAX_N`` (a test checks the two agree; stats imports
# this module, so it cannot import stats back).
EXACT_SIGN_FLIP_MAX_N = 16
# The largest planned size that is simulated: simulations x cases values are
# drawn per step of the search, so this bounds a plan to about a second.
MAX_SIMULATED_CASES = 20_000
# Below this many pilot pairs the SD of differences is itself rough (its
# relative standard error is about 1 / sqrt(2 (n - 1)), 13% at 30).
SMALL_PILOT = 30
_CHUNK_ELEMENTS = 2_000_000

_NORMAL = NormalDist()


@dataclass(frozen=True)
class Pilot:
    """What a pair of runs says about the noise in a paired comparison."""

    metric: str
    n_pairs: int
    baseline_mean: float
    candidate_mean: float
    mean_difference: float
    sd_difference: float
    # Pearson correlation of the two runs' scores; None when either is constant.
    correlation: float | None


@dataclass(frozen=True)
class MetricPlan:
    metric: str
    pilot: Pilot
    # The level each metric is planned at: alpha over the number of gated metrics.
    alpha: float
    power: float
    min_effect: float
    # The true change to detect (in score units), if one was asked for.
    effect: float | None
    # The lattice step of the pilot's differences (1 for pass/fail scores, 0 for
    # continuous ones), which sets the correction for ties.
    step: float
    # Cases needed for ``power`` at ``effect``: analytic, and by resampling the
    # pilot; None when it cannot be reached (an effect not above min_effect, or
    # more than MAX_SIMULATED_CASES for the simulation).
    cases: int | None
    simulated_cases: int | None
    # Simulated power at ``cases``: the Monte Carlo check of the analytic answer.
    simulated_power: float | None
    # The smallest true change detected with ``power`` at the pilot's size, and
    # at the size asked for with ``--cases``.
    mde_pilot: float | None
    planned_cases: int | None
    mde_planned: float | None
    power_planned: float | None
    notes: list[str] = field(default_factory=list)


def _check_alpha(alpha: float) -> None:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")


def _check_power(power: float) -> None:
    if not 0.5 <= power < 1:
        raise ValueError("power must be at least 0.5 and below 1")


def _check_common(sd: float, min_effect: float) -> None:
    if not math.isfinite(sd) or sd < 0:
        raise ValueError("sd must be finite and not negative")
    if not math.isfinite(min_effect) or min_effect < 0:
        raise ValueError("min_effect must be finite and not negative")


def _z(alpha: float) -> float:
    return _NORMAL.inv_cdf(1 - alpha / 2)


def min_testable_cases(alpha: float) -> int:
    """The fewest pairs with which the exact sign-flip test can reach p < alpha.

    Its smallest p-value is 2 / 2^n (all differences one sign), so below this
    size no change, however large, gives a verdict."""
    _check_alpha(alpha)
    n = 1
    while 2.0 / 2.0**n >= alpha:
        n += 1
    return max(n, 2)


def _check_step(step: float) -> None:
    if not math.isfinite(step) or step < 0:
        raise ValueError("step must be finite and not negative")


def lattice_step(diffs: Sequence[float] | FloatArray) -> float:
    """The step h when every difference is a whole multiple of the smallest
    non-zero one (0/1 scores: 1), else 0 (continuous differences)."""
    d = np.abs(np.asarray(diffs, dtype=np.float64))
    nonzero = d[d > 0]
    if nonzero.size == 0:
        return 0.0
    h = float(nonzero.min())
    ratio = nonzero / h
    # A lattice has few points; more than 1,000 steps is a continuous score.
    if float(ratio.max()) > 1_000 or not np.allclose(ratio, np.round(ratio), rtol=0, atol=1e-6):
        return 0.0
    return h


def detection_power(
    effect: float,
    sd: float,
    n: int,
    *,
    alpha: float = 0.05,
    min_effect: float = 0.0,
    step: float = 0.0,
) -> float:
    """Chance that the gate calls a true change of ``effect`` (a size, > 0) a
    change in its direction, with ``n`` pairs whose differences have SD ``sd``
    and lie on a lattice of ``step`` (0 for continuous differences)."""
    _check_alpha(alpha)
    _check_common(sd, min_effect)
    _check_step(step)
    if not math.isfinite(effect) or effect < 0:
        raise ValueError("effect must be finite and not negative")
    if n < min_testable_cases(alpha) or effect == 0:
        return 0.0
    if sd == 0:
        return 1.0 if effect > min_effect else 0.0
    test = _z(alpha) * math.sqrt((sd * sd + effect * effect) / n) + step / n
    threshold = max(test, min_effect)
    return 1.0 - _NORMAL.cdf((threshold - effect) / (sd / math.sqrt(n)))


def required_cases(
    effect: float,
    sd: float,
    *,
    alpha: float = 0.05,
    power: float = DEFAULT_POWER,
    min_effect: float = 0.0,
    step: float = 0.0,
) -> int | None:
    """The fewest pairs that detect a true change of ``effect`` with ``power``;
    None when no number can (the effect is not above ``min_effect``)."""
    _check_alpha(alpha)
    _check_power(power)
    _check_common(sd, min_effect)
    _check_step(step)
    if not math.isfinite(effect) or effect <= 0:
        raise ValueError("effect must be finite and above 0")
    if effect <= min_effect:
        return None
    floor = min_testable_cases(alpha)
    if sd == 0:
        return floor
    za, zp = _z(alpha), _NORMAL.inv_cdf(power)
    # effect * sqrt(n) >= za * sqrt(sd^2 + effect^2) + zp * sd for the test, and
    # (effect - min_effect) * sqrt(n) >= zp * sd for the min_effect rule.
    by_test = ((za * math.hypot(sd, effect) + zp * sd) / effect) ** 2
    # The continuity correction adds step / sqrt(n) to the left side's needs: a
    # few fixed-point steps from the uncorrected size settle it.
    for _ in range(8 if step else 0):
        by_test = (
            (za * math.hypot(sd, effect) + zp * sd + step / math.sqrt(by_test)) / effect
        ) ** 2
    by_rule = (zp * sd / (effect - min_effect)) ** 2
    n = max(floor, math.ceil(by_test - 1e-9), math.ceil(by_rule - 1e-9))

    def enough(m: int) -> bool:
        found = detection_power(effect, sd, m, alpha=alpha, min_effect=min_effect, step=step)
        return found >= power

    while not enough(n):
        n += 1  # rounding at the boundary; at most a step or two
    while n > floor and enough(n - 1):
        n -= 1
    return n


def minimum_detectable_effect(
    n: int,
    sd: float,
    *,
    alpha: float = 0.05,
    power: float = DEFAULT_POWER,
    min_effect: float = 0.0,
    step: float = 0.0,
) -> float | None:
    """The smallest true change detected with ``power`` from ``n`` pairs; None
    when ``n`` is too few for any verdict or the SD is zero (no noise was seen,
    so the pilot says nothing about it)."""
    _check_alpha(alpha)
    _check_power(power)
    _check_common(sd, min_effect)
    _check_step(step)
    za, zp = _z(alpha), _NORMAL.inv_cdf(power)
    if n < min_testable_cases(alpha) or sd == 0 or n <= za * za:
        return None
    # The larger root of (sqrt(n) e - zp sd)^2 = za^2 (sd^2 + e^2).
    by_test = sd * (math.sqrt(n) * zp + za * math.sqrt(n - za * za + zp * zp)) / (n - za * za)
    by_rule = min_effect + zp * sd / math.sqrt(n)
    found = max(by_test, by_rule)
    if step == 0:
        return found
    # The correction only lowers power, so the uncorrected answer is a lower
    # bound; bisect up from it.
    lo, hi = found, found + step / n + sd
    while detection_power(hi, sd, n, alpha=alpha, min_effect=min_effect, step=step) < power:
        lo, hi = hi, hi * 2
    for _ in range(100):
        mid = (lo + hi) / 2
        if detection_power(mid, sd, n, alpha=alpha, min_effect=min_effect, step=step) < power:
            lo = mid
        else:
            hi = mid
    return hi


def _sign_patterns(n: int) -> FloatArray:
    bits = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    return np.asarray(1.0 - 2.0 * bits, dtype=np.float64)


def gate_detects(
    samples: FloatArray,
    *,
    alpha: float,
    min_effect: float,
    direction: Direction,
    step: float = 0.0,
) -> npt.NDArray[np.bool_]:
    """For each row of paired differences, whether the gate's test gives the
    verdict ``direction``: p < alpha, and the mean past ``min_effect`` that way.
    Above 16 pairs the p-value is the normal limit, corrected for ties when the
    differences lie on a lattice of ``step``."""
    _check_alpha(alpha)
    _check_step(step)
    if samples.ndim != 2 or samples.shape[1] == 0:
        raise ValueError("samples must be a non-empty two-dimensional array")
    n = samples.shape[1]
    totals = samples.sum(axis=1)
    if n > EXACT_SIGN_FLIP_MAX_N:
        squares = np.einsum("ij,ij->i", samples, samples)
        return _detects_from_sums(
            totals, squares, n, alpha=alpha, min_effect=min_effect, direction=direction, step=step
        )
    sign = -1.0 if direction == "worse" else 1.0
    right_way = sign * totals / n > min_effect
    patterns = _sign_patterns(n)
    rows = max(1, _CHUNK_ELEMENTS // patterns.shape[0])
    reject = np.empty(samples.shape[0], dtype=bool)
    for start in range(0, samples.shape[0], rows):
        chunk = samples[start : start + rows]
        observed = np.abs(chunk.sum(axis=1))
        # The same floating-point slack as stats.permutation_test, in sums.
        tol = n * 1e-12 * np.maximum(1.0, np.abs(chunk).max(axis=1))
        flipped = np.abs(chunk @ patterns.T)
        p = np.mean(flipped >= (observed - tol)[:, None], axis=1)
        reject[start : start + rows] = (p < alpha) & (observed > 0)
    return np.asarray(right_way & reject, dtype=bool)


def _detects_from_sums(
    totals: FloatArray,
    squares: FloatArray,
    n: int,
    *,
    alpha: float,
    min_effect: float,
    direction: Direction,
    step: float,
) -> npt.NDArray[np.bool_]:
    """``gate_detects`` above 16 pairs, which needs only each row's sum and sum
    of squares: the normal limit of the sign-flip distribution (variance
    ``sum(d^2)``), with the tie at the observed sum counted as on a lattice."""
    sign = -1.0 if direction == "worse" else 1.0
    beyond = np.abs(totals) - step
    reject = (beyond > 0) & (beyond * beyond > _z(alpha) ** 2 * squares)
    return np.asarray((sign * totals / n > min_effect) & reject, dtype=bool)


def _differences(diffs: Sequence[float] | FloatArray) -> FloatArray:
    d = np.asarray(diffs, dtype=np.float64)
    if d.ndim != 1 or d.size < 2:
        raise ValueError("a pilot needs at least two paired differences")
    if not np.all(np.isfinite(d)):
        raise ValueError("differences must be finite")
    return d


def tilted_weights(values: FloatArray, mean: float) -> FloatArray | None:
    """Resampling weights proportional to exp(theta * value) that give the
    values ``mean`` (exponential tilting); None when ``mean`` is not strictly
    inside the values' range, where no weights can reach it."""
    lo, hi = float(values.min()), float(values.max())
    if not lo < mean < hi:
        return None
    scale = hi - lo
    centred = (values - values.mean()) / scale

    def weights(theta: float) -> FloatArray:
        logits = theta * centred
        w = np.exp(logits - logits.max())
        return np.asarray(w / w.sum(), dtype=np.float64)

    def tilted_mean(theta: float) -> float:
        return float(weights(theta) @ values)

    a, b = -1.0, 1.0
    while tilted_mean(a) > mean:
        a *= 2
    while tilted_mean(b) < mean:
        b *= 2
    for _ in range(200):
        mid = (a + b) / 2
        if tilted_mean(mid) < mean:
            a = mid
        else:
            b = mid
    return weights((a + b) / 2)


def simulate_power(
    diffs: Sequence[float] | FloatArray,
    effect: float,
    n: int,
    *,
    alpha: float = 0.05,
    min_effect: float = 0.0,
    direction: Direction = "worse",
    simulations: int = DEFAULT_SIMULATIONS,
    seed: int = 0,
) -> float:
    """Share of simulated comparisons of ``n`` pairs, drawn from the pilot's
    differences tilted to a mean change of ``effect`` in ``direction``, in which
    the gate gives that verdict. When the pilot's differences cannot reach that
    mean (all of one sign, say), they are shifted to it instead."""
    d = _differences(diffs)
    if simulations < 100:
        raise ValueError("use at least 100 simulations")
    if n < 1:
        raise ValueError("n must be at least 1")
    target = (-1.0 if direction == "worse" else 1.0) * effect
    weights = tilted_weights(d, target)
    if weights is None:
        weights = np.full(d.size, 1.0 / d.size)
        d = d - d.mean() + target
    step = lattice_step(d)
    # Resample the distinct values: pass/fail differences have three.
    values, inverse = np.unique(d, return_inverse=True)
    probs = np.bincount(inverse, weights=weights, minlength=values.size)
    probs /= probs.sum()
    rng = np.random.default_rng(seed)
    detected = 0
    by_counts = n > EXACT_SIGN_FLIP_MAX_N and values.size <= n
    rows = max(1, _CHUNK_ELEMENTS // (values.size if by_counts else n))
    cumulative = np.cumsum(probs)
    for start in range(0, simulations, rows):
        count = min(rows, simulations - start)
        if by_counts:
            # Above 16 pairs the test needs only the sum and the sum of squares,
            # and those need only how often each value was drawn.
            counts = rng.multinomial(n, probs, size=count).astype(np.float64)
            found = _detects_from_sums(
                counts @ values,
                counts @ (values * values),
                n,
                alpha=alpha,
                min_effect=min_effect,
                direction=direction,
                step=step,
            )
        else:
            u = rng.random((count, n)) * cumulative[-1]
            picks = np.minimum(np.searchsorted(cumulative, u, side="right"), values.size - 1)
            found = gate_detects(
                values[picks], alpha=alpha, min_effect=min_effect, direction=direction, step=step
            )
        detected += int(np.count_nonzero(found))
    return detected / simulations


def simulated_required_cases(
    diffs: Sequence[float] | FloatArray,
    effect: float,
    *,
    alpha: float = 0.05,
    power: float = DEFAULT_POWER,
    min_effect: float = 0.0,
    direction: Direction = "worse",
    simulations: int = DEFAULT_SIMULATIONS,
    seed: int = 0,
    start: int | None = None,
    max_cases: int = MAX_SIMULATED_CASES,
) -> int | None:
    """The fewest pairs whose simulated power reaches ``power``, by doubling from
    ``start`` and then bisecting; None above ``max_cases``. Every step uses the
    same seed, so the search is reproducible."""
    _check_power(power)
    if not math.isfinite(effect) or effect <= 0:
        raise ValueError("effect must be finite and above 0")
    if effect <= min_effect:
        return None

    def reaches(n: int) -> bool:
        found = simulate_power(
            diffs,
            effect,
            n,
            alpha=alpha,
            min_effect=min_effect,
            direction=direction,
            simulations=simulations,
            seed=seed,
        )
        return found >= power

    floor = min_testable_cases(alpha)
    if floor > max_cases:
        return None
    hi = min(max(start or floor, floor), max_cases)
    lo = floor - 1  # below the floor no verdict is possible
    while not reaches(hi):
        if hi >= max_cases:
            return None
        lo, hi = hi, min(hi * 2, max_cases)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if reaches(mid):
            hi = mid
        else:
            lo = mid
    return hi


def pilot(metric: str, baseline: FloatArray, candidate: FloatArray) -> Pilot:
    """The pilot statistics over the cases both runs scored (NaN marks a case a
    run has no score for)."""
    if baseline.shape != candidate.shape or baseline.ndim != 1:
        raise ValueError(f"metric {metric!r}: score arrays do not line up")
    both = ~np.isnan(baseline) & ~np.isnan(candidate)
    b, c = baseline[both], candidate[both]
    if b.size < 2:
        raise InvalidInputError(
            f"metric {metric!r}: a pilot needs at least two cases scored in both runs"
        )
    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(c))):
        raise ValueError(f"metric {metric!r}: scores must be finite")
    d = c - b
    correlation = None
    if float(b.std()) > 0 and float(c.std()) > 0:
        correlation = float(np.corrcoef(b, c)[0, 1])
    return Pilot(
        metric=metric,
        n_pairs=int(b.size),
        baseline_mean=float(b.mean()),
        candidate_mean=float(c.mean()),
        mean_difference=float(d.mean()),
        sd_difference=float(d.std(ddof=1)),
        correlation=correlation,
    )


def plan_metric(
    metric: str,
    baseline: FloatArray,
    candidate: FloatArray,
    *,
    effect: float | None = None,
    alpha: float = 0.05,
    tests: int = 1,
    power: float = DEFAULT_POWER,
    min_effect: float = 0.0,
    cases: int | None = None,
    dataset_cases: int | None = None,
    simulations: int = DEFAULT_SIMULATIONS,
    seed: int = 0,
) -> MetricPlan:
    """Plan one metric from aligned pilot scores. ``tests`` is the number of
    metrics gated together (the Holm family); each is planned at alpha / tests.
    The simulations plan for detecting a regression, which is the gate's job."""
    _check_alpha(alpha)
    _check_power(power)
    if tests < 1:
        raise ValueError("tests must be at least 1")
    if cases is not None and cases < 1:
        raise ValueError("cases must be at least 1")
    if effect is not None and (not math.isfinite(effect) or effect <= 0):
        raise ValueError("effect must be finite and above 0")
    level = alpha / tests
    p = pilot(metric, baseline, candidate)
    both = ~np.isnan(baseline) & ~np.isnan(candidate)
    diffs = candidate[both] - baseline[both]
    sd = p.sd_difference
    step = lattice_step(diffs)
    notes: list[str] = []
    if p.n_pairs < SMALL_PILOT:
        notes.append(
            f"the pilot has {p.n_pairs} pairs; its SD of differences is rough, so treat "
            "these sizes as a first guess"
        )
    if sd == 0:
        notes.append(
            "the runs agree on every case, so the pilot shows no noise to plan with; "
            "pilot with two runs that differ (another prompt or model)"
        )
    needed = simulated = None
    simulated_power = None
    if effect is not None:
        if effect <= min_effect:
            notes.append(
                f"an effect of {effect:g} is not above min_effect {min_effect:g}, so no "
                "number of cases makes it a verdict"
            )
        elif sd > 0:
            needed = required_cases(
                effect, sd, alpha=level, power=power, min_effect=min_effect, step=step
            )
            simulated = simulated_required_cases(
                diffs,
                effect,
                alpha=level,
                power=power,
                min_effect=min_effect,
                simulations=simulations,
                seed=seed,
                start=needed,
            )
            if needed is not None and needed <= MAX_SIMULATED_CASES:
                simulated_power = simulate_power(
                    diffs,
                    effect,
                    needed,
                    alpha=level,
                    min_effect=min_effect,
                    simulations=simulations,
                    seed=seed,
                )
            if simulated is None:
                notes.append(
                    f"the simulation stops at {MAX_SIMULATED_CASES:,} cases; the analytic "
                    "size is the one to use"
                )
            if dataset_cases is not None and needed is not None and needed > dataset_cases:
                notes.append(
                    f"the dataset has {dataset_cases:,} cases, fewer than the {needed:,} "
                    "needed; add cases or accept a larger minimum detectable effect"
                )
    mde_planned = power_planned = None
    if cases is not None:
        mde_planned = minimum_detectable_effect(
            cases, sd, alpha=level, power=power, min_effect=min_effect, step=step
        )
        if effect is not None:
            power_planned = detection_power(
                effect, sd, cases, alpha=level, min_effect=min_effect, step=step
            )
    return MetricPlan(
        metric=metric,
        pilot=p,
        alpha=level,
        power=power,
        min_effect=min_effect,
        effect=effect,
        cases=needed,
        simulated_cases=simulated,
        simulated_power=simulated_power,
        mde_pilot=minimum_detectable_effect(
            p.n_pairs, sd, alpha=level, power=power, min_effect=min_effect, step=step
        ),
        step=step,
        planned_cases=cases,
        mde_planned=mde_planned,
        power_planned=power_planned,
        notes=notes,
    )


def parse_effects(raw: Sequence[str]) -> tuple[float | None, dict[str, float]]:
    """``--effect`` values: a number sets the effect for every metric,
    ``NAME=VALUE`` one metric's. Raises InvalidInputError."""
    default: float | None = None
    per_metric: dict[str, float] = {}
    for item in raw:
        name, sep, value = item.rpartition("=")
        try:
            number = float(value)
        except ValueError:
            raise InvalidInputError(f"effect {item!r} is not a number or NAME=NUMBER") from None
        if not math.isfinite(number) or number <= 0:
            raise InvalidInputError(f"effect {item!r} must be a number above 0")
        if sep:
            if not name:
                raise InvalidInputError(f"effect {item!r} names no metric")
            per_metric[name] = number
        else:
            default = number
    return default, per_metric
