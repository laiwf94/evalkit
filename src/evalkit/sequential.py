"""Sequential gates: stop a candidate run as soon as its verdict is clear.

A fixed-size gate pays for every case even when the first hundred already show
a 20-point regression. Looking at the result after every batch and stopping
when it looks significant is not allowed with an ordinary test: each look is
another chance of a false alarm, and with enough looks a candidate with no
difference at all fails almost surely. A confidence sequence is an interval
that holds at every sample size at once, so it may be checked as often as
wanted and the run stopped the first time it excludes zero.

The sequence here is the predictable plug-in empirical-Bernstein confidence
sequence of Waudby-Smith and Ramdas (*Estimating means of bounded random
variables by betting*, JRSS B 2024, Theorem 2). For values X_i in [0, 1] whose
conditional mean given the past is m,

    C_t = sum(lam_i X_i) / sum(lam_i)  +-  (log(2 / alpha) + sum(v_i psi(lam_i))) / sum(lam_i)

covers m at every t with probability at least 1 - alpha, where
v_i = 4 (X_i - mu_{i-1})^2, psi(lam) = (-log(1 - lam) - lam) / 4, and the bet
lam_i = min(sqrt(2 log(2 / alpha) / (sigma2_{i-1} i log(1 + i))), 1/2) uses
only the values before i (mu and sigma2 are running estimates started at 1/2
and 1/4). Paired differences of scores in [0, 1] lie in [-1, 1] and are
mapped to X = (d + 1) / 2. The width adapts to the variance of the
differences, which is what makes it useful: correlated runs have small
differences and the sequence narrows quickly.

Why the null holds. The gate's null hypothesis is the sign-flip test's: each
case's difference is as likely to be positive as negative. Then, whatever the
order, the next difference has conditional mean zero, and the sequence covers
zero at every look with probability at least 1 - alpha. Several gated metrics
each get alpha / m (Bonferroni), so the chance that any of them ever fails a
candidate equal to the baseline is at most alpha.

Why the order is random. Under a real difference the mean being estimated is
the dataset's, and a dataset in file order is often grouped by topic: the
first 200 cases can all be billing questions. The run's cases are executed in
an order drawn from the run's seed, and the sequence reads them in that order
(only the longest finished prefix, so a slow case never lets later ones
through first). A prefix of a random order is a random sample of the dataset.

Decisions are taken at checkpoints: every ``batch`` cases of that prefix, and
when the prefix reaches the end. Taking them at fixed prefix lengths rather
than whenever results happen to arrive makes the verdict and the stopping
point a function of the data and the seed alone; how many extra cases were in
flight when the stop arrived is the only thing timing changes.

* ``worse``: the interval lies below zero and the mean difference is below
  ``-min_effect``, the fixed gate's own rule. Any worse metric fails the gate,
  and the run stops.
* ``better``: the mirror image.
* The run also stops, passing, once every metric's interval lies above
  ``-min_effect``: no regression the team cares about is still possible. With
  ``min_effect = 0`` that needs every metric to be better.
* A run stopped by a cost limit (``evalkit gate-run --max-cost``) takes one
  more look at the prefix it had read (``look_now``). That look is as valid
  as the checkpoints, so it may still decide; when it does not, the run is
  undecided and its intervals are what the money bought.
* A run that reaches the end undecided passes with "no detectable change",
  judged by the same sequence. The procedure as a whole then has a false
  alarm rate of at most alpha. Running the fixed-size ``evalkit gate`` on the
  same runs afterwards is a second test with its own alpha.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from evalkit.errors import InvalidInputError

DEFAULT_BATCH = 20
# Largest bet: Waudby-Smith and Ramdas use 1/2 or 3/4; 1/2 keeps psi small.
MAX_BET = 0.5

Verdict = Literal["better", "worse", "no detectable change"]
Decision = Literal["fail", "pass"]


def random_order(case_ids: Sequence[str], seed: int) -> list[str]:
    """The order a randomly ordered run executes ``case_ids`` in: a permutation
    drawn from ``seed`` alone (PCG64), so every process and every resume agrees."""
    perm = np.random.default_rng(seed).permutation(len(case_ids))
    return [case_ids[i] for i in perm.tolist()]


class ConfidenceSequence:
    """The empirical-Bernstein confidence sequence for the mean of values in
    [-1, 1], updated one value at a time in O(1)."""

    def __init__(self, alpha: float) -> None:
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        self.alpha = alpha
        self._log_term = math.log(2 / alpha)
        self.n = 0
        self._sum_x = 0.0
        self._sum_dev = 0.0  # sum of (x_i - mu_i)^2
        self._mu = 0.5  # mu_{t}: running mean, started at 1/2
        self._sigma2 = 0.25  # sigma2_{t}: running variance, started at 1/4
        self._sum_lam = 0.0
        self._sum_lam_x = 0.0
        self._sum_vpsi = 0.0
        # Running intersection, in [0, 1] units: the intersection of valid
        # intervals is still valid at every time, and never wider.
        self._low = 0.0
        self._high = 1.0
        self._sum_d = 0.0

    def update(self, d: float) -> None:
        if not -1.0 <= d <= 1.0:
            raise ValueError(f"a paired difference must lie in [-1, 1], got {d!r}")
        x = (d + 1.0) / 2.0
        t = self.n + 1
        lam = min(math.sqrt(2 * self._log_term / (self._sigma2 * t * math.log(1 + t))), MAX_BET)
        v = 4.0 * (x - self._mu) ** 2
        psi = (-math.log1p(-lam) - lam) / 4.0
        self._sum_lam += lam
        self._sum_lam_x += lam * x
        self._sum_vpsi += v * psi
        self.n = t
        self._sum_x += x
        self._sum_d += d
        self._mu = (0.5 + self._sum_x) / (t + 1)
        self._sum_dev += (x - self._mu) ** 2
        self._sigma2 = (0.25 + self._sum_dev) / (t + 1)
        centre = self._sum_lam_x / self._sum_lam
        margin = (self._log_term + self._sum_vpsi) / self._sum_lam
        self._low = max(self._low, centre - margin)
        self._high = min(self._high, centre + margin)

    @property
    def mean(self) -> float | None:
        """The mean difference so far (not the sequence's weighted centre)."""
        return self._sum_d / self.n if self.n else None

    @property
    def interval(self) -> tuple[float, float]:
        """The interval for the mean difference, in [-1, 1]. Floating-point
        rounding can make the running intersection empty by a hair; it is then
        the point where the bounds met."""
        low, high = 2.0 * self._low - 1.0, 2.0 * self._high - 1.0
        if low > high:
            low = high = (low + high) / 2
        return low, high


@dataclass(frozen=True)
class MetricLook:
    """One metric at one checkpoint."""

    metric: str
    n: int  # paired differences read so far
    mean: float | None
    low: float
    high: float
    verdict: Verdict


@dataclass(frozen=True)
class Look:
    """A checkpoint: the first ``cases`` cases of the order, and what they said."""

    cases: int
    metrics: list[MetricLook]
    decision: Decision | None


@dataclass
class _Metric:
    name: str
    baseline: dict[str, float]
    cs: ConfidenceSequence
    candidate: dict[str, float] = field(default_factory=dict)


class SequentialGate:
    """Paired differences against a baseline, read in a fixed case order, with
    a confidence sequence per metric checked every ``batch`` cases.

    ``baseline`` maps each gated metric to the baseline's scores by case id
    (cases the baseline could not score left out). Candidate scores come in
    with ``observe`` in any order; ``advance`` reads the finished prefix of
    ``order`` and returns the checkpoints it passed. The first checkpoint with
    a decision is kept in ``decided``; later results change nothing.
    """

    def __init__(
        self,
        order: Sequence[str],
        baseline: Mapping[str, Mapping[str, float]],
        *,
        alpha: float = 0.05,
        min_effect: float = 0.0,
        batch: int = DEFAULT_BATCH,
    ) -> None:
        if not 0 < alpha < 1:
            raise InvalidInputError("alpha must be between 0 and 1")
        if not 0 <= min_effect < 1:
            raise InvalidInputError("min_effect must be at least 0 and below 1")
        if batch < 1:
            raise InvalidInputError("batch must be at least 1")
        if not baseline:
            raise InvalidInputError("a sequential gate needs at least one metric")
        if len(set(order)) != len(order):
            raise InvalidInputError("the case order repeats a case")
        for name, scores in baseline.items():
            _check_range(name, "baseline", scores.values())
        self.order = list(order)
        self.alpha = alpha
        self.min_effect = min_effect
        self.batch = batch
        # Bonferroni: each metric's sequence errs with probability alpha / m.
        level = alpha / len(baseline)
        self._metrics = [
            _Metric(name, dict(scores), ConfidenceSequence(level))
            for name, scores in baseline.items()
        ]
        self._index = {case_id: i for i, case_id in enumerate(self.order)}
        self._seen = np.zeros(len(self.order), dtype=bool)
        self.prefix = 0
        self.looks: list[Look] = []
        self.decided: Look | None = None

    @property
    def metric_names(self) -> list[str]:
        return [m.name for m in self._metrics]

    def observe(self, case_id: str, scores: Mapping[str, float | None]) -> None:
        """Record the candidate's scores for one case (None: unscorable)."""
        i = self._index.get(case_id)
        if i is None:
            raise InvalidInputError(f"case {case_id!r} is not in the run's order")
        if self._seen[i]:
            return
        for m in self._metrics:
            value = scores.get(m.name)
            if value is not None:
                _check_range(m.name, "candidate", (value,))
                m.candidate[case_id] = float(value)
        self._seen[i] = True

    def advance(self) -> list[Look]:
        """Read the newly finished prefix and return the checkpoints passed."""
        passed: list[Look] = []
        total = len(self.order)
        while self.prefix < total and self._seen[self.prefix]:
            case_id = self.order[self.prefix]
            for m in self._metrics:
                b, c = m.baseline.get(case_id), m.candidate.get(case_id)
                if b is not None and c is not None:
                    m.cs.update(c - b)
            self.prefix += 1
            if self.prefix % self.batch == 0 or self.prefix == total:
                look = self._look()
                passed.append(look)
                self.looks.append(look)
                if self.decided is None and look.decision is not None:
                    self.decided = look
        return passed

    def look_now(self) -> Look | None:
        """A checkpoint at the prefix read so far, for a run stopped between
        checkpoints (a cost limit): the intervals it reached. The sequence holds
        at every sample size at once, so this extra look keeps the false alarm
        bound, and a decision it takes counts like any other. Returns the
        last checkpoint when the prefix is already at one, and None before any
        case was read."""
        if self.prefix == 0:
            return None
        if self.looks and self.looks[-1].cases == self.prefix:
            return self.looks[-1]
        look = self._look()
        self.looks.append(look)
        if self.decided is None and look.decision is not None:
            self.decided = look
        return look

    @property
    def final(self) -> Look | None:
        """The verdict: the first decided checkpoint, or else the last one when
        every case was read (a pass with no detectable change), or None while
        the run is still undecided."""
        if self.decided is not None:
            return self.decided
        if self.looks and self.looks[-1].cases == len(self.order):
            last = self.looks[-1]
            return Look(last.cases, last.metrics, "pass")
        return None

    def _look(self) -> Look:
        rows = []
        for m in self._metrics:
            low, high = m.cs.interval
            mean = m.cs.mean
            verdict: Verdict = "no detectable change"
            if mean is not None and high < 0 and mean < -self.min_effect:
                verdict = "worse"
            elif mean is not None and low > 0 and mean > self.min_effect:
                verdict = "better"
            rows.append(MetricLook(m.name, m.cs.n, mean, low, high, verdict))
        decision: Decision | None = None
        if any(r.verdict == "worse" for r in rows):
            decision = "fail"
        elif all(r.n and r.low > -self.min_effect for r in rows):
            decision = "pass"
        return Look(self.prefix, rows, decision)


def _check_range(metric: str, side: str, values: Iterable[object]) -> None:
    for v in values:
        if not (isinstance(v, int | float) and 0.0 <= v <= 1.0):
            raise InvalidInputError(
                f"metric {metric!r}: a sequential gate needs {side} scores in [0, 1], got {v!r}"
            )
