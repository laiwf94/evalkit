"""Metrics for cases scored several times: pass@k, pass^k, consistency and
unstable cases.

A model sampled at a temperature above zero does not give one answer per case,
and a single sample hides how often it gets the case right. With n samples of a
case, c of which pass:

* ``pass@k`` is the chance that at least one of k fresh samples passes, which
  is what retrying or best-of-k selection buys. The estimate is
  1 - C(n - c, k) / C(n, k), unbiased for 1 - (1 - p)^k (Chen et al., 2021,
  *Evaluating Large Language Models Trained on Code*); plugging in c / n is
  biased low for k > 1.
* ``pass^k`` is the chance that all k fresh samples pass, which is what a user
  who asks k times, or an agent that must get k steps right, experiences. The
  estimate is C(c, k) / C(n, k), unbiased for p^k (Yao et al., 2024,
  *tau-bench*).
* consistency is 1 minus the mean absolute difference between two different
  samples of the case (Gini's mean difference). For pass/fail scores it is the
  share of sample pairs that agree; 1 means every sample scored the same.
* a case is unstable when its samples disagree on pass/fail: some pass and
  some fail. Those are the cases a single-sample run decides by luck.

A sample passes when its score is at least ``threshold`` (0.5 by default: for
0/1 scorers that is the score itself, for a 1-5 rubric mapped to [0, 1] it is a
3 or better). Consistency and the mean use the scores themselves.

Run-level values are the mean over cases. The interval for the mean score is
the two-level bootstrap (``stats.two_level_bootstrap_ci``); the intervals for
pass@k and pass^k bootstrap the cases' unbiased estimates, which already carry
each case's sampling noise.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from evalkit.stats import DEFAULT_RESAMPLES, Interval, bootstrap_ci, two_level_bootstrap_ci

DEFAULT_THRESHOLD = 0.5
DEFAULT_K = (1, 5)


def _check_counts(n: int, c: int, k: int) -> None:
    if n < 1:
        raise ValueError("a case needs at least one sample")
    if not 0 <= c <= n:
        raise ValueError("passes must be between 0 and the number of samples")
    if not 1 <= k <= n:
        raise ValueError(f"k must be between 1 and the number of samples ({n})")


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimate of P(at least one of k samples passes) from c passes in
    n samples: 1 - C(n - c, k) / C(n, k), as a product so large n cannot
    overflow."""
    _check_counts(n, c, k)
    if n - c < k:
        return 1.0
    # C(n - c, k) / C(n, k) = prod_{i = n - c + 1}^{n} (1 - k / i)
    return 1.0 - math.prod(1.0 - k / i for i in range(n - c + 1, n + 1))


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Unbiased estimate of P(all k samples pass) from c passes in n samples:
    C(c, k) / C(n, k) = prod_{i < k} (c - i) / (n - i)."""
    _check_counts(n, c, k)
    if c < k:
        return 0.0
    return math.prod((c - i) / (n - i) for i in range(k))


def consistency(scores: Sequence[float]) -> float:
    """1 minus the mean absolute difference over all pairs of different samples.
    Needs at least two samples; O(n log n)."""
    values = np.sort(np.asarray(scores, dtype=np.float64))
    n = values.size
    if n < 2:
        raise ValueError("consistency needs at least two samples")
    if not np.all(np.isfinite(values)):
        raise ValueError("scores must be finite")
    # For sorted values, sum over pairs of |x_j - x_i| = sum_i (2i - n + 1) x_i.
    weights = 2.0 * np.arange(n) - n + 1
    return 1.0 - float(weights @ values) / (n * (n - 1) / 2)


@dataclass(frozen=True)
class CaseSamples:
    """One case's samples of one metric."""

    case_id: str
    samples: int
    passes: int
    mean: float
    # None with a single sample.
    consistency: float | None

    @property
    def pass_rate(self) -> float:
        return self.passes / self.samples

    @property
    def unstable(self) -> bool:
        """Some samples pass and some fail."""
        return 0 < self.passes < self.samples


@dataclass(frozen=True)
class PassK:
    """pass@k and pass^k for one k over the cases with at least k samples."""

    k: int
    cases: int
    pass_at_k: Interval
    pass_hat_k: Interval


@dataclass(frozen=True)
class RepeatedSummary:
    metric: str
    threshold: float
    cases: list[CaseSamples]
    # Mean over cases of each case's mean score, with the two-level interval.
    mean: Interval
    # Mean over cases with at least two samples; None if there are none.
    consistency: float | None
    pass_k: list[PassK]

    @property
    def unstable(self) -> list[CaseSamples]:
        """Unstable cases, least consistent first, then by case id."""
        flagged = [c for c in self.cases if c.unstable]
        return sorted(flagged, key=lambda c: (c.consistency or 0.0, c.case_id))

    @property
    def samples(self) -> int:
        return sum(c.samples for c in self.cases)


def summarise(
    metric: str,
    scores: Mapping[str, Sequence[float]],
    *,
    ks: Sequence[int] = DEFAULT_K,
    threshold: float = DEFAULT_THRESHOLD,
    confidence: float = 0.95,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
) -> RepeatedSummary:
    """Summarise one metric of a run whose cases were scored several times.

    ``scores`` maps each case id to its samples' scores (unscorable samples left
    out); cases with no score are skipped. pass@k and pass^k are reported for
    each k in ``ks`` over the cases with at least k samples, and a k no case
    reaches is left out."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    if any(k < 1 for k in ks):
        raise ValueError("k must be at least 1")
    cases: list[CaseSamples] = []
    rows: list[list[float]] = []
    for case_id in sorted(scores):
        values = [float(v) for v in scores[case_id]]
        if not values:
            continue
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"case {case_id!r}: scores must be finite")
        rows.append(values)
        cases.append(
            CaseSamples(
                case_id=case_id,
                samples=len(values),
                passes=sum(v >= threshold for v in values),
                mean=math.fsum(values) / len(values),
                consistency=consistency(values) if len(values) > 1 else None,
            )
        )
    if not cases:
        raise ValueError(f"metric {metric!r}: no case has a score")
    mean = two_level_bootstrap_ci(rows, confidence=confidence, resamples=resamples, seed=seed)
    consistent = [c.consistency for c in cases if c.consistency is not None]
    pass_k = []
    for k in sorted(set(ks)):
        eligible = [c for c in cases if c.samples >= k]
        if not eligible:
            continue
        at = [pass_at_k(c.samples, c.passes, k) for c in eligible]
        hat = [pass_hat_k(c.samples, c.passes, k) for c in eligible]
        pass_k.append(
            PassK(
                k=k,
                cases=len(eligible),
                pass_at_k=bootstrap_ci(at, confidence=confidence, resamples=resamples, seed=seed),
                pass_hat_k=bootstrap_ci(hat, confidence=confidence, resamples=resamples, seed=seed),
            )
        )
    return RepeatedSummary(
        metric=metric,
        threshold=threshold,
        cases=cases,
        mean=mean,
        consistency=math.fsum(consistent) / len(consistent) if consistent else None,
        pass_k=pass_k,
    )
