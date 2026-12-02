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
each case's sampling noise. Above ``stats.BOOTSTRAP_MAX_N`` cases every interval
is the normal one over the cases' values, as for a run's mean
(``stats.mean_interval``). Above ``TWO_LEVEL_MAX_SAMPLES`` scored samples the
mean's interval is the case bootstrap of case means instead of the two-level
one (valid, slightly narrower; the two-level bootstrap resamples every sample
and costs seconds there), and ``two_level`` says which one it is.

``RepeatedMetric`` is the compact, JSON-ready form a run summary carries: the
numbers above and the least consistent unstable cases, at most ``limit`` of
them, with the count of all.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from evalkit.stats import (
    BOOTSTRAP_MAX_N,
    DEFAULT_RESAMPLES,
    FloatArray,
    Interval,
    mean_interval,
    two_level_bootstrap_ci,
)

DEFAULT_THRESHOLD = 0.5
DEFAULT_K = (1, 5)
# Unstable cases a run summary lists; the count covers all of them.
UNSTABLE_LIMIT = 20
# The most scored samples the mean's two-level interval resamples (the whole
# summary takes about 1.6 s there at 10,000 resamples on the reference machine,
# docs/DESIGN.md); above it, the case bootstrap of case means.
TWO_LEVEL_MAX_SAMPLES = 5_000


def run_ks(samples: int) -> tuple[int, ...]:
    """The k values a run with ``samples`` per case reports: 1, 5 and the number
    of samples, each only up to the number of samples."""
    return tuple(sorted(k for k in {*DEFAULT_K, samples} if k <= samples))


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
    # False when ``mean`` is the case bootstrap of case means (a large run).
    two_level: bool = True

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
    two_level = len(rows) <= BOOTSTRAP_MAX_N and sum(map(len, rows)) <= TWO_LEVEL_MAX_SAMPLES
    if not two_level:
        mean = mean_interval(
            [c.mean for c in cases], confidence=confidence, resamples=resamples, seed=seed
        )
    else:
        mean = two_level_bootstrap_ci(rows, confidence=confidence, resamples=resamples, seed=seed)
    consistent = [c.consistency for c in cases if c.consistency is not None]
    pass_k = []
    for k in sorted(set(ks)):
        eligible = [c for c in cases if c.samples >= k]
        if not eligible:
            continue
        at = [pass_at_k(c.samples, c.passes, k) for c in eligible]
        at_ci = mean_interval(at, confidence=confidence, resamples=resamples, seed=seed)
        if k == 1:
            # pass@1 and pass^1 are both the pass rate.
            hat_ci = at_ci
        else:
            hat = [pass_hat_k(c.samples, c.passes, k) for c in eligible]
            hat_ci = mean_interval(hat, confidence=confidence, resamples=resamples, seed=seed)
        pass_k.append(PassK(k=k, cases=len(eligible), pass_at_k=at_ci, pass_hat_k=hat_ci))
    return RepeatedSummary(
        metric=metric,
        threshold=threshold,
        cases=cases,
        mean=mean,
        consistency=math.fsum(consistent) / len(consistent) if consistent else None,
        pass_k=pass_k,
        two_level=two_level,
    )


def summarise_matrix(
    metric: str,
    case_ids: Sequence[str],
    matrix: FloatArray,
    **kwargs: Any,
) -> RepeatedSummary | None:
    """``summarise`` over a cases x samples matrix (row i is ``case_ids[i]``, NaN
    where a sample has no score). None when no case has a score."""
    if matrix.shape[0] != len(case_ids):
        raise ValueError("the matrix needs one row per case id")
    present = ~np.isnan(matrix)
    scored = np.flatnonzero(present.any(axis=1))
    if not scored.size:
        return None
    rows = {case_ids[i]: matrix[i][present[i]].tolist() for i in scored.tolist()}
    return summarise(metric, rows, **kwargs)


@dataclass(frozen=True)
class PassKInterval:
    """pass@k and pass^k for one k, flattened for JSON."""

    k: int
    cases: int
    pass_at_k: float
    pass_at_k_low: float
    pass_at_k_high: float
    pass_hat_k: float
    pass_hat_k_low: float
    pass_hat_k_high: float


@dataclass(frozen=True)
class UnstableCase:
    case_id: str
    samples: int
    passes: int
    mean: float
    consistency: float | None


@dataclass(frozen=True)
class RepeatedMetric:
    """One metric's repeated-sample summary, as a run summary carries it."""

    name: str
    threshold: float
    cases: int
    samples: int  # scored samples over all cases
    # Mean over cases of each case's mean, with the two-level interval.
    mean: float
    ci_low: float
    ci_high: float
    consistency: float | None
    pass_k: list[PassKInterval]
    unstable_count: int
    # The least consistent unstable cases first, at most the limit asked for.
    unstable: list[UnstableCase]
    # False when the interval is the case bootstrap of case means (a large run).
    two_level: bool = True

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> RepeatedMetric:
        fields = dict(data)
        fields["pass_k"] = [PassKInterval(**p) for p in data["pass_k"]]
        fields["unstable"] = [UnstableCase(**u) for u in data["unstable"]]
        return cls(**fields)


def brief(summary: RepeatedSummary, *, limit: int | None = UNSTABLE_LIMIT) -> RepeatedMetric:
    """The compact form of a summary, listing at most ``limit`` unstable cases
    (all of them with None)."""
    unstable = summary.unstable
    shown = unstable if limit is None else unstable[:limit]
    return RepeatedMetric(
        name=summary.metric,
        threshold=summary.threshold,
        cases=len(summary.cases),
        samples=summary.samples,
        mean=summary.mean.mean,
        ci_low=summary.mean.low,
        ci_high=summary.mean.high,
        consistency=summary.consistency,
        pass_k=[
            PassKInterval(
                k=p.k,
                cases=p.cases,
                pass_at_k=p.pass_at_k.mean,
                pass_at_k_low=p.pass_at_k.low,
                pass_at_k_high=p.pass_at_k.high,
                pass_hat_k=p.pass_hat_k.mean,
                pass_hat_k_low=p.pass_hat_k.low,
                pass_hat_k_high=p.pass_hat_k.high,
            )
            for p in summary.pass_k
        ],
        unstable_count=len(unstable),
        unstable=[
            UnstableCase(c.case_id, c.samples, c.passes, c.mean, c.consistency) for c in shown
        ],
        two_level=summary.two_level,
    )
