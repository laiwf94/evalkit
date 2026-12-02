"""Run summaries and run-to-run comparisons, from per-run aggregates and compact
score arrays (see ``aggregates.py``) rather than the result rows.

Scoring policy: a case whose target call failed scores 0 on every metric (the
system under test did not produce an answer, which is a failure the gate must
see). A case the scorer could not judge (for example, no expected value) is
left out of that metric and counted as ``unscorable``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from evalkit import aggregates, runqueue
from evalkit.config import GateRules
from evalkit.dataset_edits import IndexArray, VersionPairing, pair_versions
from evalkit.db.models import Dataset, Result, Run, as_utc, utcnow
from evalkit.errors import InvalidInputError, NotFoundError, PreconditionError
from evalkit.power import DEFAULT_POWER, DEFAULT_SIMULATIONS, MetricPlan, plan_metric
from evalkit.repeated import (
    TWO_LEVEL_MAX_SAMPLES,
    UNSTABLE_LIMIT,
    RepeatedMetric,
    brief,
    run_ks,
    summarise,
)
from evalkit.scorers.judge import identity_changes, judge_identity
from evalkit.slices import SliceReport, slice_compare
from evalkit.stats import (
    DEFAULT_RESAMPLES,
    Comparison,
    FloatArray,
    compare_aligned,
    mean_interval,
    normal_ci,
    paired_two_level_bootstrap_ci,
)

# A run that is not completed is summarised exactly from its results (bootstrap
# intervals, about 30 ms per metric at this size) up to this many results, and
# from its aggregates alone (normal intervals) above it. A completed run's
# intervals are computed once, when it is compacted.
LIVE_EXACT_MAX = 1_000
# Comparisons of sampled runs add the paired two-level interval while the paired
# cases hold at most this many samples over both runs (it resamples every one,
# about 3 s at the limit); above it the case bootstrap of case means, always
# reported, is the interval to read.
TWO_LEVEL_MAX_PAIRED_SAMPLES = 2 * TWO_LEVEL_MAX_SAMPLES


@dataclass(frozen=True)
class MetricSummary:
    name: str
    mean: float | None
    ci_low: float | None
    ci_high: float | None
    n: int
    unscorable: int
    gate: bool


@dataclass(frozen=True)
class RunSummary:
    run_id: str
    label: str
    status: str
    error: str
    dataset: str
    dataset_version: int
    dataset_hash: str
    target_type: str
    target_hash: str
    cases_total: int
    completed: int
    ok: int
    errors: int
    cached: int
    metrics: list[MetricSummary]
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    cost_usd: float
    judge_input_tokens: int
    judge_output_tokens: int
    judge_cost_usd: float
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    created_at: datetime
    finished_at: datetime | None
    priority: int = 0
    max_workers: int | None = None
    workers: int = 0  # worker daemons holding a slot on the run now
    judges: dict[str, dict[str, Any]] = field(default_factory=dict)  # by scorer name
    matrix_id: str | None = None  # the matrix this run is a variant of
    variant: str | None = None  # its variant name there
    # The registry prompt the target named: ref, name, version, label, content_hash.
    prompt: dict[str, Any] | None = None
    # The prices it is costed at: {provider: {"version", "models"}} (None: older runs).
    prices: dict[str, Any] | None = None
    # What a sequential gate decided, for a run executed by one (``evalkit.sequential``).
    sequential: dict[str, Any] | None = None
    # How many times each case is executed (``RunOptions.samples``). ``completed``,
    # ``ok``, ``errors`` and ``cached`` count results, so a finished run has
    # ``cases_total * samples`` of them; metric means are over per-case means.
    samples: int = 1
    # For a run with samples above 1: each scored metric's pass@k, pass^k,
    # consistency, unstable cases and two-level interval (``evalkit.repeated``).
    # None with one sample per case, and for a run still executing with more
    # than ``LIVE_EXACT_MAX`` results (it is computed when the run completes).
    repeated: list[RepeatedMetric] | None = None


@dataclass(frozen=True)
class JudgeChange:
    """A compared metric whose judge is not the same in both runs."""

    metric: str
    changes: list[str]


@dataclass(frozen=True)
class CompareReport:
    baseline: str
    candidate: str
    alpha: float
    min_effect: float
    comparisons: list[Comparison]
    regressions: list[str] = field(default_factory=list)
    # Only ever non-empty when the comparison was asked to allow judge changes.
    judge_changes: list[JudgeChange] = field(default_factory=list)
    # Set when the runs used different versions of one dataset: the comparison is
    # over the cases both versions have unchanged, and this says how many those are.
    dataset_change: VersionPairing | None = None
    # Set when the comparison was asked to slice the cases (``evalkit.slices``).
    slices: SliceReport | None = None

    @property
    def failures(self) -> list[str]:
        """Every reason the gate fails: whole-dataset regressions, then slice rules."""
        return list(self.regressions) + (self.slices.failures if self.slices else [])

    @property
    def passed(self) -> bool:
        return not self.failures


def get_run(session: Session, run_id: str) -> Run:
    run = session.get(Run, run_id)
    if run is None:
        raise NotFoundError(f"run {run_id} not found")
    return run


def run_judges(run: Run) -> dict[str, dict[str, Any]]:
    """Each judge metric's identity: as recorded, or for runs from before judge
    identities were recorded (all Claude judges), derived from the scorer specs."""
    if run.judges is not None:
        return dict(run.judges)
    out = {}
    for name, spec in zip(aggregates.metric_names(run), run.scorers, strict=True):
        if spec.get("type") == "judge":
            out[name] = judge_identity(
                provider=str(spec.get("provider", "anthropic")),
                endpoint=None,
                model=str(spec.get("model", "claude-opus-5-5")),
                mode=str(spec.get("mode", "rubric")),
                effort=str(spec.get("effort", "medium")),
                rubric=str(spec.get("rubric", "")),
            )
    return out


def judge_changes(base: Run, cand: Run, metrics: list[str]) -> list[JudgeChange]:
    base_judges, cand_judges = run_judges(base), run_judges(cand)
    out = []
    for metric in metrics:
        changes = identity_changes(base_judges.get(metric), cand_judges.get(metric))
        if changes:
            out.append(JudgeChange(metric, changes))
    return out


def scorer_names(run: Run) -> list[tuple[str, bool]]:
    return [
        (name, bool(s.get("gate", True)))
        for name, s in zip(aggregates.metric_names(run), run.scorers, strict=True)
    ]


def sample_scores(
    session: Session, run: Run
) -> tuple[dict[str, dict[str, list[float]]], dict[str, int]]:
    """Per metric, the scores of every case that has one, one per scored sample
    in sample order; and the unscorable counts, of results. Reads every result."""
    names = aggregates.metric_names(run)
    by_metric: dict[str, dict[str, list[float]]] = {n: {} for n in names}
    unscorable = dict.fromkeys(names, 0)
    rows = session.execute(
        select(Result.case_id, Result.status, Result.scores)
        .where(Result.run_id == run.id)
        .order_by(Result.case_id, Result.sample)
    )
    for case_id, status, case_scores in rows:
        for name in names:
            value = aggregates.score_of(status, case_scores, name)
            if value is None:
                unscorable[name] += 1
            else:
                by_metric[name].setdefault(case_id, []).append(value)
    return by_metric, unscorable


def metric_scores(session: Session, run: Run) -> tuple[dict[str, dict[str, float]], dict[str, int]]:
    """Per metric, the score of every case that has one (the mean of its scored
    samples, when the run repeats cases); and the unscorable counts, of results.
    Reads every result: only for runs small enough to summarise exactly."""
    by_metric, unscorable = sample_scores(session, run)
    scores = {
        name: {case_id: sum(values) / len(values) for case_id, values in by_case.items()}
        for name, by_case in by_metric.items()
    }
    return scores, unscorable


def _repeated_from(
    run: Run,
    by_metric: dict[str, dict[str, list[float]]],
    resamples: int,
    limit: int | None = UNSTABLE_LIMIT,
) -> list[RepeatedMetric]:
    samples = aggregates.run_samples(run)
    return [
        brief(
            summarise(
                name, by_metric[name], ks=run_ks(samples), resamples=resamples, seed=run.seed
            ),
            limit=limit,
        )
        for name in aggregates.metric_names(run)
        if by_metric[name]
    ]


def _live_repeated(
    session: Session, run: Run, totals: aggregates.Totals, resamples: int
) -> list[RepeatedMetric] | None:
    """The repeated-sample summary of a sampled run that is not completed, from
    its results while it has at most ``LIVE_EXACT_MAX`` of them."""
    if aggregates.run_samples(run) == 1 or totals.completed > LIVE_EXACT_MAX:
        return None
    return _repeated_from(run, sample_scores(session, run)[0], resamples)


def _completed_repeated(
    session: Session, run: Run, stored: dict[str, aggregates.MetricScores], resamples: int
) -> list[RepeatedMetric] | None:
    """A completed sampled run's summary: as compacted, or recomputed from the
    stored sample matrices for a different number of resamples."""
    if aggregates.run_samples(run) == 1:
        return None
    names = aggregates.metric_names(run)
    if resamples == DEFAULT_RESAMPLES:
        return [r for r in (stored[name].repeated for name in names) if r is not None]
    order = aggregates.case_order(session, run.dataset_id)
    matrices = aggregates.load_samples(session, run, names)
    found = (
        aggregates.repeated_summary(
            run, name, order, matrices[name], resamples=resamples, limit=UNSTABLE_LIMIT
        )
        for name in names
    )
    return [r for r in found if r is not None]


def _live_metrics(
    session: Session, run: Run, totals: aggregates.Totals, resamples: int
) -> list[MetricSummary]:
    """Metrics of a run that is not completed. Small runs are summarised exactly
    from their results; larger ones from the aggregates alone."""
    exact = totals.completed <= LIVE_EXACT_MAX
    scores = metric_scores(session, run)[0] if exact else {}
    out = []
    for name, gate in scorer_names(run):
        agg = totals.metrics.get(name, aggregates.MetricTotals())
        if not agg.n:
            out.append(MetricSummary(name, None, None, None, 0, agg.unscorable, gate))
            continue
        if exact:
            by_case = scores[name]
            values = [by_case[k] for k in sorted(by_case)]
            ci = mean_interval(values, resamples=resamples, seed=run.seed)
        else:
            ci = normal_ci(agg.n, agg.total, agg.total_sq)
        out.append(MetricSummary(name, ci.mean, ci.low, ci.high, ci.n, agg.unscorable, gate))
    return out


def _completed_metrics(
    session: Session, run: Run, stored: dict[str, aggregates.MetricScores], resamples: int
) -> list[MetricSummary]:
    arrays = (
        aggregates.load_scores(session, run, list(stored)) if resamples != DEFAULT_RESAMPLES else {}
    )
    out = []
    for name, gate in scorer_names(run):
        row = stored[name]
        mean, low, high = row.mean, row.ci_low, row.ci_high
        if arrays and row.n:
            values = arrays[name]
            ci = mean_interval(values[~np.isnan(values)], resamples=resamples, seed=run.seed)
            mean, low, high = ci.mean, ci.low, ci.high
        out.append(MetricSummary(name, mean, low, high, row.n, row.unscorable, gate))
    return out


def _live_latency(
    session: Session, run: Run, totals: aggregates.Totals
) -> tuple[float | None, float | None]:
    """Latency percentiles of a run that is not completed, over all its fresh
    results: exact for a small run, from the aggregates' latency histogram (within
    ``aggregates.LATENCY_ACCURACY``) for a larger one."""
    if totals.completed > LIVE_EXACT_MAX:
        found = aggregates.histogram_percentiles(totals.latency)
        return (None, None) if found is None else (found[0], found[1])
    query = select(Result.latency_ms).where(
        Result.run_id == run.id, Result.status == "ok", Result.cached.is_(False)
    )
    return aggregates.percentiles(list(session.scalars(query)))


def summarize(session: Session, run_id: str, *, resamples: int = DEFAULT_RESAMPLES) -> RunSummary:
    """A run's summary from its aggregates. A completed run reads only its
    aggregates and compacted metrics, so the cost does not grow with its size."""
    run = get_run(session, run_id)
    dataset = session.get_one(Dataset, run.dataset_id)
    total = aggregates.cases_total(session, run)
    totals = aggregates.read(session, run)
    stored = aggregates.stored(session, run)
    if stored is not None:
        metrics = _completed_metrics(session, run, stored, resamples)
        repeated = _completed_repeated(session, run, stored, resamples)
        p50, p95 = run.latency_p50_ms, run.latency_p95_ms
    else:
        metrics = _live_metrics(session, run, totals, resamples)
        repeated = _live_repeated(session, run, totals, resamples)
        p50, p95 = _live_latency(session, run, totals)
    return RunSummary(
        run_id=run.id,
        label=run.label,
        status=run.status,
        error=run.error,
        dataset=dataset.name,
        dataset_version=dataset.version,
        dataset_hash=dataset.content_hash,
        target_type=str(run.target_spec.get("type")),
        target_hash=run.target_hash,
        cases_total=total,
        completed=totals.completed,
        ok=totals.ok,
        errors=totals.errors,
        cached=totals.cached,
        metrics=metrics,
        input_tokens=totals.input_tokens,
        output_tokens=totals.output_tokens,
        cache_read_tokens=totals.cache_read_tokens,
        cache_write_tokens=totals.cache_write_tokens,
        cost_usd=totals.cost_usd,
        judge_input_tokens=totals.judge_input_tokens,
        judge_output_tokens=totals.judge_output_tokens,
        judge_cost_usd=totals.judge_cost_usd,
        latency_p50_ms=p50,
        latency_p95_ms=p95,
        created_at=as_utc(run.created_at),
        finished_at=as_utc(run.finished_at) if run.finished_at else None,
        priority=run.priority,
        max_workers=run.max_workers,
        workers=runqueue.live_workers(session, run.id, utcnow()),
        judges=run_judges(run),
        matrix_id=run.matrix_id,
        variant=str(run.variant["name"]) if run.variant else None,
        prompt=dict(run.prompt) if run.prompt else None,
        prices=dict(run.prices) if run.prices is not None else None,
        sequential=dict(run.sequential) if run.sequential is not None else None,
        samples=aggregates.run_samples(run),
        repeated=repeated,
    )


@dataclass(frozen=True)
class PlanReport:
    """``evalkit plan``: sizes for a comparison, from two pilot runs."""

    baseline: str
    candidate: str
    alpha: float
    # Metrics gated together: each is planned at alpha / tests (see evalkit.power).
    tests: int
    power: float
    min_effect: float
    dataset: str
    dataset_version: int
    dataset_cases: int
    plans: list[MetricPlan]
    judge_changes: list[JudgeChange] = field(default_factory=list)
    dataset_change: VersionPairing | None = None


@dataclass(frozen=True)
class PairedScores:
    """Two completed runs' scores, lined up case by case for the metrics asked
    for (or every gated metric both have)."""

    baseline: Run
    candidate: Run
    candidate_dataset: Dataset
    # Positions of the compared cases in the candidate version's case order, when
    # the runs used two versions of one dataset; None when they used the same one.
    candidate_index: IndexArray | None
    scores: dict[str, tuple[FloatArray, FloatArray]]
    dataset_change: VersionPairing | None
    judge_changes: list[JudgeChange]
    # The same cases' positions in the baseline version's case order (None as above).
    baseline_index: IndexArray | None = None


def paired_scores(
    session: Session,
    baseline_id: str,
    candidate_id: str,
    *,
    metrics: list[str] | None = None,
    allow_judge_change: bool = False,
) -> PairedScores:
    """The pairing ``compare_runs`` and ``plan_runs`` share: both runs completed,
    the same dataset content (or the unchanged cases of two versions), the
    metrics in both, and the same judge unless ``allow_judge_change``."""
    base = get_run(session, baseline_id)
    cand = get_run(session, candidate_id)
    for run in (base, cand):
        if run.status != "completed":
            raise PreconditionError(f"run {run.id} is {run.status}, not completed")
    base_ds = session.get_one(Dataset, base.dataset_id)
    cand_ds = session.get_one(Dataset, cand.dataset_id)
    paired = (
        None
        if base_ds.content_hash == cand_ds.content_hash
        else pair_versions(session, base_ds, cand_ds)
    )
    base_names = set(aggregates.metric_names(base))
    shared = [n for n, _ in scorer_names(cand) if n in base_names]
    if metrics:
        unknown = [m for m in metrics if m not in shared]
        if unknown:
            raise InvalidInputError(
                f"metric(s) {', '.join(unknown)} not in both runs; available: {', '.join(shared)}"
            )
        selected = metrics
    else:
        selected = [n for n, gate in scorer_names(cand) if gate and n in base_names]
    if not selected:
        raise PreconditionError("the runs have no gated metric in common")
    changed = judge_changes(base, cand, selected)
    if changed and not allow_judge_change:
        detail = "; ".join(f"{c.metric}: {', '.join(c.changes)}" for c in changed)
        raise PreconditionError(
            f"the judge changed between the runs ({detail}), so a score change may come "
            "from the judge; rerun the baseline with the new judge, or pass "
            "--allow-judge-change (API: allow_judge_change) to compare anyway"
        )
    base_scores = aggregates.load_scores(session, base, selected)
    cand_scores = aggregates.load_scores(session, cand, selected)
    base_index = cand_index = None
    if paired is not None:
        # Different versions of one dataset: keep the cases both have unchanged.
        _, base_index, cand_index = paired
        base_scores = {k: v[base_index] for k, v in base_scores.items()}
        cand_scores = {k: v[cand_index] for k, v in cand_scores.items()}
    usable = {
        name: (base_scores[name], cand_scores[name])
        for name in selected
        if np.any(~np.isnan(base_scores[name]) & ~np.isnan(cand_scores[name]))
    }
    missing = [n for n in selected if n not in usable]
    if missing:
        raise PreconditionError(f"no case was scored in both runs for: {', '.join(missing)}")
    return PairedScores(
        baseline=base,
        candidate=cand,
        candidate_dataset=cand_ds,
        candidate_index=cand_index,
        scores=usable,
        dataset_change=None if paired is None else paired[0],
        judge_changes=changed,
        baseline_index=base_index,
    )


def with_two_level(
    session: Session, pairs: PairedScores, comparisons: list[Comparison], resamples: int
) -> list[Comparison]:
    """Add the paired two-level interval to each comparison when either run has
    samples above 1, over the same cases the comparison paired."""
    base, cand = pairs.baseline, pairs.candidate
    if aggregates.run_samples(base) == 1 and aggregates.run_samples(cand) == 1:
        return comparisons
    width = aggregates.run_samples(base) + aggregates.run_samples(cand)
    names = [c.metric for c in comparisons if c.n_pairs * width <= TWO_LEVEL_MAX_PAIRED_SAMPLES]
    if not names:
        return comparisons
    base_samples = aggregates.load_samples(session, base, names)
    cand_samples = aggregates.load_samples(session, cand, names)
    out = []
    for c in comparisons:
        if c.metric not in base_samples:
            out.append(c)
            continue
        b, k = base_samples[c.metric], cand_samples[c.metric]
        if pairs.candidate_index is not None and pairs.baseline_index is not None:
            b, k = b[pairs.baseline_index], k[pairs.candidate_index]
        ci = paired_two_level_bootstrap_ci(b, k, resamples=resamples, seed=cand.seed)
        out.append(replace(c, two_level_low=ci.low, two_level_high=ci.high))
    return out


def compare_runs(
    session: Session,
    baseline_id: str,
    candidate_id: str,
    *,
    alpha: float = 0.05,
    min_effect: float = 0.0,
    metrics: list[str] | None = None,
    resamples: int = DEFAULT_RESAMPLES,
    allow_judge_change: bool = False,
    slices: GateRules | None = None,
) -> CompareReport:
    """Paired comparison of two completed runs over the same dataset content, or
    over the cases that two versions of one dataset have unchanged.

    With ``slices`` (and ``slices.by``), every metric is also compared inside each
    slice of the compared cases, and the slice rules decide whether the gate fails
    on a slice (``evalkit.slices``).

    A metric whose judge differs between the runs (provider, endpoint, model,
    mode, effort or rubric) measures the judge as much as the system under test,
    so the comparison is refused unless ``allow_judge_change``; when allowed, the
    report lists what changed."""
    pairs = paired_scores(
        session,
        baseline_id,
        candidate_id,
        metrics=metrics,
        allow_judge_change=allow_judge_change,
    )
    base, cand, usable = pairs.baseline, pairs.candidate, pairs.scores
    cand_ds, cand_index, paired, changed = (
        pairs.candidate_dataset,
        pairs.candidate_index,
        pairs.dataset_change,
        pairs.judge_changes,
    )
    comparisons = compare_aligned(
        usable, alpha=alpha, min_effect=min_effect, resamples=resamples, seed=cand.seed
    )
    comparisons = with_two_level(session, pairs, comparisons, resamples)
    sliced = None
    if slices is not None and slices.by is not None:
        # Unchanged cases are the same in both versions, tags and metadata included,
        # so the candidate's version says which slices the compared cases are in.
        sliced = slice_compare(
            session,
            cand_ds.id,
            cand_index,
            usable,
            slices,
            alpha=alpha,
            min_effect=min_effect,
            resamples=resamples,
            seed=cand.seed,
        )
    return CompareReport(
        baseline=base.id,
        candidate=cand.id,
        alpha=alpha,
        min_effect=min_effect,
        comparisons=comparisons,
        regressions=[c.metric for c in comparisons if c.verdict == "worse"],
        judge_changes=changed,
        dataset_change=paired,
        slices=sliced,
    )


def plan_runs(
    session: Session,
    baseline_id: str,
    candidate_id: str,
    *,
    effect: float | None = None,
    effects: dict[str, float] | None = None,
    alpha: float = 0.05,
    power: float = DEFAULT_POWER,
    min_effect: float = 0.0,
    metrics: list[str] | None = None,
    cases: int | None = None,
    simulations: int = DEFAULT_SIMULATIONS,
    allow_judge_change: bool = False,
) -> PlanReport:
    """How many cases a gate between runs like these needs, and what it can see.

    The two runs are a pilot: their paired differences give the noise. For each
    metric (the gated ones both runs have, or ``metrics``) the report gives the
    minimum detectable effect at the pilot's size and at ``cases``, and, for an
    ``effect`` (or a per-metric one in ``effects``), the cases needed for
    ``power``, analytically and by resampling the pilot."""
    effects = effects or {}
    pairs = paired_scores(
        session,
        baseline_id,
        candidate_id,
        metrics=metrics,
        allow_judge_change=allow_judge_change,
    )
    unknown = [m for m in effects if m not in pairs.scores]
    if unknown:
        raise InvalidInputError(
            f"effect given for metric(s) {', '.join(unknown)} not planned; "
            f"planned: {', '.join(pairs.scores)}"
        )
    if simulations < 100:
        raise InvalidInputError("use at least 100 simulations")
    if cases is not None and cases < 1:
        raise InvalidInputError("cases must be at least 1")
    try:
        plans = [
            plan_metric(
                name,
                base,
                cand,
                effect=effects.get(name, effect),
                alpha=alpha,
                tests=len(pairs.scores),
                power=power,
                min_effect=min_effect,
                cases=cases,
                dataset_cases=pairs.candidate_dataset.case_count,
                simulations=simulations,
                seed=pairs.candidate.seed,
            )
            for name, (base, cand) in pairs.scores.items()
        ]
    except ValueError as exc:
        raise InvalidInputError(str(exc)) from None
    ds = pairs.candidate_dataset
    return PlanReport(
        baseline=pairs.baseline.id,
        candidate=pairs.candidate.id,
        alpha=alpha,
        tests=len(plans),
        power=power,
        min_effect=min_effect,
        dataset=ds.name,
        dataset_version=ds.version,
        dataset_cases=ds.case_count,
        plans=plans,
        judge_changes=pairs.judge_changes,
        dataset_change=pairs.dataset_change,
    )


@dataclass(frozen=True)
class SamplesReport:
    """``evalkit report samples``: a sampled run's repeated-sample summary with
    every unstable case (or the first ``limit``), least consistent first."""

    run_id: str
    label: str
    status: str
    samples: int
    cases_total: int
    metrics: list[RepeatedMetric]


def samples_report(
    session: Session,
    run_id: str,
    *,
    metrics: list[str] | None = None,
    limit: int | None = None,
    resamples: int = DEFAULT_RESAMPLES,
) -> SamplesReport:
    """Read the run's results and summarise each metric's samples (all metrics,
    or ``metrics``). Works on a run that is still executing."""
    run = get_run(session, run_id)
    samples = aggregates.run_samples(run)
    if samples == 1:
        raise PreconditionError(
            f"run {run.id} has one sample per case; set samples above 1 in its options"
        )
    names = aggregates.metric_names(run)
    unknown = [m for m in metrics or [] if m not in names]
    if unknown:
        raise InvalidInputError(
            f"metric(s) {', '.join(unknown)} not in run {run.id}; available: {', '.join(names)}"
        )
    if limit is not None and limit < 0:
        raise InvalidInputError("limit must not be negative")
    by_metric = sample_scores(session, run)[0]
    if metrics:
        by_metric = {n: (by_metric[n] if n in metrics else {}) for n in names}
    return SamplesReport(
        run_id=run.id,
        label=run.label,
        status=run.status,
        samples=samples,
        cases_total=aggregates.cases_total(session, run),
        metrics=_repeated_from(run, by_metric, resamples, limit),
    )
