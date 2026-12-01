"""``evalkit gate-run``: execute a candidate under a sequential gate.

The candidate run is created from a config in random case order and executed
in this process. Every write's saved results go to an ``evalkit.sequential``
gate against the completed baseline's scores; when a checkpoint decides, the
run is drained (no new cases, those in flight are finished and saved) and
recorded as ``stopped_early``. The decision, each metric's interval at the
deciding checkpoint, and what stopping saved are stored on the run
(``runs.sequential``), so ``evalkit show`` and the API report them later.

The gate reads results as this process writes them, so the run is executed
here and nowhere else: worker daemons never pick up a ``pending`` run.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from evalkit import aggregates, runqueue
from evalkit.datasets import load_cases
from evalkit.db.models import Dataset, Result, Run, utcnow
from evalkit.errors import InvalidInputError, PreconditionError
from evalkit.report import get_run, judge_changes, scorer_names
from evalkit.runner import CaseResult, Runner
from evalkit.runspec import RunConfig
from evalkit.sequential import DEFAULT_BATCH, Decision, MetricLook, SequentialGate, random_order


@dataclass(frozen=True)
class GateRunReport:
    """A candidate run executed against a completed baseline until a confidence
    sequence decided it, or its cases ran out."""

    baseline: str
    candidate: str
    status: str  # the candidate run's: stopped_early, completed, or interrupted
    alpha: float
    min_effect: float
    batch: int
    # The confidence level of each metric's interval: 1 - alpha / metrics.
    confidence: float
    # None when the run stopped (Ctrl-C, shutdown) before any verdict.
    decision: Decision | None
    decided_at: int | None  # cases of the order read at the deciding checkpoint
    cases_total: int
    executed: int  # results the candidate has, including cases in flight at the stop
    skipped: int  # cases never executed
    cost_usd: float  # what the candidate cost, target and judges
    # The cost of the skipped cases at the executed cases' mean cost.
    saved_cost_usd: float
    looks: int  # checkpoints evaluated
    metrics: list[MetricLook]

    @property
    def regressions(self) -> list[str]:
        return [m.metric for m in self.metrics if m.verdict == "worse"]

    @property
    def passed(self) -> bool:
        return self.decision == "pass"


@dataclass(frozen=True)
class _Setup:
    order: list[str]
    baseline: dict[str, dict[str, float]]


async def gate_run(
    runner: Runner,
    baseline_id: str,
    config: RunConfig,
    *,
    alpha: float = 0.05,
    min_effect: float = 0.0,
    metrics: Sequence[str] | None = None,
    batch: int = DEFAULT_BATCH,
    allow_judge_change: bool = False,
) -> GateRunReport:
    """Create the candidate run from ``config`` in random order, execute it in
    this process and stop it as soon as the gate against the baseline decides."""
    if config.options.mode == "batch":
        raise InvalidInputError(
            "a sequential gate needs online execution: a batch is one request for every case"
        )
    if config.matrix is not None:
        raise InvalidInputError("a sequential gate executes one run; remove the [matrix] table")
    if config.options.samples != 1:
        raise InvalidInputError(
            "a sequential gate observes one score per case; set samples = 1 "
            "(repeated samples are for evalkit run)"
        )
    # Checked before the run exists, so a bad setting costs nothing.
    SequentialGate([], {"_": {}}, alpha=alpha, min_effect=min_effect, batch=batch)
    sessions = runner.sessions
    with sessions() as session:
        base = get_run(session, baseline_id)
        if base.status != "completed":
            raise PreconditionError(f"baseline run {base.id} is {base.status}, not completed")
    options = config.options.model_copy(update={"order": "random"})
    run = runner.create_run(config.model_copy(update={"options": options}))
    try:
        with sessions() as session:
            setup = _setup(session, baseline_id, run.id, metrics, allow_judge_change)
        gate = SequentialGate(
            setup.order, setup.baseline, alpha=alpha, min_effect=min_effect, batch=batch
        )
    except BaseException:
        # Nothing was executed; do not leave a pending run behind.
        with sessions() as session:
            runqueue.cancel(session, run.id, utcnow())
            session.commit()
        raise
    names = gate.metric_names
    stopping = False

    def on_written(results: list[CaseResult]) -> None:
        nonlocal stopping
        for r in results:
            gate.observe(r.case_id, {n: aggregates.score_of(r.status, r.scores, n) for n in names})
        gate.advance()
        if gate.decided is not None and not stopping:
            stopping = True
            runner.request_stop_early(run.id)

    await runner.execute_watched(run.id, on_written)
    final = gate.final
    total = len(setup.order)
    with sessions() as session:
        stored = session.get_one(Run, run.id)
        count, spent = session.execute(
            select(
                func.count(),
                func.coalesce(func.sum(Result.cost_usd + Result.judge_cost_usd), 0.0),
            ).where(Result.run_id == run.id)
        ).one()
        executed, cost = int(count), float(spent)
        skipped = max(0, total - executed)
        report = GateRunReport(
            baseline=baseline_id,
            candidate=run.id,
            status=stored.status,
            alpha=alpha,
            min_effect=min_effect,
            batch=batch,
            confidence=1 - alpha / len(names),
            decision=None if final is None else final.decision,
            decided_at=None if final is None else final.cases,
            cases_total=total,
            executed=executed,
            skipped=skipped,
            cost_usd=cost,
            saved_cost_usd=cost / executed * skipped if executed else 0.0,
            looks=len(gate.looks),
            metrics=[] if final is None else final.metrics,
        )
        stored.sequential = record(report)
        session.commit()
    return report


def _setup(
    session: Session,
    baseline_id: str,
    candidate_id: str,
    metrics: Sequence[str] | None,
    allow_judge_change: bool,
) -> _Setup:
    """The metrics to gate, the baseline's scores by case, and the candidate's
    case order, after the checks ``evalkit gate`` makes on two finished runs."""
    base = session.get_one(Run, baseline_id)
    cand = session.get_one(Run, candidate_id)
    base_ds = session.get_one(Dataset, base.dataset_id)
    cand_ds = session.get_one(Dataset, cand.dataset_id)
    if base_ds.content_hash != cand_ds.content_hash:
        raise PreconditionError(
            f"the baseline ran on {base_ds.name} v{base_ds.version} and the config names "
            f"{cand_ds.name} v{cand_ds.version}: a sequential gate pairs the cases of the "
            "same dataset content"
        )
    base_names = set(aggregates.metric_names(base))
    shared = [n for n, _ in scorer_names(cand) if n in base_names]
    if metrics:
        unknown = [m for m in metrics if m not in shared]
        if unknown:
            raise InvalidInputError(
                f"metric(s) {', '.join(unknown)} not in both runs; available: {', '.join(shared)}"
            )
        selected = list(dict.fromkeys(metrics))
    else:
        selected = [n for n, gate in scorer_names(cand) if gate and n in base_names]
    if not selected:
        raise PreconditionError("the baseline and the config have no gated metric in common")
    changed = judge_changes(base, cand, selected)
    if changed and not allow_judge_change:
        detail = "; ".join(f"{c.metric}: {', '.join(c.changes)}" for c in changed)
        raise PreconditionError(
            f"the judge changed between the baseline and the config ({detail}), so a score "
            "change may come from the judge; pass --allow-judge-change to gate anyway"
        )
    arrays = aggregates.load_scores(session, base, selected)
    ids = aggregates.case_order(session, base.dataset_id)
    baseline = {
        name: {
            case_id: float(v)
            for case_id, v in zip(ids, arrays[name].tolist(), strict=True)
            if not math.isnan(v)
        }
        for name in selected
    }
    cases = load_cases(
        session, cand_ds, cand.case_filter.get("split"), cand.case_filter.get("tags") or ()
    )
    # The order the runner seeds the case leases in (``Runner._load_cases``).
    return _Setup(random_order([c.id for c in cases], cand.seed), baseline)


def record(report: GateRunReport) -> dict[str, object]:
    """What ``runs.sequential`` stores."""
    return {
        "baseline": report.baseline,
        "alpha": report.alpha,
        "min_effect": report.min_effect,
        "batch": report.batch,
        "confidence": report.confidence,
        "decision": report.decision,
        "decided_at": report.decided_at,
        "cases_total": report.cases_total,
        "executed": report.executed,
        "skipped": report.skipped,
        "cost_usd": report.cost_usd,
        "saved_cost_usd": report.saved_cost_usd,
        "looks": report.looks,
        "metrics": [
            {"metric": m.metric, "n": m.n, "mean": m.mean, "low": m.low, "high": m.high,
             "verdict": m.verdict}
            for m in report.metrics
        ],
    }  # fmt: skip
