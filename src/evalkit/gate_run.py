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

A cost limit (``max_cost``) stops the run too, as ``stopped_early``, when the
next case could take spending past it. Each result's cost (target and judges)
is counted the moment a worker finishes it, before that worker starts another
case, and the run is stopped once what was spent plus ``concurrency`` cases at
the dearest cost seen so far would exceed the limit: the cases still in flight
then fit. The limit is therefore exceeded only by a case dearer than every
one before it, or by the first ``concurrency`` cases, which start before any
cost is known. After the stop the gate takes one more look at the cases it had
read (``SequentialGate.look_now``); its intervals are reported and stored as
where the money ran out, and a verdict they reach counts.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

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

# Why the run stopped: a verdict, the cost limit, or every case was read.
# None when it was interrupted (Ctrl-C, shutdown).
StopReason = Literal["decided", "max_cost", "end"]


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
    # The deciding checkpoint's intervals, or for an undecided run the last
    # look's: where the run stood when it stopped.
    metrics: list[MetricLook]
    stop_reason: StopReason | None = None
    max_cost: float | None = None
    checked_at: int | None = None  # cases of the order read for ``metrics``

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
    max_cost: float | None = None,
) -> GateRunReport:
    """Create the candidate run from ``config`` in random order, execute it in
    this process and stop it as soon as the gate against the baseline decides,
    or before its cost (target and judges, in USD) could exceed ``max_cost``."""
    if max_cost is not None and not (math.isfinite(max_cost) and max_cost > 0):
        raise InvalidInputError("max_cost must be a positive number of USD")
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
    watch = _Watch(runner, run.id, gate, concurrency=options.concurrency, max_cost=max_cost)
    await runner.execute_watched(
        run.id, watch.on_written, watch.on_result if max_cost is not None else None
    )
    if watch.stopped_by == "max_cost":
        gate.look_now()
    with sessions() as session:
        stored = session.get_one(Run, run.id)
        report = _report(
            session, stored, baseline_id, gate, stopped_by=watch.stopped_by, max_cost=max_cost
        )
        stored.sequential = record(report)
        session.commit()
    return report


class _Watch:
    """What the runner calls back with: each finished result's cost, for the
    cost limit, and each write's saved results, for the gate."""

    def __init__(
        self,
        runner: Runner,
        run_id: str,
        gate: SequentialGate,
        *,
        concurrency: int,
        max_cost: float | None,
    ) -> None:
        self.runner = runner
        self.run_id = run_id
        self.gate = gate
        self.names = gate.metric_names
        self.concurrency = concurrency
        self.max_cost = max_cost
        self.stopped_by: StopReason | None = None
        self.spent = 0.0
        self.dearest = 0.0

    def stop(self, reason: StopReason) -> None:
        if self.stopped_by is None:
            self.stopped_by = reason
            self.runner.request_stop_early(self.run_id)

    def on_result(self, r: CaseResult) -> None:
        cost = r.cost_usd + r.judge_cost_usd
        self.spent += cost
        self.dearest = max(self.dearest, cost)
        # Every worker may be about to start a case as dear as the dearest yet.
        if (
            self.max_cost is not None
            and self.spent + self.concurrency * self.dearest > self.max_cost
        ):
            self.stop("max_cost")

    def on_written(self, results: list[CaseResult]) -> None:
        for r in results:
            self.gate.observe(
                r.case_id, {n: aggregates.score_of(r.status, r.scores, n) for n in self.names}
            )
        self.gate.advance()
        if self.gate.decided is not None:
            self.stop("decided")


def _report(
    session: Session,
    stored: Run,
    baseline_id: str,
    gate: SequentialGate,
    *,
    stopped_by: StopReason | None,
    max_cost: float | None,
) -> GateRunReport:
    final = gate.final
    # Where the run stood: the verdict's checkpoint, or else the last look.
    reached = final if final is not None else (gate.looks[-1] if gate.looks else None)
    total = len(gate.order)
    count, paid = session.execute(
        select(
            func.count(),
            func.coalesce(func.sum(Result.cost_usd + Result.judge_cost_usd), 0.0),
        ).where(Result.run_id == stored.id)
    ).one()
    executed, cost = int(count), float(paid)
    skipped = max(0, total - executed)
    reason = stopped_by
    if stored.status == "completed":
        # Every case ran, whether or not a stop was asked for in time.
        reason = "decided" if gate.decided is not None else "end"
    elif stored.status != "stopped_early":
        reason = None
    return GateRunReport(
        baseline=baseline_id,
        candidate=stored.id,
        status=stored.status,
        alpha=gate.alpha,
        min_effect=gate.min_effect,
        batch=gate.batch,
        confidence=1 - gate.alpha / len(gate.metric_names),
        decision=None if final is None else final.decision,
        decided_at=None if final is None else final.cases,
        cases_total=total,
        executed=executed,
        skipped=skipped,
        cost_usd=cost,
        saved_cost_usd=cost / executed * skipped if executed else 0.0,
        looks=len(gate.looks),
        metrics=[] if reached is None else reached.metrics,
        stop_reason=reason,
        max_cost=max_cost,
        checked_at=None if reached is None else reached.cases,
    )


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
    f = cand.case_filter
    cases = load_cases(session, cand_ds, f.get("split"), f.get("tags") or (), f.get("cases") or ())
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
        "stop_reason": report.stop_reason,
        "max_cost": report.max_cost,
        "checked_at": report.checked_at,
        "metrics": [
            {"metric": m.metric, "n": m.n, "mean": m.mean, "low": m.low, "high": m.high,
             "verdict": m.verdict}
            for m in report.metrics
        ],
    }  # fmt: skip
