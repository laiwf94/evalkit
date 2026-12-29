"""The console's run pages: the runs list, a run's detail with its cases, and
the comparison of two runs with verdicts per metric and slice, interval charts
and per-case text diffs.

Every number on these pages comes from the same code as the CLI and the API:
:func:`evalkit.report.summarize` for a run and
:func:`evalkit.report.compare_runs` for a comparison, so a verdict in the
browser is the verdict the gate gives. The per-case list of a comparison reads
the same compact score arrays the comparison pairs (``run_scores``), not the
result rows, so finding the changed cases costs one array per metric however
large the runs are; only the cases on the page are read in full.
"""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Any, Final, Literal
from urllib.parse import urlencode

import numpy as np
from fastapi import Query, Request, Response
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from evalkit import aggregates
from evalkit.config import GateRules
from evalkit.console import (
    ProjectView,
    _Page,
    _services,
    charts,
    diffs,
    open_project,
    render,
    viewer_of,
)
from evalkit.db.models import Dataset, DatasetCase, Result, Run, as_utc
from evalkit.db.scoped import using
from evalkit.errors import (
    ConflictError,
    EvalkitError,
    InvalidInputError,
    NotFoundError,
    PreconditionError,
)
from evalkit.report import CompareReport, RunSummary, compare_runs, paired_scores, summarize
from evalkit.stats import Comparison

RUNS_PER_PAGE: Final = 50
CASES_PER_PAGE: Final = 25
# Runs offered in the comparison form's lists, newest first.
PICKABLE_RUNS: Final = 100
# The longest output, input or expected value shown in full on a page.
MAX_SHOWN_CHARS: Final = 20_000
MAX_PAGE: Final = 10_000
ALPHAS: Final = (0.01, 0.05, 0.1)

RunFilter = Literal["all", "errors", "imperfect"]
CaseFilter = Literal["changed", "worse", "all"]

_EVALKIT_STATUS: Final = {
    InvalidInputError: 400,
    NotFoundError: 404,
    ConflictError: 409,
    PreconditionError: 412,
}

Page = Annotated[int, Query(ge=1, le=MAX_PAGE)]


def _when(value: datetime | None) -> str:
    return "" if value is None else as_utc(value).strftime("%Y-%m-%d %H:%M UTC")


def _shown(value: Any) -> tuple[str, bool]:
    """A stored value as text for a page, and whether it was cut short."""
    if value is None:
        return "", False
    text = value if isinstance(value, str) else json.dumps(value, indent=2, ensure_ascii=False)
    if len(text) > MAX_SHOWN_CHARS:
        return text[:MAX_SHOWN_CHARS], True
    return text, False


def _status_of(exc: EvalkitError) -> int:
    for kind, status in _EVALKIT_STATUS.items():
        if isinstance(exc, kind):
            return status
    return 500


# The runs list ----------------------------------------------------------------


@dataclass(frozen=True)
class RunRow:
    id: str
    label: str
    status: str
    dataset: str
    dataset_version: int
    target: str
    cases_total: int | None
    created: str
    finished: str
    url: str


@dataclass(frozen=True)
class RunList:
    runs: list[RunRow]
    statuses: list[str]  # every status a run of the project has, for the filter
    page: int
    has_more: bool


def _target(spec: dict[str, Any]) -> str:
    kind = str(spec.get("type", ""))
    model = spec.get("model")
    return f"{kind} · {model}" if isinstance(model, str) and model else kind


def list_runs(
    session: Session,
    project: ProjectView,
    *,
    label: str = "",
    status: str = "",
    page: int = 1,
) -> RunList:
    """The project's runs, newest first, a page at a time. ``label`` matches
    any part of a run's label; ``status`` is exact."""
    query = select(Run, Dataset.name, Dataset.version).join(Dataset, Dataset.id == Run.dataset_id)
    if label:
        query = query.where(Run.label.contains(label, autoescape=True))
    if status:
        query = query.where(Run.status == status)
    query = (
        query.order_by(Run.created_at.desc(), Run.id.desc())
        .offset((page - 1) * RUNS_PER_PAGE)
        .limit(RUNS_PER_PAGE + 1)
    )
    rows = session.execute(query).all()
    runs = [
        RunRow(
            id=run.id,
            label=run.label,
            status=run.status,
            dataset=name,
            dataset_version=version,
            target=_target(run.target_spec),
            cases_total=run.cases_total,
            created=_when(run.created_at),
            finished=_when(run.finished_at),
            url=f"{project.url}/runs/{run.id}",
        )
        for run, name, version in rows[:RUNS_PER_PAGE]
    ]
    statuses = sorted(session.scalars(select(Run.status).distinct()))
    return RunList(runs, statuses, page, len(rows) > RUNS_PER_PAGE)


# A run ------------------------------------------------------------------------


@dataclass(frozen=True)
class MetricRow:
    name: str
    mean: str
    interval: str
    n: int
    unscorable: int
    gate: bool
    bar: charts.IntervalBar | None


@dataclass(frozen=True)
class Score:
    name: str
    value: str  # "" when the case could not be scored
    detail: str
    low: bool  # below full marks


@dataclass(frozen=True)
class CaseView:
    case_id: str
    sample: int
    status: str
    error: str
    output: str
    output_cut: bool
    input: str
    input_cut: bool
    expected: str
    expected_cut: bool
    scores: list[Score]
    latency_ms: float
    cost_usd: float
    cached: bool


@dataclass(frozen=True)
class CasePage:
    cases: list[CaseView]
    total: int  # cases matching the filter
    page: int
    pages: int


@dataclass(frozen=True)
class RunDetail:
    summary: RunSummary
    url: str
    metrics: list[MetricRow]
    axis: charts.Axis
    created: str
    finished: str
    cases: CasePage
    filter: RunFilter
    others: list[RunRow]  # runs to compare this one with


def metric_rows(summary: RunSummary) -> list[MetricRow]:
    rows = []
    for m in summary.metrics:
        bar = None
        if m.mean is not None and m.ci_low is not None and m.ci_high is not None:
            bar = charts.interval(m.mean, m.ci_low, m.ci_high, what=f"{m.name} mean")
        rows.append(
            MetricRow(
                name=m.name,
                mean="" if m.mean is None else charts.percent(m.mean),
                interval=""
                if m.ci_low is None or m.ci_high is None
                else f"{charts.percent(m.ci_low)} to {charts.percent(m.ci_high)}",
                n=m.n,
                unscorable=m.unscorable,
                gate=m.gate,
                bar=bar,
            )
        )
    return rows


def _scores(status: str, stored: dict[str, Any], names: Sequence[str]) -> list[Score]:
    out = []
    for name in names:
        entry = stored.get(name) or {}
        value = aggregates.score_of(status, stored, name)
        detail = str(entry.get("detail") or "") if status == "ok" else "the target call failed"
        out.append(
            Score(
                name=name,
                value="" if value is None else f"{value:.3g}",
                detail=detail,
                low=value is not None and value < 1.0,
            )
        )
    return out


def _imperfect(status: str, stored: dict[str, Any], names: Sequence[str]) -> bool:
    if status != "ok":
        return True
    for name in names:
        value = aggregates.score_of(status, stored, name)
        if value is not None and value < 1.0:
            return True
    return False


def _pages(total: int, per_page: int) -> int:
    return max(1, math.ceil(total / per_page))


def run_cases(session: Session, run: Run, *, show: RunFilter, page: int) -> CasePage:
    """One page of a run's results in case order: all of them, the errors, or
    those below full marks on some metric (errors included)."""
    names = aggregates.metric_names(run)
    where = Result.run_id == run.id
    if show == "errors":
        where = where & (Result.status != "ok")
    start = (page - 1) * CASES_PER_PAGE
    if show == "imperfect":
        # Scores are JSON, so this filter runs here: one pass over the
        # run's (case, status, scores), keeping only the keys on the page.
        keys: list[tuple[str, int]] = []
        total = 0
        rows = session.execute(
            select(Result.case_id, Result.sample, Result.status, Result.scores)
            .where(where)
            .order_by(Result.case_id, Result.sample)
            .execution_options(yield_per=2_000)
        )
        for case_id, sample, status, stored in rows:
            if _imperfect(status, stored, names):
                if start <= total < start + CASES_PER_PAGE:
                    keys.append((case_id, sample))
                total += 1
        wanted = set(keys)
        found = (
            [
                r
                for r in session.scalars(
                    select(Result).where(
                        Result.run_id == run.id, Result.case_id.in_({k[0] for k in keys})
                    )
                )
                if (r.case_id, r.sample) in wanted
            ]
            if keys
            else []
        )
        found.sort(key=lambda r: (r.case_id, r.sample))
    else:
        total = int(session.scalar(select(func.count(Result.id)).where(where)) or 0)
        found = list(
            session.scalars(
                select(Result)
                .where(where)
                .order_by(Result.case_id, Result.sample)
                .offset(start)
                .limit(CASES_PER_PAGE)
            )
        )
    cases = _dataset_cases(session, run.dataset_id, {r.case_id for r in found})
    views = []
    for r in found:
        source = cases.get(r.case_id)
        output, output_cut = _shown(r.output)
        given, given_cut = _shown(None if source is None else source.input)
        expected, expected_cut = _shown(None if source is None else source.expected)
        views.append(
            CaseView(
                case_id=r.case_id,
                sample=r.sample,
                status=r.status,
                error=r.error,
                output=output,
                output_cut=output_cut,
                input=given,
                input_cut=given_cut,
                expected=expected,
                expected_cut=expected_cut,
                scores=_scores(r.status, r.scores, names),
                latency_ms=r.latency_ms,
                cost_usd=r.cost_usd + r.judge_cost_usd,
                cached=r.cached,
            )
        )
    return CasePage(views, total, page, _pages(total, CASES_PER_PAGE))


def _dataset_cases(session: Session, dataset_id: int, ids: set[str]) -> dict[str, DatasetCase]:
    if not ids:
        return {}
    rows = session.scalars(
        select(DatasetCase).where(
            DatasetCase.dataset_id == dataset_id, DatasetCase.case_id.in_(ids)
        )
    )
    return {c.case_id: c for c in rows}


def _pickable(session: Session, project: ProjectView, *always: str) -> list[RunRow]:
    """Recent completed runs for the comparison form, and the runs it names."""
    recent = list_runs(session, project, status="completed").runs[:PICKABLE_RUNS]
    have = {r.id for r in recent}
    for run_id in always:
        if run_id and run_id not in have:
            run = session.get(Run, run_id)
            if run is not None:
                ds = session.get_one(Dataset, run.dataset_id)
                recent.append(
                    RunRow(
                        id=run.id,
                        label=run.label,
                        status=run.status,
                        dataset=ds.name,
                        dataset_version=ds.version,
                        target=_target(run.target_spec),
                        cases_total=run.cases_total,
                        created=_when(run.created_at),
                        finished=_when(run.finished_at),
                        url=f"{project.url}/runs/{run.id}",
                    )
                )
                have.add(run.id)
    return recent


def run_detail(
    session: Session, project: ProjectView, run_id: str, *, show: RunFilter, page: int
) -> RunDetail:
    summary = summarize(session, run_id)
    run = session.get_one(Run, run_id)
    return RunDetail(
        summary=summary,
        url=f"{project.url}/runs/{run_id}",
        metrics=metric_rows(summary),
        axis=charts.axis(charts.UNIT),
        created=_when(summary.created_at),
        finished=_when(summary.finished_at),
        cases=run_cases(session, run, show=show, page=page),
        filter=show,
        others=[r for r in _pickable(session, project) if r.id != run_id],
    )


# A comparison -----------------------------------------------------------------


@dataclass(frozen=True)
class VerdictRow:
    metric: str
    verdict: str
    tone: str
    baseline: str
    candidate: str
    difference: str
    interval: str
    p_adjusted: str
    pairs: int
    mde: str
    bar: charts.IntervalBar


@dataclass(frozen=True)
class SliceRow:
    name: str
    cases: int
    cells: list[VerdictRow | None]  # one per compared metric; None when not tested
    too_small: dict[str, int]
    regressed: bool


@dataclass(frozen=True)
class Delta:
    metric: str
    baseline: str
    candidate: str
    change: str
    tone: str


@dataclass(frozen=True)
class CaseDiff:
    case_id: str
    deltas: list[Delta]
    baseline_status: str
    candidate_status: str
    baseline_error: str
    candidate_error: str
    diff: diffs.TextDiff
    input: str
    input_cut: bool
    expected: str
    expected_cut: bool


@dataclass(frozen=True)
class CaseDiffPage:
    cases: list[CaseDiff]
    total: int
    compared: int
    page: int
    pages: int
    sort: str
    show: CaseFilter


@dataclass(frozen=True)
class ComparisonView:
    report: CompareReport
    baseline: RunRow
    candidate: RunRow
    verdicts: list[VerdictRow]
    metrics: list[str]
    slices: list[SliceRow]
    axis: charts.Axis
    cases: CaseDiffPage
    passed: bool
    failures: list[str]


@dataclass(frozen=True)
class CompareForm:
    baseline: str
    candidate: str
    by: str
    alpha: float
    min_effect: float
    sort: str
    show: CaseFilter
    page: int

    def query(self, **changes: Any) -> str:
        """This comparison's query string with ``changes``, for links."""
        fields = {
            "baseline": self.baseline,
            "candidate": self.candidate,
            "by": self.by,
            "alpha": self.alpha,
            "min_effect": self.min_effect,
            "sort": self.sort,
            "show": self.show,
            "page": self.page,
        }
        fields.update(changes)
        return urlencode({k: v for k, v in fields.items() if v not in ("", None)})


TONES: Final = {"better": "better", "worse": "worse", "no detectable change": "same"}


def _verdict_row(c: Comparison, scale: charts.Scale, min_effect: float) -> VerdictRow:
    tone = TONES[c.verdict]
    return VerdictRow(
        metric=c.metric,
        verdict=c.verdict,
        tone=tone,
        baseline=charts.percent(c.baseline_mean),
        candidate=charts.percent(c.candidate_mean),
        difference=charts.percent(c.difference, signed=True),
        interval=f"{charts.percent(c.ci_low, signed=True)} to "
        f"{charts.percent(c.ci_high, signed=True)}",
        p_adjusted=f"{c.p_adjusted:.3g}",
        pairs=c.n_pairs,
        mde="" if c.mde is None else charts.percent(c.mde),
        bar=charts.interval(
            c.difference,
            c.ci_low,
            c.ci_high,
            scale=scale,
            tone=tone,
            signed=True,
            min_effect=min_effect,
            what=f"{c.metric} difference",
        ),
    )


def _run_row(session: Session, project: ProjectView, run_id: str) -> RunRow:
    run = session.get_one(Run, run_id)
    ds = session.get_one(Dataset, run.dataset_id)
    return RunRow(
        id=run.id,
        label=run.label,
        status=run.status,
        dataset=ds.name,
        dataset_version=ds.version,
        target=_target(run.target_spec),
        cases_total=run.cases_total,
        created=_when(run.created_at),
        finished=_when(run.finished_at),
        url=f"{project.url}/runs/{run.id}",
    )


def case_diffs(
    session: Session,
    baseline_id: str,
    candidate_id: str,
    metrics: list[str],
    *,
    sort: str,
    show: CaseFilter,
    page: int,
) -> CaseDiffPage:
    """One page of the compared cases, with how each metric moved and a diff
    of the two outputs. ``changed`` keeps cases whose score moved on some
    compared metric, ``worse`` those that dropped on one; they are ordered by
    the change on ``sort`` (biggest drop first), then by case id.

    The scores are the arrays the comparison paired, so a case's score is its
    mean over samples; the diff is of each run's first sample."""
    pairs = paired_scores(session, baseline_id, candidate_id, metrics=metrics)
    order = aggregates.case_order(session, pairs.candidate_dataset.id)
    ids = np.asarray(order, dtype=object)
    if pairs.candidate_index is not None:
        ids = ids[pairs.candidate_index]
    names = [m for m in metrics if m in pairs.scores]
    base = np.vstack([pairs.scores[m][0] for m in names])
    cand = np.vstack([pairs.scores[m][1] for m in names])
    delta = cand - base
    scored = ~np.isnan(base) & ~np.isnan(cand)
    moved = (scored & (np.abs(delta) > 1e-12)) | (np.isnan(base) != np.isnan(cand))
    dropped = scored & (delta < -1e-12)
    if show == "changed":
        keep = moved.any(axis=0)
    elif show == "worse":
        keep = dropped.any(axis=0)
    else:
        keep = np.ones(ids.shape[0], dtype=bool)
    chosen = np.flatnonzero(keep)
    row = names.index(sort) if sort in names else 0
    key = np.where(scored[row], delta[row], np.inf)[chosen]
    worst = np.where(scored, delta, np.inf).min(axis=0)[chosen]
    # lexsort sorts by the last key first: the sort metric's change, then the
    # biggest drop on any metric, then the case id (positions are in id order).
    ranked = chosen[np.lexsort((chosen, worst, key))]
    total = int(ranked.shape[0])
    start = (page - 1) * CASES_PER_PAGE
    picked = ranked[start : start + CASES_PER_PAGE]
    page_ids = [str(ids[i]) for i in picked]
    base_results = _first_samples(session, baseline_id, page_ids)
    cand_results = _first_samples(session, candidate_id, page_ids)
    sources = _dataset_cases(session, pairs.candidate_dataset.id, set(page_ids))
    out = []
    for position, case_id in zip(picked, page_ids, strict=True):
        b, k = base_results.get(case_id), cand_results.get(case_id)
        source = sources.get(case_id)
        given, given_cut = _shown(None if source is None else source.input)
        expected, expected_cut = _shown(None if source is None else source.expected)
        deltas = []
        for i, name in enumerate(names):
            before, after = base[i, position], cand[i, position]
            change = after - before
            if math.isnan(before) or math.isnan(after):
                text, tone = "", "plain"
            else:
                text = charts.percent(change, signed=True)
                tone = "worse" if change < -1e-12 else "better" if change > 1e-12 else "same"
            deltas.append(
                Delta(
                    metric=name,
                    baseline="" if math.isnan(before) else f"{before:.3g}",
                    candidate="" if math.isnan(after) else f"{after:.3g}",
                    change=text,
                    tone=tone,
                )
            )
        out.append(
            CaseDiff(
                case_id=case_id,
                deltas=deltas,
                baseline_status="" if b is None else b.status,
                candidate_status="" if k is None else k.status,
                baseline_error="" if b is None else b.error,
                candidate_error="" if k is None else k.error,
                diff=diffs.diff(None if b is None else b.output, None if k is None else k.output),
                input=given,
                input_cut=given_cut,
                expected=expected,
                expected_cut=expected_cut,
            )
        )
    return CaseDiffPage(
        cases=out,
        total=total,
        compared=int(ids.shape[0]),
        page=page,
        pages=_pages(total, CASES_PER_PAGE),
        sort=names[row],
        show=show,
    )


def _first_samples(session: Session, run_id: str, case_ids: list[str]) -> dict[str, Result]:
    if not case_ids:
        return {}
    rows = session.scalars(
        select(Result).where(
            Result.run_id == run_id, Result.sample == 0, Result.case_id.in_(case_ids)
        )
    )
    return {r.case_id: r for r in rows}


def comparison(session: Session, project: ProjectView, form: CompareForm) -> ComparisonView:
    rules = GateRules(by=form.by) if form.by else None
    report = compare_runs(
        session,
        form.baseline,
        form.candidate,
        alpha=form.alpha,
        min_effect=form.min_effect,
        slices=rules,
    )
    compared = report.comparisons + (
        [c for s in report.slices.slices for c in s.comparisons] if report.slices else []
    )
    scale = charts.difference_scale(
        [b for c in compared for b in (c.ci_low, c.ci_high)], form.min_effect
    )
    metrics = [c.metric for c in report.comparisons]
    slices = []
    if report.slices is not None:
        for s in report.slices.slices:
            by_metric = {c.metric: c for c in s.comparisons}
            slices.append(
                SliceRow(
                    name=s.name,
                    cases=s.cases,
                    cells=[
                        _verdict_row(by_metric[m], scale, form.min_effect)
                        if m in by_metric
                        else None
                        for m in metrics
                    ],
                    too_small=dict(s.too_small),
                    regressed=bool(s.regressions),
                )
            )
    cases = case_diffs(
        session,
        form.baseline,
        form.candidate,
        metrics,
        sort=form.sort,
        show=form.show,
        page=form.page,
    )
    return ComparisonView(
        report=report,
        baseline=_run_row(session, project, report.baseline),
        candidate=_run_row(session, project, report.candidate),
        verdicts=[_verdict_row(c, scale, form.min_effect) for c in report.comparisons],
        metrics=metrics,
        slices=slices,
        axis=charts.axis(scale, signed=True),
        cases=cases,
        passed=report.passed,
        failures=report.failures,
    )


# Pages ------------------------------------------------------------------------


async def runs_page(
    request: Request,
    project: str,
    *,
    label: Annotated[str, Query(max_length=128)] = "",
    status: Annotated[str, Query(max_length=16)] = "",
    page: Page = 1,
) -> Response:
    """The project's runs, newest first, filtered by label and status."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
    except _Page as stop:
        return stop.response
    svc = _services(request)

    def load() -> RunList:
        with using(found.id), svc.sessions() as session:
            return list_runs(session, found, label=label.strip(), status=status, page=page)

    listing = await asyncio.to_thread(load)
    return render(
        request,
        "runs.html",
        {
            "project": found,
            "page": "runs",
            "listing": listing,
            "label": label,
            "status": status,
            "compare_url": f"{found.url}/compare",
        },
        viewer=viewer,
    )


async def run_page(
    request: Request,
    project: str,
    run_id: str,
    show: RunFilter = "all",
    page: Page = 1,
) -> Response:
    """One run: its summary, metrics with their intervals, and its cases."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
    except _Page as stop:
        return stop.response
    if len(run_id) > 64:
        raise NotFoundError(f"run {run_id[:64]} not found")
    svc = _services(request)

    def load() -> RunDetail:
        with using(found.id), svc.sessions() as session:
            return run_detail(session, found, run_id, show=show, page=page)

    detail = await asyncio.to_thread(load)
    return render(
        request,
        "run.html",
        {
            "project": found,
            "page": "runs",
            "run": detail,
            "compare_url": f"{found.url}/compare",
        },
        viewer=viewer,
    )


async def compare_page(
    request: Request,
    project: str,
    *,
    baseline: Annotated[str, Query(max_length=64)] = "",
    candidate: Annotated[str, Query(max_length=64)] = "",
    by: Annotated[str, Query(max_length=160)] = "",
    alpha: Annotated[float, Query(gt=0, lt=1)] = 0.05,
    min_effect: Annotated[float, Query(ge=0, le=1)] = 0.0,
    sort: Annotated[str, Query(max_length=128)] = "",
    show: CaseFilter = "changed",
    page: Page = 1,
) -> Response:
    """Two runs side by side: the gate's verdict per metric and per slice,
    the intervals as a chart, and the cases that moved with their diffs.
    Without both runs it is the form alone."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
    except _Page as stop:
        return stop.response
    svc = _services(request)
    form = CompareForm(
        baseline.strip(),
        candidate.strip(),
        by.strip(),
        alpha,
        min_effect,
        sort.strip(),
        show,
        page,
    )

    def load() -> tuple[list[RunRow], ComparisonView | None, str, int]:
        with using(found.id), svc.sessions() as session:
            pickable = _pickable(session, found, form.baseline, form.candidate)
            if not (form.baseline and form.candidate):
                return pickable, None, "", 200
            try:
                return pickable, comparison(session, found, form), "", 200
            except EvalkitError as exc:
                return pickable, None, exc.message, _status_of(exc)
            except ValidationError:
                return (
                    pickable,
                    None,
                    f"Slice by tag, split or metadata.KEY, not {form.by!r}.",
                    400,
                )

    pickable, view, problem, status_code = await asyncio.to_thread(load)
    return render(
        request,
        "compare.html",
        {
            "project": found,
            "page": "compare",
            "form": form,
            "runs": pickable,
            "view": view,
            "problem": problem,
            "alphas": ALPHAS,
        },
        viewer=viewer,
        status=status_code,
    )


__all__ = [
    "CASES_PER_PAGE",
    "RUNS_PER_PAGE",
    "CaseDiff",
    "CaseDiffPage",
    "CasePage",
    "CaseView",
    "CompareForm",
    "ComparisonView",
    "RunDetail",
    "RunList",
    "RunRow",
    "case_diffs",
    "compare_page",
    "comparison",
    "list_runs",
    "metric_rows",
    "run_cases",
    "run_detail",
    "run_page",
    "runs_page",
]
