"""The console's playground: edit a registry prompt, run the edit on a sample
of cases next to the version a label points at, watch both runs progress, and
promote the edit to a new registry version.

**Where the settings come from.** A prompt in the registry is only text; the
model, its parameters, the scorers and the dataset are in the runs that used
it. The playground therefore starts from a *source run*: a run whose target
named this prompt (``prompt = "NAME@production"``), the newest by default. A
trial copies that run's target, scorers, dataset version and options, so the
edit is judged the way the prompt is judged already.

**A trial is two ordinary runs.** One runs the version the chosen label points
at, pinned as ``NAME@N``, so the run records the version as any registry run
does; the other runs the edited system prompt and template inline. Both list
the same sample in their case filter (``CaseFilter.cases``), run each case
once, and are queued for the workers like any run created through the API,
with a priority above the default, since someone is waiting for them. Being
ordinary runs, they are cached, budgeted, audited and comparable: the
production side usually costs nothing, since the source run already paid for
the same calls, and the full comparison page reads them like any pair.

**The sample** is drawn from the cases the source run selected: a seeded
random draw, a draw from the cases it scored below full marks (where an edit
is usually aimed), or case ids listed by hand. At most :data:`MAX_SAMPLE`.

**Progress.** The trial's page shows the counts and every output written so
far, and works without JavaScript (reload it). With JavaScript, the page opens
``/events``, a server-sent event stream that sends the counts whenever they
change and ``done`` when both runs have finished; the script then reloads the
page to show the results.

**Promotion** pushes the edited content as the prompt's next version (content
the prompt already has returns that version) and, when asked, moves the label
by compare-and-set from the version the trial ran against: if someone moved
the label since, the move is refused with where it is now, exactly as
``evalkit prompt label`` refuses a stale move.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from typing import Annotated, Any, Final, Literal
from urllib.parse import urlencode

from fastapi import Query, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from evalkit import aggregates, runqueue
from evalkit.authz import Permission
from evalkit.console import (
    ACTIVE_RUN_STATUSES,
    ProjectView,
    Viewer,
    _Page,
    _services,
    can,
    changing,
    diffs,
    harden,
    open_project,
    read_form,
    render,
    see_other,
    viewer_of,
)
from evalkit.console.runs import _shown, _status_of, _target, _when
from evalkit.db.models import Dataset, DatasetCase, Result, Run, utcnow
from evalkit.db.scoped import using
from evalkit.errors import ConflictError, EvalkitError, InvalidInputError, NotFoundError
from evalkit.prompts import (
    LATEST,
    MAX_NOTE,
    MAX_TEXT,
    get_prompt,
    labels_of,
    list_prompts,
    move_label,
    push_version,
    resolve,
    validate_label,
    validate_prompt_name,
)
from evalkit.runspec import RunConfig
from evalkit.targets.template import placeholders

# The most cases one trial runs: a playground is for looking at outputs.
MAX_SAMPLE: Final = 50
DEFAULT_SAMPLE: Final = 10
# Source runs offered for a prompt, newest first, out of the newest runs read.
SOURCE_RUNS: Final = 20
SCANNED_RUNS: Final = 1000
# Trials are interactive: queued ahead of runs at the default priority (0).
PRIORITY: Final = 100
LABEL_PREFIX: Final = "playground "
# The event stream: how often it reads the counts, how long it may stay quiet
# before a comment keeps proxies from closing it, and how long one stream
# lasts (the browser reconnects after ``RETRY_MS``).
POLL_SECONDS: Final = 1.0
HEARTBEAT_SECONDS: Final = 15.0
STREAM_SECONDS: Final = 300.0
RETRY_MS: Final = 3000

SampleKind = Literal["random", "imperfect", "listed"]
SAMPLE_KINDS: Final[tuple[SampleKind, ...]] = ("random", "imperfect", "listed")
Seed = Annotated[int, Query(ge=0, le=2**31 - 1)]
Count = Annotated[int | None, Query(ge=0, le=1_000_000_000)]
RunRef = Annotated[str, Query(max_length=64)]


def _url(project: ProjectView, name: str) -> str:
    return f"{project.url}/playground/{name}"


def _check_name(name: str) -> str:
    try:
        return validate_prompt_name(name)
    except InvalidInputError:
        raise NotFoundError(f"prompt {name[:128]!r} not found") from None


# The prompts ------------------------------------------------------------------


@dataclass(frozen=True)
class PromptRow:
    name: str
    description: str
    latest: int
    labels: dict[str, int]
    url: str


def prompt_rows(session: Session, project: ProjectView) -> list[PromptRow]:
    return [
        PromptRow(p.name, p.description, p.latest_version, p.labels, _url(project, p.name))
        for p in list_prompts(session)
    ]


# Source runs --------------------------------------------------------------------


@dataclass(frozen=True)
class SourceRun:
    id: str
    label: str
    status: str
    version: int  # the prompt version the run used
    dataset: str
    dataset_version: int
    target: str
    cases_total: int | None
    created: str
    url: str


def _is_source(run: Run, name: str) -> bool:
    pinned = run.prompt or {}
    return pinned.get("name") == name and run.target_spec.get("type") == "prompt"


def _source_row(project: ProjectView, run: Run, dataset: Dataset) -> SourceRun:
    return SourceRun(
        id=run.id,
        label=run.label,
        status=run.status,
        version=int((run.prompt or {}).get("version") or 0),
        dataset=dataset.name,
        dataset_version=dataset.version,
        target=_target(run.target_spec),
        cases_total=run.cases_total,
        created=_when(run.created_at),
        url=f"{project.url}/runs/{run.id}",
    )


def source_runs(session: Session, project: ProjectView, name: str) -> list[SourceRun]:
    """The newest runs whose target named prompt ``name``, other than the
    playground's own: what a trial can take its model, scorers and dataset
    from. Only the ids, labels and prompt
    records of the newest runs are read to find them (``runs.prompt`` is JSON,
    which a database may hold as JSON null, so the test is made here)."""
    recent = session.execute(
        select(Run.id, Run.label, Run.prompt)
        .order_by(Run.created_at.desc(), Run.id.desc())
        .limit(SCANNED_RUNS)
    )
    ids = [
        run_id
        for run_id, label, pinned in recent
        if (pinned or {}).get("name") == name and not label.startswith(LABEL_PREFIX)
    ]
    if not ids:
        return []
    rows = session.execute(
        select(Run, Dataset).join(Dataset, Dataset.id == Run.dataset_id).where(Run.id.in_(ids))
    )
    order = {run_id: i for i, run_id in enumerate(ids)}
    found = sorted(
        (_source_row(project, run, dataset) for run, dataset in rows if _is_source(run, name)),
        key=lambda s: order[s.id],
    )
    return found[:SOURCE_RUNS]


def _source(session: Session, name: str, run_id: str) -> Run:
    run = session.get(Run, run_id) if run_id and len(run_id) <= 64 else None
    if run is None or not _is_source(run, name):
        raise NotFoundError(f"run {run_id[:64]!r} is not a run of prompt {name!r}")
    return run


# The editor -------------------------------------------------------------------


@dataclass(frozen=True)
class Editor:
    name: str
    description: str
    url: str
    labels: dict[str, int]
    latest: int
    against: str  # a label, or "latest"
    version: int  # the version ``against`` points at now
    base_system: str
    base_template: str
    system: str
    template: str
    sources: list[SourceRun]
    source: SourceRun | None
    sample: SampleKind
    size: int
    seed: int
    cases: str  # the listed case ids, one a line


def _default_against(labels: Mapping[str, int]) -> str:
    if "production" in labels:
        return "production"
    return next(iter(labels), LATEST)


def editor(
    session: Session,
    project: ProjectView,
    name: str,
    *,
    against: str = "",
    source: str = "",
    edit: str = "",
    sample: SampleKind = "random",
    size: int = DEFAULT_SAMPLE,
    seed: int = 0,
) -> Editor:
    """The playground for prompt ``name``: the version ``against`` names (a
    label, or ``latest``; by default ``production`` when the prompt has it),
    its content in the editor, or the content of an earlier trial's edited
    run ``edit`` to go on from, and the source runs to take settings from."""
    prompt = get_prompt(session, name)
    labels = labels_of(session, prompt)
    against = against or _default_against(labels)
    if against != LATEST and against not in labels:
        raise NotFoundError(f"prompt {name!r} has no label {against!r}")
    base = resolve(session, f"{name}@{against}")
    latest = resolve(session, name).version.version
    system, template = base.version.system, base.version.template
    cases = ""
    if edit:
        trial = _edit_run(session, edit)
        system = str(trial.target_spec.get("system") or "")
        template = str(trial.target_spec.get("template") or "")
        cases = "\n".join(trial.case_filter.get("cases") or ())
    sources = source_runs(session, project, name)
    chosen = None
    if source:
        run = _source(session, name, source)
        chosen = next((s for s in sources if s.id == run.id), None)
        if chosen is None:
            chosen = _source_row(project, run, session.get_one(Dataset, run.dataset_id))
            sources.append(chosen)
    elif sources:
        # The newest that completed: its outputs are what the edit is weighed against.
        chosen = next((s for s in sources if s.status == "completed"), sources[0])
    return Editor(
        name=name,
        description=prompt.description,
        url=_url(project, name),
        labels=labels,
        latest=latest,
        against=against,
        version=base.version.version,
        base_system=base.version.system,
        base_template=base.version.template,
        system=system,
        template=template,
        sources=sources,
        source=chosen,
        sample=sample,
        size=size,
        seed=seed,
        cases=cases,
    )


# Starting a trial -------------------------------------------------------------


@dataclass(frozen=True)
class Trial:
    """What the editor's form asks for."""

    name: str
    against: str
    version: int  # what ``against`` pointed at when the page was shown
    source: str
    system: str
    template: str
    sample: SampleKind
    size: int
    seed: int
    cases: tuple[str, ...]


def _int(fields: Mapping[str, str], name: str, low: int, high: int, default: int) -> int:
    raw = fields.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise InvalidInputError(f"{name} must be a whole number") from None
    if not low <= value <= high:
        raise InvalidInputError(f"{name} must be from {low} to {high}")
    return value


def _text(fields: Mapping[str, str], name: str) -> str:
    # Browsers send a textarea's line breaks as CRLF; store what was typed.
    return fields.get(name, "").replace("\r\n", "\n")


def parse_trial(name: str, fields: Mapping[str, str]) -> Trial:
    against = fields.get("against", "").strip() or LATEST
    if against != LATEST:
        validate_label(against)
    sample = fields.get("sample", "random")
    if sample not in SAMPLE_KINDS:
        raise InvalidInputError(f"sample is one of {', '.join(SAMPLE_KINDS)}")
    system, template = _text(fields, "system"), _text(fields, "template")
    for field, value in (("system", system), ("template", template)):
        if len(value) > MAX_TEXT:
            raise InvalidInputError(f"{field} is longer than {MAX_TEXT} characters")
    if not template.strip():
        raise InvalidInputError("the template must not be empty")
    placeholders(template)
    listed = tuple(dict.fromkeys(c.strip() for c in _text(fields, "cases").split("\n")))
    listed = tuple(c for c in listed if c)
    if sample == "listed":
        if not listed:
            raise InvalidInputError("list at least one case id, one a line")
        if len(listed) > MAX_SAMPLE:
            raise InvalidInputError(f"a trial runs at most {MAX_SAMPLE} cases")
    return Trial(
        name=name,
        against=against,
        version=_int(fields, "version", 1, 10**9, 0),
        source=fields.get("source", "").strip(),
        system=system,
        template=template,
        sample=sample,
        size=_int(fields, "size", 1, MAX_SAMPLE, DEFAULT_SAMPLE),
        seed=_int(fields, "seed", 0, 2**31 - 1, 0),
        cases=listed if sample == "listed" else (),
    )


def _selected(session: Session, run: Run) -> list[str]:
    """The ids of the cases ``run``'s filter selects, in dataset order."""
    wanted = run.case_filter
    split = wanted.get("split")
    tags = set(wanted.get("tags") or ())
    ids = set(wanted.get("cases") or ())
    query = (
        select(DatasetCase.case_id, DatasetCase.split, DatasetCase.tags)
        .where(DatasetCase.dataset_id == run.dataset_id)
        .order_by(DatasetCase.position)
    )
    return [
        case_id
        for case_id, case_split, case_tags in session.execute(query)
        if (split is None or case_split == split)
        and tags.issubset(case_tags)
        and (not ids or case_id in ids)
    ]


def _imperfect_cases(session: Session, run: Run) -> set[str]:
    """Cases ``run`` got below full marks on some metric, or could not run."""
    names = aggregates.metric_names(run)
    out = set()
    for case_id, status, stored in session.execute(
        select(Result.case_id, Result.status, Result.scores).where(Result.run_id == run.id)
    ):
        if status != "ok" or any(
            (v := aggregates.score_of(status, stored, n)) is not None and v < 1.0 for n in names
        ):
            out.add(case_id)
    return out


def choose_sample(session: Session, source: Run, trial: Trial) -> list[str]:
    """The cases the trial runs, in dataset order."""
    if trial.sample == "listed":
        return list(trial.cases)
    pool = _selected(session, source)
    if trial.sample == "imperfect":
        missed = _imperfect_cases(session, source)
        pool = [c for c in pool if c in missed]
        if not pool:
            raise InvalidInputError(
                "the source run has no case below full marks: draw a random sample instead"
            )
    if not pool:
        raise InvalidInputError("the source run selects no cases")
    if len(pool) <= trial.size:
        return pool
    picked = set(random.Random(trial.seed).sample(pool, trial.size))  # noqa: S311 - a sample, not a secret
    return [c for c in pool if c in picked]


def _label(text: str) -> str:
    return text if len(text) <= 128 else text[:127] + "…"


def trial_configs(session: Session, trial: Trial) -> tuple[RunConfig, RunConfig, int]:
    """The two runs of a trial, the edit's first, and the version the other
    runs. Refuses a trial against a label that moved since the page was shown:
    the edit was made from what it pointed at then."""
    get_prompt(session, trial.name)
    base = resolve(session, f"{trial.name}@{trial.against}")
    if trial.version and base.version.version != trial.version:
        where = "latest" if trial.against == LATEST else f"label {trial.against!r}"
        raise ConflictError(
            f"the {where} of prompt {trial.name!r} is at version {base.version.version} now, "
            f"not {trial.version}; reload the playground to edit from it"
        )
    source = _source(session, trial.name, trial.source)
    dataset = session.get_one(Dataset, source.dataset_id)
    sample = choose_sample(session, source, trial)
    version = base.version.version
    common: dict[str, Any] = {
        "dataset": {"name": dataset.name, "version": dataset.version},
        "scorers": source.scorers,
        "filter": {"cases": sample},
        "options": {**source.options, "samples": 1, "mode": "online", "order": "dataset"},
        "queue": {"priority": PRIORITY},
    }
    target = {k: v for k, v in source.target_spec.items() if k not in ("system", "template")}
    against = f"{trial.name}@{trial.against}" if trial.against != LATEST else trial.name
    try:
        edited = RunConfig.model_validate(
            {
                **common,
                "label": _label(f"{LABEL_PREFIX}{trial.name}: edit of v{version}"),
                "target": {
                    **target,
                    "prompt": None,
                    "system": trial.system,
                    "template": trial.template,
                },
            }
        )
        pinned = RunConfig.model_validate(
            {
                **common,
                "label": _label(f"{LABEL_PREFIX}{trial.name}: {against} (v{version})"),
                "target": {**target, "prompt": f"{trial.name}@{version}"},
            }
        )
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"])
        raise InvalidInputError(f"{where}: {first['msg']}") from None
    return edited, pinned, version


# A trial ------------------------------------------------------------------------


def _edit_run(session: Session, run_id: str) -> Run:
    run = session.get(Run, run_id) if len(run_id) <= 64 else None
    spec = {} if run is None else run.target_spec
    if (
        run is None
        or spec.get("type") != "prompt"
        or spec.get("prompt") is not None
        or run.prompt is not None  # a registry version, resolved: production's side
        or not run.label.startswith(LABEL_PREFIX)
        or not run.case_filter.get("cases")
    ):
        raise NotFoundError(f"run {run_id[:64]!r} is not the edited run of a playground trial")
    return run


def trial_runs(session: Session, name: str, base_id: str, edit_id: str) -> tuple[Run, Run]:
    """The two runs of a trial of prompt ``name``, checked to be one."""
    base = _source(session, name, base_id)
    edit = _edit_run(session, edit_id)
    if (
        not base.label.startswith(LABEL_PREFIX)
        or base.dataset_id != edit.dataset_id
        or base.case_filter.get("cases") != edit.case_filter.get("cases")
    ):
        raise NotFoundError(f"runs {base_id[:64]!r} and {edit_id[:64]!r} are not one trial")
    return base, edit


@dataclass(frozen=True)
class Side:
    id: str
    label: str
    status: str
    done: int
    total: int
    url: str

    @property
    def finished(self) -> bool:
        return self.status not in ACTIVE_RUN_STATUSES


@dataclass(frozen=True)
class Progress:
    base: Side
    edit: Side

    @property
    def finished(self) -> bool:
        return self.base.finished and self.edit.finished

    def json(self) -> dict[str, Any]:
        return {
            side: {"run": s.id, "status": s.status, "done": s.done, "total": s.total}
            for side, s in (("base", self.base), ("edit", self.edit))
        }


def _side(project: ProjectView, run: Run, done: int) -> Side:
    total = run.cases_total or 0
    return Side(
        run.id, run.label, run.status, min(done, total), total, f"{project.url}/runs/{run.id}"
    )


def progress(session: Session, project: ProjectView, base_id: str, edit_id: str) -> Progress:
    """How far each run of a trial has got: its status and results written."""
    done = dict(
        session.execute(
            select(Result.run_id, func.count(Result.id))
            .where(Result.run_id.in_((base_id, edit_id)))
            .group_by(Result.run_id)
        ).all()
    )
    base, edit = session.get_one(Run, base_id), session.get_one(Run, edit_id)
    return Progress(
        _side(project, base, int(done.get(base_id, 0))),
        _side(project, edit, int(done.get(edit_id, 0))),
    )


@dataclass(frozen=True)
class ScorePair:
    metric: str
    base: str
    edit: str
    tone: str  # "better", "worse", "same" or "plain" (one side not scored)


@dataclass(frozen=True)
class TrialCase:
    case_id: str
    input: str
    input_cut: bool
    expected: str
    expected_cut: bool
    base_status: str  # "" while the case has not run
    base_error: str
    base_output: str
    base_cut: bool
    edit_status: str
    edit_error: str
    edit_output: str
    edit_cut: bool
    diff: diffs.TextDiff
    scores: list[ScorePair]


@dataclass(frozen=True)
class MetricPair:
    metric: str
    base: str
    edit: str
    n: int  # cases scored on both sides
    change: str
    tone: str


@dataclass(frozen=True)
class Promoted:
    version: int | None
    created: bool
    moved: str

    @property
    def any(self) -> bool:
        return self.version is not None


@dataclass(frozen=True)
class TrialView:
    name: str
    url: str  # the trial's page
    editor_url: str
    against: str
    version: int
    label_now: int | None  # where ``against`` points now, when it is a label
    progress: Progress
    system_diff: diffs.TextDiff
    template_diff: diffs.TextDiff
    metrics: list[MetricPair]
    cases: list[TrialCase]
    compare_url: str
    events_url: str


def _tone(before: float | None, after: float | None) -> str:
    if before is None or after is None:
        return "plain"
    if after > before + 1e-12:
        return "better"
    if after < before - 1e-12:
        return "worse"
    return "same"


def _fmt(value: float | None) -> str:
    return "" if value is None else f"{value:.3g}"


def trial_view(
    session: Session, project: ProjectView, name: str, base_id: str, edit_id: str, *, against: str
) -> TrialView:
    base, edit = trial_runs(session, name, base_id, edit_id)
    version = int((base.prompt or {})["version"])
    pinned = resolve(session, f"{name}@{version}").version
    label_now = None
    if against != LATEST:
        label_now = labels_of(session, get_prompt(session, name)).get(against)
    names = aggregates.metric_names(edit)
    ids = list(edit.case_filter.get("cases") or ())
    results: dict[str, dict[str, Result]] = {base.id: {}, edit.id: {}}
    for r in session.scalars(
        select(Result).where(Result.run_id.in_((base.id, edit.id)), Result.sample == 0)
    ):
        results[r.run_id][r.case_id] = r
    sources = {
        c.case_id: c
        for c in session.scalars(
            select(DatasetCase).where(
                DatasetCase.dataset_id == edit.dataset_id, DatasetCase.case_id.in_(ids)
            )
        )
    }
    sums: dict[str, list[float]] = {n: [0.0, 0.0, 0.0] for n in names}  # base, edit, n
    cases = []
    for case_id in ids:
        b, e = results[base.id].get(case_id), results[edit.id].get(case_id)
        source = sources.get(case_id)
        given, given_cut = _shown(None if source is None else source.input)
        expected, expected_cut = _shown(None if source is None else source.expected)
        b_out, b_cut = _shown(None if b is None else b.output)
        e_out, e_cut = _shown(None if e is None else e.output)
        pairs = []
        for n in names:
            before = None if b is None else aggregates.score_of(b.status, b.scores, n)
            after = None if e is None else aggregates.score_of(e.status, e.scores, n)
            if before is not None and after is not None:
                sums[n][0] += before
                sums[n][1] += after
                sums[n][2] += 1
            pairs.append(ScorePair(n, _fmt(before), _fmt(after), _tone(before, after)))
        cases.append(
            TrialCase(
                case_id=case_id,
                input=given,
                input_cut=given_cut,
                expected=expected,
                expected_cut=expected_cut,
                base_status="" if b is None else b.status,
                base_error="" if b is None else b.error,
                base_output=b_out,
                base_cut=b_cut,
                edit_status="" if e is None else e.status,
                edit_error="" if e is None else e.error,
                edit_output=e_out,
                edit_cut=e_cut,
                diff=diffs.diff(None if b is None else b.output, None if e is None else e.output),
                scores=pairs,
            )
        )
    metrics = []
    for n in names:
        total_b, total_e, count = sums[n]
        mean_b = total_b / count if count else None
        mean_e = total_e / count if count else None
        change = "" if not count else f"{(total_e - total_b) / count * 100:+.1f} points"
        metrics.append(
            MetricPair(n, _fmt(mean_b), _fmt(mean_e), int(count), change, _tone(mean_b, mean_e))
        )
    url = f"{_url(project, name)}/trials/{base.id}/{edit.id}"
    query = urlencode({"against": against})
    return TrialView(
        name=name,
        url=f"{url}?{query}",
        editor_url=f"{_url(project, name)}?"
        + urlencode({"against": against, "source": base.id, "edit": edit.id, "sample": "listed"}),
        against=against,
        version=version,
        label_now=label_now,
        progress=progress(session, project, base.id, edit.id),
        system_diff=diffs.diff(pinned.system, str(edit.target_spec.get("system") or "")),
        template_diff=diffs.diff(pinned.template, str(edit.target_spec.get("template") or "")),
        metrics=metrics,
        cases=cases,
        compare_url=f"{project.url}/compare?"
        + urlencode({"baseline": base.id, "candidate": edit.id, "show": "all"}),
        events_url=f"{url}/events",
    )


# Promotion ----------------------------------------------------------------------


def promote(
    session: Session, name: str, base_id: str, edit_id: str, *, against: str, move: bool, note: str
) -> Promoted:
    """Push the trial's edit as the prompt's next version and, if ``move``,
    move label ``against`` to it from the version the trial ran against."""
    if len(note) > MAX_NOTE:
        raise InvalidInputError(f"note is longer than {MAX_NOTE} characters")
    if move and against == LATEST:
        raise InvalidInputError("the trial ran against the latest version, not a label")
    base, edit = trial_runs(session, name, base_id, edit_id)
    if edit.status != "completed":
        raise ConflictError("promote an edit once its run has completed and you have seen it")
    version, created = push_version(
        session,
        name,
        system=str(edit.target_spec.get("system") or ""),
        template=str(edit.target_spec.get("template") or ""),
        note=note or f"from playground run {edit.id}",
    )
    moved = ""
    if move:
        expected = int((base.prompt or {})["version"])
        now = labels_of(session, get_prompt(session, name)).get(against)
        if now != version.version:
            move_label(session, name, against, version.version, expected=expected)
        moved = against
    return Promoted(version.version, created, moved)


# The event stream ---------------------------------------------------------------


def _event(kind: str, data: Mapping[str, Any]) -> str:
    return f"event: {kind}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


async def events(
    read: Callable[[], Awaitable[Progress]],
    disconnected: Callable[[], Awaitable[bool]],
    *,
    poll: float = POLL_SECONDS,
    heartbeat: float = HEARTBEAT_SECONDS,
    lasts: float = STREAM_SECONDS,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> AsyncIterator[str]:
    """Server-sent events for a trial: ``progress`` with both runs' counts
    whenever they change, then ``done`` once both have finished. Quiet
    stretches get a comment, and the stream ends after ``lasts`` seconds
    (the browser reconnects) or when the browser goes away."""
    yield f"retry: {RETRY_MS}\n\n"
    start = last_sent = clock()
    previous: dict[str, Any] | None = None
    while True:
        now = await read()
        state = now.json()
        if now.finished:
            yield _event("done", state)
            return
        if state != previous:
            yield _event("progress", state)
            previous, last_sent = state, clock()
        elif clock() - last_sent >= heartbeat:
            yield ": still running\n\n"
            last_sent = clock()
        if clock() - start >= lasts or await disconnected():
            return
        await sleep(poll)


# Pages ----------------------------------------------------------------------------


async def playground_page(request: Request, project: str) -> Response:
    """The prompts in the registry, each a link to its playground."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
    except _Page as stop:
        return stop.response
    svc = _services(request)

    def load() -> list[PromptRow]:
        with using(found.id), svc.sessions() as session:
            return prompt_rows(session, found)

    rows = await asyncio.to_thread(load)
    return render(
        request,
        "playground.html",
        {"project": found, "page": "playground", "prompts": rows},
        viewer=viewer,
    )


async def prompt_page(
    request: Request,
    project: str,
    name: str,
    *,
    against: Annotated[str, Query(max_length=64)] = "",
    source: RunRef = "",
    edit: RunRef = "",
    sample: SampleKind = "random",
    size: Annotated[int, Query(ge=1, le=MAX_SAMPLE)] = DEFAULT_SAMPLE,
    seed: Seed = 0,
) -> Response:
    """A prompt's playground: the editor, the sample and the source run."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
    except _Page as stop:
        return stop.response
    _check_name(name)
    return await _editor_response(
        request,
        viewer,
        found,
        name,
        {
            "against": against,
            "source": source,
            "edit": edit,
            "sample": sample,
            "size": size,
            "seed": seed,
        },
    )


async def _editor_response(
    request: Request,
    viewer: Viewer,
    project: ProjectView,
    name: str,
    choice: Mapping[str, Any],
    *,
    typed: Trial | None = None,
    problem: str = "",
    status_code: int = 200,
) -> Response:
    svc = _services(request)

    def load() -> Editor:
        with using(project.id), svc.sessions() as session:
            return editor(session, project, name, **choice)

    view = await asyncio.to_thread(load)
    if typed is not None:
        # Show what was typed, not what is stored, so nothing is lost to a mistake.
        view = replace(
            view, system=typed.system, template=typed.template, cases="\n".join(typed.cases)
        )
    return render(
        request,
        "playground_prompt.html",
        {
            "project": project,
            "page": "playground",
            "ed": view,
            "kinds": SAMPLE_KINDS,
            "max_sample": MAX_SAMPLE,
            "max_text": MAX_TEXT,
            "can_run": can(project, Permission.RUNS_WRITE),
            "problem": problem,
        },
        viewer=viewer,
        status=status_code,
    )


async def try_action(request: Request, project: str, name: str) -> Response:
    """Start a trial: queue the production run and the edited run, then show them."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
        fields = await read_form(request, viewer)
    except _Page as stop:
        return stop.response
    _check_name(name)
    svc = _services(request)
    trial: Trial | None = None

    def start(trial: Trial) -> tuple[str, str]:
        with using(found.id):
            with svc.sessions() as session:
                edited, pinned, _ = trial_configs(session, trial)
            edit_run = svc.runner.create_run(edited, queued=True)
            try:
                base_run = svc.runner.create_run(pinned, queued=True)
            except BaseException:
                # Never leave half a trial queued.
                with svc.sessions() as session:
                    runqueue.cancel(session, edit_run.id, utcnow())
                    session.commit()
                raise
            return base_run.id, edit_run.id

    try:
        trial = parse_trial(name, fields)
        with changing(request, viewer):
            base_id, edit_id = await asyncio.to_thread(start, trial)
    except EvalkitError as exc:
        choice = {
            "against": "" if trial is None else trial.against,
            "source": "" if trial is None else trial.source,
            "sample": "random" if trial is None else trial.sample,
            "size": DEFAULT_SAMPLE if trial is None else trial.size,
            "seed": 0 if trial is None else trial.seed,
        }
        try:
            return await _editor_response(
                request,
                viewer,
                found,
                name,
                choice,
                typed=trial,
                problem=exc.message,
                status_code=_status_of(exc),
            )
        except EvalkitError:
            return await _editor_response(
                request,
                viewer,
                found,
                name,
                {},
                typed=trial,
                problem=exc.message,
                status_code=_status_of(exc),
            )
    svc.wake()
    query = urlencode({"against": trial.against})
    return see_other(f"{_url(found, name)}/trials/{base_id}/{edit_id}?{query}")


async def trial_page(
    request: Request,
    project: str,
    name: str,
    base: str,
    edit: str,
    *,
    against: Annotated[str, Query(max_length=64)] = LATEST,
    promoted: Count = None,
    created: Annotated[int, Query(ge=0, le=1)] = 0,
    moved: Annotated[str, Query(max_length=64)] = "",
) -> Response:
    """A trial: progress, then both outputs of every case side by side."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
    except _Page as stop:
        return stop.response
    _check_name(name)
    return await _trial_response(
        request,
        viewer,
        found,
        name,
        base=base,
        edit=edit,
        against=against,
        outcome=Promoted(promoted, bool(created), moved),
    )


async def _trial_response(
    request: Request,
    viewer: Viewer,
    project: ProjectView,
    name: str,
    *,
    base: str,
    edit: str,
    against: str,
    outcome: Promoted | None = None,
    problem: str = "",
    status_code: int = 200,
) -> Response:
    svc = _services(request)

    def load() -> TrialView:
        with using(project.id), svc.sessions() as session:
            return trial_view(session, project, name, base, edit, against=against)

    view = await asyncio.to_thread(load)
    return render(
        request,
        "playground_trial.html",
        {
            "project": project,
            "page": "playground",
            "trial": view,
            "can_promote": can(project, Permission.PROMPTS_WRITE),
            "outcome": outcome or Promoted(None, False, ""),
            "problem": problem,
            "max_note": MAX_NOTE,
            "latest": LATEST,
        },
        viewer=viewer,
        status=status_code,
    )


async def promote_action(
    request: Request, project: str, name: str, base: str, edit: str
) -> Response:
    """Push the edit as a new version and, if ticked, move the label to it."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
        fields = await read_form(request, viewer)
    except _Page as stop:
        return stop.response
    _check_name(name)
    svc = _services(request)
    against = fields.get("against", "").strip() or LATEST

    def change() -> Promoted:
        with using(found.id), svc.sessions() as session:
            return promote(
                session,
                name,
                base,
                edit,
                against=against,
                move=fields.get("move") == "1",
                note=fields.get("note", "").strip(),
            )

    try:
        if against != LATEST:
            validate_label(against)
        with changing(request, viewer):
            done = await asyncio.to_thread(change)
    except EvalkitError as exc:
        return await _trial_response(
            request,
            viewer,
            found,
            name,
            base=base,
            edit=edit,
            against=against,
            problem=exc.message,
            status_code=_status_of(exc),
        )
    query = {"against": against, "promoted": done.version, "created": int(done.created)}
    if done.moved:
        query["moved"] = done.moved
    return see_other(f"{_url(found, name)}/trials/{base}/{edit}?" + urlencode(query))


async def events_page(request: Request, project: str, name: str, base: str, edit: str) -> Response:
    """The trial's progress as server-sent events."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
    except _Page as stop:
        return stop.response
    _check_name(name)
    svc = _services(request)

    def check() -> None:
        with using(found.id), svc.sessions() as session:
            trial_runs(session, name, base, edit)

    await asyncio.to_thread(check)

    def read_now() -> Progress:
        with using(found.id), svc.sessions() as session:
            return progress(session, found, base, edit)

    async def read() -> Progress:
        return await asyncio.to_thread(read_now)

    response = StreamingResponse(
        events(read, request.is_disconnected),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )
    return harden(response)


__all__ = [
    "MAX_SAMPLE",
    "Editor",
    "Progress",
    "Promoted",
    "Trial",
    "TrialView",
    "choose_sample",
    "editor",
    "events",
    "events_page",
    "parse_trial",
    "playground_page",
    "progress",
    "promote",
    "promote_action",
    "prompt_page",
    "source_runs",
    "trial_configs",
    "trial_page",
    "trial_runs",
    "trial_view",
    "try_action",
]
