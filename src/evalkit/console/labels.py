"""The console's annotation pages: the project's queues, a queue with its
agreement and items, the labelling workspace, and adjudication.

**The workspace.** ``/queues/<queue>/label`` shows the item the viewer holds
and the queue's labels as buttons, numbered for the keyboard (``1`` to ``9``,
``s`` to skip, ``n`` for the note). Choosing a label records it and claims the
next item in one POST, then redirects back (303), so a reload never labels
twice; without JavaScript the buttons are plain form buttons. Showing the page
claims nothing: the first item is claimed by "Start labelling". The labels
are recorded under the viewer's annotator name (:func:`evalkit.console.annotator_of`),
with the same rules as the API: one label per annotator per item, ``overlap``
annotators per item, claims that lapse after the queue's timeout.

**Changing a label.** After each label the page shows the one just given, with
buttons to change it; that is :func:`evalkit.annotation.submit` again, which
the queue allows until the item is adjudicated.

Every change is audited as the viewer's, made in the console.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Annotated, Any, Final, Literal
from urllib.parse import urlencode

from fastapi import Query, Request, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from evalkit.annotation import (
    STATUSES,
    Agreement,
    Claim,
    QueueSummary,
    TaskInfo,
    adjudicate,
    agreement,
    claim_next,
    claimable,
    get_queue,
    held,
    labelled_by,
    list_queues,
    list_tasks,
    queue_summary,
    skip,
    submit,
)
from evalkit.authz import Permission
from evalkit.console import (
    ProjectView,
    Viewer,
    _Page,
    _services,
    annotator_of,
    can,
    changing,
    open_project,
    read_form,
    render,
    see_other,
    viewer_of,
)
from evalkit.console.runs import MAX_PAGE, _pages, _shown, _status_of, _when
from evalkit.db.models import AnnotationAssignment, AnnotationTask
from evalkit.db.scoped import using
from evalkit.errors import EvalkitError, InvalidInputError, NotFoundError

TASKS_PER_PAGE: Final = 25
# Labels past the ninth have no number key.
KEYED_LABELS: Final = 9
Page = Annotated[int, Query(ge=1, le=MAX_PAGE)]
TaskStatus = Literal["", "open", "agreed", "disputed", "adjudicated"]


def label_text(value: Any) -> str:
    """A label as a person reads it: a string as itself, a number in JSON."""
    return value if isinstance(value, str) else json.dumps(value)


@dataclass(frozen=True)
class LabelChoice:
    index: int
    text: str
    key: str  # "" past the ninth label


def choices(labels: list[Any]) -> list[LabelChoice]:
    return [
        LabelChoice(i, label_text(v), str(i + 1) if i < KEYED_LABELS else "")
        for i, v in enumerate(labels)
    ]


def _chosen(labels: list[Any], given: str) -> Any:
    """The label a form's ``label`` field picks, by its position in the queue."""
    try:
        index = int(given)
    except ValueError:
        raise InvalidInputError("choose one of the queue's labels") from None
    if not 0 <= index < len(labels):
        raise InvalidInputError("choose one of the queue's labels")
    return labels[index]


def _check_ref(queue: str) -> None:
    if len(queue) > 128:
        raise NotFoundError(f"annotation queue {queue[:128]!r} not found")


# The queues list ------------------------------------------------------------------


@dataclass(frozen=True)
class QueueRow:
    summary: QueueSummary
    url: str
    labels: str
    done: int  # items with a final label


def queue_rows(session: Session, project: ProjectView) -> list[QueueRow]:
    return [
        QueueRow(
            q,
            f"{project.url}/queues/{q.name}",
            ", ".join(label_text(v) for v in q.labels),
            q.statuses["agreed"] + q.statuses["adjudicated"],
        )
        for q in reversed(list_queues(session))
    ]


# A queue ------------------------------------------------------------------------------


@dataclass(frozen=True)
class GivenLabel:
    annotator: str
    label: str
    note: str
    when: str


@dataclass(frozen=True)
class TaskRow:
    info: TaskInfo
    input: str
    input_cut: bool
    expected: str
    expected_cut: bool
    output: str
    output_cut: bool
    labels: list[GivenLabel]
    pending: int  # claims held without a label
    skipped: int
    final: str


@dataclass(frozen=True)
class QueueView:
    summary: QueueSummary
    url: str
    agreement: Agreement
    alpha: str
    choices: list[LabelChoice]
    tasks: list[TaskRow]
    status: str
    total: int
    page: int
    pages: int


def _task_row(t: TaskInfo) -> TaskRow:
    given, given_cut = _shown(t.item.get("input"))
    expected, expected_cut = _shown(t.item.get("expected"))
    output, output_cut = _shown(t.item.get("output"))
    labels = [
        GivenLabel(a.annotator, label_text(a.label), a.note, _when(a.submitted_at))
        for a in t.assignments
        if a.submitted_at is not None
    ]
    return TaskRow(
        info=t,
        input=given,
        input_cut=given_cut,
        expected=expected,
        expected_cut=expected_cut,
        output=output,
        output_cut=output_cut,
        labels=labels,
        pending=sum(1 for a in t.assignments if not a.skipped and a.submitted_at is None),
        skipped=sum(1 for a in t.assignments if a.skipped),
        final="" if t.label is None else label_text(t.label),
    )


def queue_view(
    session: Session, project: ProjectView, ref: str, *, status: str, page: int
) -> QueueView:
    summary = queue_summary(session, ref)
    total = summary.statuses[status] if status else summary.tasks
    tasks = list_tasks(
        session,
        summary.name,
        status or None,
        limit=TASKS_PER_PAGE,
        offset=(page - 1) * TASKS_PER_PAGE,
    )
    found = agreement(session, summary.name)
    return QueueView(
        summary=summary,
        url=f"{project.url}/queues/{summary.name}",
        agreement=found,
        alpha="" if found.alpha.alpha is None else f"{found.alpha.alpha:.3f}",
        choices=choices(summary.labels),
        tasks=[_task_row(t) for t in tasks],
        status=status,
        total=total,
        page=page,
        pages=_pages(total, TASKS_PER_PAGE),
    )


# The workspace ------------------------------------------------------------------------


@dataclass(frozen=True)
class LastLabel:
    case_id: str
    label: str
    status: str  # the item's status now
    final: str
    changeable: bool  # not adjudicated yet


@dataclass(frozen=True)
class Workspace:
    summary: QueueSummary
    url: str
    queue_url: str
    annotator: str
    item: Claim | None
    input: str
    input_cut: bool
    expected: str
    expected_cut: bool
    output: str
    output_cut: bool
    has_output: bool
    expires: str
    choices: list[LabelChoice]
    labelled: int  # by this annotator
    waiting: int  # items this annotator could claim now
    last: LastLabel | None


def _last(session: Session, queue_id: str, annotator: str, case_id: str) -> LastLabel | None:
    """The viewer's own label on ``case_id``, read back from the queue: the
    page says what was recorded, never what a link claims."""
    found = session.execute(
        select(AnnotationAssignment.label, AnnotationTask.status, AnnotationTask.label)
        .join(AnnotationTask, AnnotationTask.id == AnnotationAssignment.task_id)
        .where(
            AnnotationAssignment.queue_id == queue_id,
            AnnotationAssignment.annotator == annotator,
            AnnotationAssignment.submitted_at.is_not(None),
            AnnotationTask.case_id == case_id,
        )
    ).first()
    if found is None:
        return None
    given, status, final = found
    return LastLabel(
        case_id=case_id,
        label=label_text(given),
        status=str(status),
        final="" if final is None else label_text(final),
        changeable=status != "adjudicated",
    )


def workspace(
    session: Session, project: ProjectView, ref: str, annotator: str, *, last: str = ""
) -> Workspace:
    summary = queue_summary(session, ref)
    item = held(session, summary.name, annotator)
    shown = item.item if item is not None else {}
    given, given_cut = _shown(shown.get("input"))
    expected, expected_cut = _shown(shown.get("expected"))
    output, output_cut = _shown(shown.get("output"))
    url = f"{project.url}/queues/{summary.name}"
    return Workspace(
        summary=summary,
        url=f"{url}/label",
        queue_url=url,
        annotator=annotator,
        item=item,
        input=given,
        input_cut=given_cut,
        expected=expected,
        expected_cut=expected_cut,
        output=output,
        output_cut=output_cut,
        has_output=summary.run is not None,
        expires="" if item is None else _when(item.expires_at),
        choices=choices(summary.labels),
        labelled=labelled_by(session, summary.name, annotator),
        waiting=0 if item is not None else claimable(session, summary.name, annotator),
        last=_last(session, summary.id, annotator, last) if last else None,
    )


def act(
    session: Session, ref: str, annotator: str, fields: dict[str, str]
) -> tuple[str, Claim | None]:
    """Do what the workspace form asked, then claim the next item. Returns the
    case just labelled ("" for none) and the item now held."""
    action = fields.get("action", "")
    case_id = fields.get("case_id", "")
    q = get_queue(session, ref)
    last = ""
    if action == "submit":
        if not case_id:
            raise InvalidInputError("the form names no item")
        submit(
            session,
            q.name,
            annotator,
            case_id,
            _chosen(list(q.labels), fields.get("label", "")),
            note=fields.get("note", ""),
        )
        last = case_id
    elif action == "skip":
        if not case_id:
            raise InvalidInputError("the form names no item")
        skip(session, q.name, annotator, case_id)
    elif action != "next":
        raise InvalidInputError("the form asks for nothing the workspace does")
    return last, claim_next(session, q.name, annotator)


# Pages ----------------------------------------------------------------------------------


async def queues_page(request: Request, project: str) -> Response:
    """The project's annotation queues, newest first, with their progress."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
    except _Page as stop:
        return stop.response
    svc = _services(request)

    def load() -> list[QueueRow]:
        with using(found.id), svc.sessions() as session:
            return queue_rows(session, found)

    rows = await asyncio.to_thread(load)
    return render(
        request,
        "queues.html",
        {
            "project": found,
            "page": "queues",
            "queues": rows,
            "can_label": can(found, Permission.ANNOTATIONS_WRITE),
        },
        viewer=viewer,
    )


async def queue_page(
    request: Request,
    project: str,
    queue: str,
    *,
    status: TaskStatus = "",
    page: Page = 1,
) -> Response:
    """A queue: its settings, agreement so far, and its items with every
    label, a status at a time; disputed items can be adjudicated here."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
    except _Page as stop:
        return stop.response
    _check_ref(queue)
    return await _queue_response(request, viewer, found, queue, status=status, page=page)


async def _queue_response(
    request: Request,
    viewer: Viewer,
    project: ProjectView,
    queue: str,
    *,
    status: str,
    page: int,
    problem: str = "",
    status_code: int = 200,
) -> Response:
    svc = _services(request)

    def load() -> QueueView:
        with using(project.id), svc.sessions() as session:
            return queue_view(session, project, queue, status=status, page=page)

    view = await asyncio.to_thread(load)
    return render(
        request,
        "queue.html",
        {
            "project": project,
            "page": "queues",
            "queue": view,
            "statuses": STATUSES,
            "can_label": can(project, Permission.ANNOTATIONS_WRITE),
            "problem": problem,
            "query": urlencode({"status": status} if status else {}),
        },
        viewer=viewer,
        status=status_code,
    )


async def label_page(
    request: Request,
    project: str,
    queue: str,
    *,
    last: Annotated[str, Query(max_length=256)] = "",
) -> Response:
    """The labelling workspace: the item the viewer holds, or a button to
    start. Showing it claims nothing."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
    except _Page as stop:
        return stop.response
    _check_ref(queue)
    return await _label_response(request, viewer, found, queue, last=last)


async def _label_response(
    request: Request,
    viewer: Viewer,
    project: ProjectView,
    queue: str,
    *,
    last: str = "",
    problem: str = "",
    status_code: int = 200,
) -> Response:
    svc = _services(request)
    annotator = annotator_of(viewer)

    def load() -> Workspace:
        with using(project.id), svc.sessions() as session:
            return workspace(session, project, queue, annotator, last=last)

    view = await asyncio.to_thread(load)
    return render(
        request,
        "label.html",
        {"project": project, "page": "queues", "work": view, "problem": problem},
        viewer=viewer,
        status=status_code,
    )


async def label_action(request: Request, project: str, queue: str) -> Response:
    """Label, skip or start, then claim the next item and show it (303)."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
        fields = await read_form(request, viewer)
    except _Page as stop:
        return stop.response
    _check_ref(queue)
    svc = _services(request)
    annotator = annotator_of(viewer)

    def change() -> tuple[str, str]:
        with using(found.id), svc.sessions() as session:
            last, _ = act(session, queue, annotator, fields)
            return get_queue(session, queue).name, last

    try:
        with changing(request, viewer):
            name, last = await asyncio.to_thread(change)
    except EvalkitError as exc:
        return await _label_response(
            request, viewer, found, queue, problem=exc.message, status_code=_status_of(exc)
        )
    url = f"{found.url}/queues/{name}/label"
    if last:
        url += "?" + urlencode({"last": last})
    return see_other(url)


async def adjudicate_action(request: Request, project: str, queue: str) -> Response:
    """Give a disputed item its final label, then show the disputed items."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
        fields = await read_form(request, viewer)
    except _Page as stop:
        return stop.response
    _check_ref(queue)
    svc = _services(request)
    adjudicator = annotator_of(viewer)
    status = fields.get("status", "")
    if status not in STATUSES:
        status = ""

    def change() -> str:
        with using(found.id), svc.sessions() as session:
            q = get_queue(session, queue)
            adjudicate(
                session,
                q.name,
                adjudicator,
                fields.get("case_id", ""),
                _chosen(list(q.labels), fields.get("label", "")),
                note=fields.get("note", ""),
            )
            return q.name

    try:
        with changing(request, viewer):
            name = await asyncio.to_thread(change)
    except EvalkitError as exc:
        return await _queue_response(
            request,
            viewer,
            found,
            queue,
            status=status,
            page=1,
            problem=exc.message,
            status_code=_status_of(exc),
        )
    query = urlencode({"status": status} if status else {})
    return see_other(f"{found.url}/queues/{name}" + (f"?{query}" if query else ""))


__all__ = [
    "KEYED_LABELS",
    "TASKS_PER_PAGE",
    "LabelChoice",
    "QueueView",
    "Workspace",
    "act",
    "adjudicate_action",
    "choices",
    "label_action",
    "label_page",
    "label_text",
    "queue_page",
    "queue_rows",
    "queue_view",
    "queues_page",
    "workspace",
]
