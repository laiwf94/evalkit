"""The console's trace pages: trace search, a trace's span tree, and promoting
spans into dataset drafts.

**Search** has two modes. Without a filter it lists traces from the per-trace
summaries in ``traces`` (one row per trace and day, grouped by trace id),
narrowed in SQL by service, an id prefix or part of the root span's name,
errors only, and a time window that prunes day partitions. With a filter it
searches spans in the filter language of ``evalkit promote``
(``evalkit.promote``), newest first, through the same scan a promotion uses,
so the spans a search finds are exactly the spans "Promote these" would
promote. A filter search reads at most :data:`FILTER_SCAN` spans and says so
when it stops there.

**A trace** is drawn as a tree of its spans, each under its parent, with a
waterfall bar of where it sits in the trace's time (``charts.span_bar``). The
tree is a nested list, so it reads in order without JavaScript and a screen
reader hears the nesting. A span whose parent was not stored (sampled out, or
still in flight) is shown at the top level and marked; parent links that form
a cycle cannot hide a span, because every span not reached from a root
becomes one. Nesting deeper than :data:`MAX_DEPTH` is drawn at that depth,
and a trace is drawn up to :data:`MAX_TREE_SPANS` spans. Choosing a span
shows what was stored for it: input, output, messages, attributes, events,
what redaction replaced, and every online evaluator's verdict.

**Promotion** previews with :func:`evalkit.promote.preview`, which writes
nothing, and stores with :func:`evalkit.promote.promote`, then sends the
browser to the drafts' review page (``evalkit.console.drafts``): the same
code, limits and redaction as ``POST /v1/promotions``, audited as the
viewer's.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, Final
from urllib.parse import urlencode

from fastapi import Path, Query, Request, Response
from pydantic import ValidationError
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from evalkit.authz import Permission
from evalkit.console import (
    ProjectView,
    Viewer,
    _Page,
    _services,
    can,
    changing,
    charts,
    open_project,
    read_form,
    render,
    see_other,
    viewer_of,
)
from evalkit.console.runs import MAX_PAGE, _shown, _status_of, _when
from evalkit.db.models import OnlineScore, Trace, TraceSpan
from evalkit.db.scoped import using
from evalkit.errors import EvalkitError, InvalidInputError, NotFoundError
from evalkit.promote import (
    MAX_FILTER_CHARS,
    PromoteSpec,
    PromotionPlan,
    evaluate,
    parse_filter,
    preview,
    promote,
    scan_spans,
    span_record,
    span_scores,
)
from evalkit.redaction import Redactor
from evalkit.traces import day_of

TRACES_PER_PAGE: Final = 50
SPANS_PER_PAGE: Final = 50
# The most spans one filter search reads, over all its pages.
FILTER_SCAN: Final = 20_000
MAX_TREE_SPANS: Final = 2_000
MAX_DEPTH: Final = 48
# Drafts a promotion preview lists; the counts cover every draft.
PREVIEW_SHOWN: Final = 50
# Drafts made at most by one promotion from the console (the API allows more).
DEFAULT_LIMIT: Final = 50
INPUT_PREVIEW: Final = 160
TRACE_ID: Final = re.compile(r"[0-9a-f]{32}")
SPAN_ID: Final = re.compile(r"[0-9a-f]{16}")
_EPOCH: Final = datetime(1970, 1, 1, tzinfo=UTC)
Page = Annotated[int, Query(ge=1, le=MAX_PAGE)]
Text = Annotated[str, Query(max_length=256)]
Moment = Annotated[str, Query(max_length=40)]


def parse_moment(text: str, name: str) -> datetime | None:
    """A time from a form: ISO 8601, or what a ``datetime-local`` input
    sends (``2026-12-14T10:00``). A time without a zone is UTC."""
    text = text.strip()
    if not text:
        return None
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        raise InvalidInputError(f"{name}: {text!r} is not a time like 2026-12-14T10:00") from None
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)


def moment_value(moment: datetime | None) -> str:
    """A time as a ``datetime-local`` input shows it, in UTC."""
    return "" if moment is None else moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M")


def _ns(moment: datetime) -> int:
    return (moment - _EPOCH) // timedelta(microseconds=1) * 1000


def _at(ns: int) -> str:
    return datetime.fromtimestamp(ns / 1e9, UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _snippet(text: str | None) -> str:
    if not text:
        return ""
    flat = " ".join(text.split())
    return flat if len(flat) <= INPUT_PREVIEW else flat[: INPUT_PREVIEW - 1] + "…"


# Search ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Window:
    since: datetime | None
    until: datetime | None

    @classmethod
    def parse(cls, since: str, until: str) -> Window:
        window = cls(parse_moment(since, "from"), parse_moment(until, "to"))
        if window.since and window.until and window.until <= window.since:
            raise InvalidInputError("the end of the time window must be after its start")
        return window


@dataclass(frozen=True)
class TraceRow:
    trace_id: str
    service: str
    root_name: str
    started: str
    duration: str
    spans: int
    errors: int
    input_tokens: int
    output_tokens: int
    url: str


@dataclass(frozen=True)
class SpanRow:
    trace_id: str
    span_id: str
    name: str
    service: str
    status: str
    model: str
    started: str
    duration: str
    scores: list[tuple[str, float]]
    input: str
    url: str


@dataclass(frozen=True)
class SearchResult:
    traces: list[TraceRow]
    spans: list[SpanRow]
    page: int
    has_more: bool
    scanned: int  # spans read by a filter search
    scan_limited: bool
    services: list[str]


def _services_of(session: Session) -> list[str]:
    return sorted(s for s in session.scalars(select(Trace.service).distinct().limit(200)) if s)


def search_traces(
    session: Session,
    project: ProjectView,
    *,
    service: str = "",
    q: str = "",
    errors: bool = False,
    window: Window | None = None,
    page: int = 1,
) -> SearchResult:
    """One page of traces, newest first, from the per-trace summaries."""
    window = window or Window(None, None)
    where = []
    if window.since is not None:
        start = _ns(window.since)
        where += [Trace.day >= day_of(start), Trace.end_ns >= start]
    if window.until is not None:
        end = _ns(window.until)
        where += [Trace.day <= day_of(end), Trace.start_ns < end]
    if service:
        where.append(Trace.service == service)
    if q:
        named = Trace.root_name.contains(q, autoescape=True)
        where.append(or_(Trace.trace_id.startswith(q.lower(), autoescape=True), named))
    started = func.min(Trace.start_ns).label("started")
    query = (
        select(
            Trace.trace_id,
            started,
            func.max(Trace.end_ns),
            func.sum(Trace.span_count),
            func.sum(Trace.error_count),
            func.sum(Trace.input_tokens),
            func.sum(Trace.output_tokens),
            func.max(Trace.root_name),
            func.min(Trace.service),
        )
        .where(*where)
        .group_by(Trace.trace_id)
    )
    if errors:
        query = query.having(func.sum(Trace.error_count) > 0)
    rows = session.execute(
        query.order_by(started.desc(), Trace.trace_id.desc())
        .offset((page - 1) * TRACES_PER_PAGE)
        .limit(TRACES_PER_PAGE + 1)
    ).all()
    traces = [
        TraceRow(
            trace_id=trace_id,
            service=svc or "",
            root_name=root or "",
            started=_at(int(begin)),
            duration=charts.duration((int(end) - int(begin)) / 1e6),
            spans=int(spans or 0),
            errors=int(errs or 0),
            input_tokens=int(tin or 0),
            output_tokens=int(tout or 0),
            url=f"{project.url}/traces/{trace_id}",
        )
        for trace_id, begin, end, spans, errs, tin, tout, root, svc in rows[:TRACES_PER_PAGE]
    ]
    return SearchResult(
        traces, [], page, len(rows) > TRACES_PER_PAGE, 0, False, _services_of(session)
    )


def search_spans(
    session: Session,
    project: ProjectView,
    text: str,
    *,
    window: Window | None = None,
    page: int = 1,
) -> SearchResult:
    """One page of the spans a filter selects, newest first. A page is found
    by counting matches from the newest, inside :data:`FILTER_SCAN` spans."""
    expr = parse_filter(text)
    window = window or Window(None, None)
    skip = (page - 1) * SPANS_PER_PAGE
    matched: list[tuple[TraceSpan, Mapping[str, float]]] = []
    seen = scanned = 0
    limited = has_more = False
    stream = scan_spans(session, expr, since=window.since, until=window.until)
    for span, scores in stream:
        if scanned >= FILTER_SCAN:
            limited = True
            break
        scanned += 1
        if not evaluate(expr, span_record(span, scores)):
            continue
        seen += 1
        if seen <= skip:
            continue
        if len(matched) == SPANS_PER_PAGE:
            has_more = True
            break
        matched.append((span, scores))
    stream.close()
    every = span_scores(session, None, [s for s, _ in matched])
    spans = [
        SpanRow(
            trace_id=s.trace_id,
            span_id=s.span_id,
            name=s.name,
            service=s.service,
            status=s.status,
            model=s.response_model or s.request_model or "",
            started=_at(s.start_ns),
            duration=charts.duration((s.end_ns - s.start_ns) / 1e6),
            scores=sorted(every.get((s.trace_id, s.span_id), {}).items()),
            input=_snippet(s.input_text),
            url=f"{project.url}/traces/{s.trace_id}?span={s.span_id}#span",
        )
        for s, _ in matched
    ]
    return SearchResult([], spans, page, has_more, scanned, limited, _services_of(session))


# One trace ----------------------------------------------------------------------------


@dataclass
class SpanNode:
    span_id: str
    name: str
    service: str
    kind: str
    status: str
    model: str
    tokens: str
    duration: str
    bar: charts.SpanBar
    url: str
    orphan: bool  # its parent was not stored
    selected: bool
    children: list[SpanNode] = field(default_factory=list)


@dataclass(frozen=True)
class Shown:
    text: str
    cut: bool


def _show(value: Any) -> Shown:
    text, cut = _shown(value if value not in ({}, []) else None)
    return Shown(text, cut)


@dataclass(frozen=True)
class ScoreRow:
    evaluator: str
    state: str
    value: str
    detail: str
    scored: str


@dataclass(frozen=True)
class SpanDetail:
    span_id: str
    parent_span_id: str
    name: str
    service: str
    scope: str
    kind: str
    status: str
    status_message: str
    operation: str
    provider: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    finish_reasons: str
    started: str
    duration: str
    input: Shown
    output: Shown
    messages: Shown
    attributes: Shown
    resource: Shown
    events: Shown
    links: Shown
    redactions: list[tuple[str, Any]]
    scores: list[ScoreRow]
    promote_url: str


@dataclass(frozen=True)
class TraceView:
    trace_id: str
    url: str
    service: str
    root_name: str
    started: str
    duration: str
    span_count: int  # stored, all of them
    shown: int  # drawn in the tree
    errors: int
    input_tokens: int
    output_tokens: int
    roots: list[SpanNode]
    detail: SpanDetail | None
    filter_url: str  # a span search for this trace
    promote_url: str


def _tokens(span: TraceSpan) -> str:
    if span.input_tokens is None and span.output_tokens is None:
        return ""
    return f"{span.input_tokens or 0} in · {span.output_tokens or 0} out"


def build_tree(
    spans: list[TraceSpan], base_url: str, selected: str | None, start: int, end: int
) -> list[SpanNode]:
    """The spans as a forest in start order: each under its parent; spans
    whose parent is missing, and any not reachable from a root (a cycle of
    parent links), at the top. Iterative, so a deep trace cannot exhaust the
    stack, and flattened below :data:`MAX_DEPTH`."""
    by_id = {s.span_id: s for s in spans}
    children: dict[str, list[TraceSpan]] = {}
    roots: list[TraceSpan] = []
    for s in spans:  # already in start order
        parent = s.parent_span_id
        if parent and parent in by_id and parent != s.span_id:
            children.setdefault(parent, []).append(s)
        else:
            roots.append(s)

    def node(s: TraceSpan) -> SpanNode:
        return SpanNode(
            span_id=s.span_id,
            name=s.name,
            service=s.service,
            kind=s.kind,
            status=s.status,
            model=s.response_model or s.request_model or "",
            tokens=_tokens(s),
            duration=charts.duration((s.end_ns - s.start_ns) / 1e6),
            bar=charts.span_bar(s.start_ns, s.end_ns, start, end, error=s.status == "error"),
            url=f"{base_url}?span={s.span_id}#span",
            orphan=bool(s.parent_span_id) and s.parent_span_id not in by_id,
            selected=s.span_id == selected,
        )

    forest: list[SpanNode] = []
    visited: set[str] = set()

    def grow(top: TraceSpan) -> None:
        visited.add(top.span_id)
        root = node(top)
        forest.append(root)
        # (span, the node its children go under, the depth they are drawn at)
        stack: list[tuple[TraceSpan, SpanNode, int]] = [(top, root, 1)]
        while stack:
            span, holder, depth = stack.pop()
            pending = []
            for kid in children.get(span.span_id, ()):
                if kid.span_id in visited:
                    continue
                visited.add(kid.span_id)
                child = node(kid)
                holder.children.append(child)
                if depth < MAX_DEPTH:
                    pending.append((kid, child, depth + 1))
                else:
                    # At the cap a span's children join it, at the same depth.
                    pending.append((kid, holder, depth))
            stack.extend(reversed(pending))

    for top in roots:
        grow(top)
    for s in spans:
        if s.span_id not in visited:
            grow(s)
    return forest


def _flat(roots: list[SpanNode]) -> int:
    count, stack = 0, list(roots)
    while stack:
        n = stack.pop()
        count += 1
        stack.extend(n.children)
    return count


def filter_quote(text: str) -> str:
    """``text`` as a string literal of the filter language."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _promote_url(project: ProjectView, expr: str) -> str:
    return f"{project.url}/promote?" + urlencode({"filter": expr})


def _detail(session: Session, project: ProjectView, span: TraceSpan) -> SpanDetail:
    rows = session.execute(
        select(
            OnlineScore.evaluator,
            OnlineScore.state,
            OnlineScore.value,
            OnlineScore.detail,
            OnlineScore.scored_at,
        )
        .where(
            OnlineScore.day == span.day,
            OnlineScore.trace_id == span.trace_id,
            OnlineScore.span_id == span.span_id,
        )
        .order_by(OnlineScore.evaluator)
    ).all()
    scores = [
        ScoreRow(
            evaluator,
            state,
            "" if value is None else f"{value:.3g}",
            detail or "",
            _when(scored),
        )
        for evaluator, state, value, detail, scored in rows
    ]
    expr = f"trace_id = {filter_quote(span.trace_id)} and span_id = {filter_quote(span.span_id)}"
    return SpanDetail(
        span_id=span.span_id,
        parent_span_id=span.parent_span_id or "",
        name=span.name,
        service=span.service,
        scope=span.scope,
        kind=span.kind,
        status=span.status,
        status_message=span.status_message,
        operation=span.operation or "",
        provider=span.provider or "",
        model=span.response_model or span.request_model or "",
        input_tokens=span.input_tokens,
        output_tokens=span.output_tokens,
        finish_reasons=", ".join(str(r) for r in span.finish_reasons or []),
        started=_at(span.start_ns),
        duration=charts.duration((span.end_ns - span.start_ns) / 1e6),
        input=_show(span.input_text),
        output=_show(span.output_text),
        messages=_show(span.messages),
        attributes=_show(span.attributes),
        resource=_show(span.resource),
        events=_show(span.events),
        links=_show(span.links),
        redactions=sorted((span.redactions or {}).items()),
        scores=scores,
        promote_url=_promote_url(project, expr),
    )


def trace_view(
    session: Session, project: ProjectView, trace_id: str, *, selected: str | None = None
) -> TraceView:
    """A trace's spans as a tree, and the chosen span in full."""
    summary = session.execute(
        select(
            func.min(Trace.start_ns),
            func.max(Trace.end_ns),
            func.sum(Trace.span_count),
            func.sum(Trace.error_count),
            func.sum(Trace.input_tokens),
            func.sum(Trace.output_tokens),
            func.max(Trace.root_name),
            func.min(Trace.service),
        ).where(Trace.trace_id == trace_id)
    ).one()
    begin, finish, count, errors, tin, tout, root_name, service = summary
    if begin is None:
        raise NotFoundError(f"trace {trace_id} not found")
    spans = list(
        session.scalars(
            select(TraceSpan)
            .where(TraceSpan.trace_id == trace_id)
            .order_by(TraceSpan.start_ns, TraceSpan.span_id)
            .limit(MAX_TREE_SPANS)
        )
    )
    url = f"{project.url}/traces/{trace_id}"
    roots = build_tree(spans, url, selected, int(begin), int(finish))
    chosen = None
    if selected is not None:
        # Looked up on its own, so a span past the drawn part can be opened.
        chosen = session.scalars(
            select(TraceSpan).where(TraceSpan.trace_id == trace_id, TraceSpan.span_id == selected)
        ).first()
        if chosen is None:
            raise NotFoundError(f"span {selected} is not stored in trace {trace_id}")
    expr = f"trace_id = {filter_quote(trace_id)}"
    return TraceView(
        trace_id=trace_id,
        url=url,
        service=service or "",
        root_name=root_name or "",
        started=_at(int(begin)),
        duration=charts.duration((int(finish) - int(begin)) / 1e6),
        span_count=int(count or 0),
        shown=_flat(roots),
        errors=int(errors or 0),
        input_tokens=int(tin or 0),
        output_tokens=int(tout or 0),
        roots=roots,
        detail=None if chosen is None else _detail(session, project, chosen),
        filter_url=f"{project.url}/traces?" + urlencode({"filter": expr}),
        promote_url=_promote_url(project, expr),
    )


# Promotion ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PromoteForm:
    """The promotion form as typed, so a page can show it again."""

    dataset: str = ""
    filter: str = ""
    since: str = ""
    until: str = ""
    limit: str = str(DEFAULT_LIMIT)
    tags: str = "production"
    split: str = ""
    input_key: str = ""

    @classmethod
    def of(cls, fields: Mapping[str, str]) -> PromoteForm:
        names = cls.__dataclass_fields__
        return cls(**{k: str(v)[:MAX_FILTER_CHARS] for k, v in fields.items() if k in names})

    def fields(self) -> dict[str, str]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    def spec(self) -> PromoteSpec:
        """The promotion this form asks for, or InvalidInputError saying why not."""
        if not self.dataset.strip():
            raise InvalidInputError("name the dataset the drafts are for")
        if not self.filter.strip():
            raise InvalidInputError("give a filter that selects the spans to promote")
        try:
            limit = int(self.limit or DEFAULT_LIMIT)
        except ValueError:
            raise InvalidInputError(f"limit: {self.limit!r} is not a whole number") from None
        tags = [t.strip() for t in self.tags.split(",") if t.strip()]
        body: dict[str, Any] = {
            "dataset": self.dataset.strip(),
            "filter": self.filter,
            "since": parse_moment(self.since, "from"),
            "until": parse_moment(self.until, "to"),
            "limit": limit,
            "tags": tags,
            "split": self.split.strip() or None,
            "input_key": self.input_key.strip() or None,
        }
        try:
            return PromoteSpec.model_validate(body)
        except ValidationError as exc:
            problem = exc.errors()[0]
            where = ".".join(str(p) for p in problem["loc"]) or "form"
            message = str(problem["msg"]).removeprefix("Value error, ")
            raise InvalidInputError(f"{where}: {message}") from None


@dataclass(frozen=True)
class PreviewRow:
    id: str
    status: str
    source: str
    trace_url: str
    input: str
    duplicate_of: str
    redactions: list[tuple[str, int]]


@dataclass(frozen=True)
class PreviewView:
    plan: PromotionPlan
    rows: list[PreviewRow]

    @property
    def redactions(self) -> list[tuple[str, int]]:
        return sorted(self.plan.redactions.items())


def preview_view(plan: PromotionPlan, project: ProjectView) -> PreviewView:
    rows = []
    for d in plan.drafts[:PREVIEW_SHOWN]:
        trace = str(d.case.get("metadata", {}).get("trace_id", ""))
        span = str(d.case.get("metadata", {}).get("span_id", ""))
        value = d.case.get("input")
        text, _ = _shown(value)
        rows.append(
            PreviewRow(
                id=d.id,
                status=d.status,
                source=d.source,
                trace_url=f"{project.url}/traces/{trace}?span={span}#span" if trace else "",
                input=_snippet(text),
                duplicate_of=d.duplicate_of or "",
                redactions=sorted(d.redactions.items()),
            )
        )
    return PreviewView(plan, rows)


# Pages ---------------------------------------------------------------------------------


async def traces_page(
    request: Request,
    project: str,
    *,
    filter: Annotated[str, Query(max_length=MAX_FILTER_CHARS)] = "",
    service: Text = "",
    q: Text = "",
    errors: bool = False,
    since: Moment = "",
    until: Moment = "",
    page: Page = 1,
) -> Response:
    """Trace search: traces by service, id or root name, errors and time; or
    spans by a filter, with the link to promote them."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
    except _Page as stop:
        return stop.response
    svc = _services(request)
    window = Window.parse(since, until)
    text = filter.strip()

    def load() -> SearchResult:
        with using(found.id), svc.sessions() as session:
            if text:
                return search_spans(session, found, text, window=window, page=page)
            return search_traces(
                session,
                found,
                service=service,
                q=q.strip(),
                errors=errors,
                window=window,
                page=page,
            )

    result = await asyncio.to_thread(load)
    form = {
        "filter": filter,
        "service": service,
        "q": q,
        "errors": "true" if errors else "",
        "since": moment_value(window.since),
        "until": moment_value(window.until),
    }
    promote_query = ""
    if text and can(found, Permission.GENERATIONS_REVIEW):
        promote_query = urlencode({"filter": text, "since": form["since"], "until": form["until"]})
    return render(
        request,
        "traces.html",
        {
            "project": found,
            "page": "traces",
            "result": result,
            "form": form,
            "query": {k: v for k, v in form.items() if v},
            "filter_scan": FILTER_SCAN,
            "promote_query": promote_query,
        },
        viewer=viewer,
    )


async def trace_page(
    request: Request,
    project: str,
    trace_id: Annotated[str, Path(max_length=64)],
    *,
    span: Annotated[str, Query(max_length=64)] = "",
) -> Response:
    """A trace's span tree, and the chosen span's stored content and scores."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
    except _Page as stop:
        return stop.response
    trace_id = trace_id.lower()
    if not TRACE_ID.fullmatch(trace_id):
        raise NotFoundError(f"trace {trace_id[:64]!r} not found")
    chosen = span.lower() or None
    if chosen is not None and not SPAN_ID.fullmatch(chosen):
        raise NotFoundError(f"span {chosen[:64]!r} not found")
    svc = _services(request)

    def load() -> TraceView:
        with using(found.id), svc.sessions() as session:
            return trace_view(session, found, trace_id, selected=chosen)

    view = await asyncio.to_thread(load)
    return render(
        request,
        "trace.html",
        {
            "project": found,
            "page": "traces",
            "trace": view,
            "can_promote": can(found, Permission.GENERATIONS_REVIEW),
            "max_tree": MAX_TREE_SPANS,
        },
        viewer=viewer,
    )


async def _promote_response(
    request: Request,
    viewer: Viewer,
    project: ProjectView,
    form: PromoteForm,
    *,
    want_preview: bool,
    problem: str = "",
    status_code: int = 200,
) -> Response:
    svc = _services(request)
    shown: PreviewView | None = None
    if want_preview and not problem:
        try:
            spec = form.spec()
            redactor = Redactor(svc.settings.redaction)

            def load() -> PromotionPlan:
                with using(project.id), svc.sessions() as session:
                    return preview(session, spec, redactor)

            shown = preview_view(await asyncio.to_thread(load), project)
        except EvalkitError as exc:
            problem, status_code = exc.message, _status_of(exc)
    return render(
        request,
        "promote.html",
        {
            "project": project,
            "page": "traces",
            "form": form,
            "preview": shown,
            "problem": problem,
            "max_filter": MAX_FILTER_CHARS,
            "shown_at_most": PREVIEW_SHOWN,
        },
        viewer=viewer,
        status=status_code,
    )


async def promote_page(request: Request, project: str) -> Response:
    """The promotion form; with ``preview`` set, the drafts it would make."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
    except _Page as stop:
        return stop.response
    params = request.query_params
    form = PromoteForm.of({k: params[k] for k in params})
    return await _promote_response(
        request, viewer, found, form, want_preview=params.get("preview") == "1"
    )


async def promote_action(request: Request, project: str) -> Response:
    """Store the promotion's drafts and open them for review."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
        fields = await read_form(request, viewer)
    except _Page as stop:
        return stop.response
    form = PromoteForm.of(fields)
    svc = _services(request)
    try:
        spec = form.spec()
    except EvalkitError as exc:
        return await _promote_response(
            request, viewer, found, form, want_preview=False, problem=exc.message, status_code=400
        )
    redactor = Redactor(svc.settings.redaction)

    def store() -> str | None:
        with using(found.id), svc.sessions() as session:
            return promote(session, spec, redactor).generation

    try:
        with changing(request, viewer):
            generation = await asyncio.to_thread(store)
    except EvalkitError as exc:
        return await _promote_response(
            request,
            viewer,
            found,
            form,
            want_preview=False,
            problem=exc.message,
            status_code=_status_of(exc),
        )
    if generation is None:
        return await _promote_response(
            request,
            viewer,
            found,
            form,
            want_preview=True,
            problem="",
            status_code=200,
        )
    return see_other(f"{found.url}/generations/{generation}?status=pending")


__all__ = [
    "FILTER_SCAN",
    "MAX_DEPTH",
    "MAX_TREE_SPANS",
    "PromoteForm",
    "SearchResult",
    "TraceView",
    "build_tree",
    "filter_quote",
    "parse_moment",
    "promote_action",
    "promote_page",
    "search_spans",
    "search_traces",
    "trace_page",
    "trace_view",
    "traces_page",
]
