"""The console's drift pages: each drift monitor's windows as charts, its
alerts, and links from any window to the spans behind it.

A monitor (``evalkit.drift``, configured in ``EVALKIT_DRIFT_FILE``) records
one row per closed window in ``drift_windows``. The charts read those rows
and nothing else: the window's statistic (an evaluator's mean score, or the
distance of the window's input centroid from the baseline's) and the CUSUM
on the side the monitor watches against its threshold ``h``, so a chart
shows exactly what the detector saw when it raised or resolved an alert.
Points are coloured by the window's status; a skipped window (fewer than
``min_samples``) breaks the line. Every chart has a text alternative and a
table of the same windows beside it, so nothing is only in the picture.

**Investigating.** Each window links to a span search (``evalkit.console.
traces``) over the window's time: for a score monitor the spans the
evaluator scored, with their scores; for an input monitor the spans its
filter selects, written in the filter language, so "Promote these" turns
the inputs that moved into drafts. Score windows are bucketed by when the
score was saved and spans by when they started, so a search over a score
window can miss a span that started just before it.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Final
from urllib.parse import urlencode

from fastapi import Path, Query, Request, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from evalkit.console import ProjectView, _Page, _services, charts, open_project, render, viewer_of
from evalkit.console.runs import MAX_PAGE, _pages, _when
from evalkit.console.traces import filter_quote, moment_value
from evalkit.db.models import Alert, DriftMonitor, DriftWindow, as_utc
from evalkit.db.scoped import using
from evalkit.drift import DriftConfig, InputMonitor, ScoreMonitor
from evalkit.errors import NotFoundError
from evalkit.online import SpanFilter

OVERVIEW_WINDOWS: Final = 48
WINDOWS_PER_PAGE: Final = 96
ALERTS_SHOWN: Final = 20
Page = Annotated[int, Query(ge=1, le=MAX_PAGE)]


def _literal(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    return filter_quote(str(value))


def _any_of(field: str, patterns: tuple[str, ...]) -> str:
    """Exact names, or prefixes ending in ``*``, as one filter clause."""
    parts = [
        f"{field} ^= {filter_quote(p[:-1])}" if p.endswith("*") else f"{field} = {filter_quote(p)}"
        for p in patterns
    ]
    return parts[0] if len(parts) == 1 else "(" + " or ".join(parts) + ")"


def span_filter_text(f: SpanFilter) -> str:
    """An online span filter written in the promotion filter language: the
    spans the monitor samples its inputs from, so a search or a promotion
    picks what it embedded. Attribute values compare as the language
    compares them, which differs from the monitor only for a number given as
    an integer against one stored as a float, or a value stored as a list."""
    parts: list[str] = []
    if f.services:
        parts.append(f"service in [{', '.join(filter_quote(s) for s in f.services)}]")
    if f.names:
        parts.append(_any_of("name", f.names))
    if f.operations:
        parts.append(f"operation in [{', '.join(filter_quote(o) for o in f.operations)}]")
    if f.models:
        # The monitor matches either model; the language's "model" is the
        # response model, else the request model.
        request = _any_of("request_model", f.models)
        response = _any_of("response_model", f.models)
        parts.append(f"({request} or {response})")
    if f.statuses:
        parts.append(f"status in [{', '.join(filter_quote(s) for s in f.statuses)}]")
    for key, want in f.attributes.items():
        parts.append(f"attr[{filter_quote(key)}] = {_literal(want)}")
    if f.require_output:
        parts.append('has output and output != ""')
    # The monitor embeds only spans with input text.
    parts.append('has input and input != ""')
    return " and ".join(parts)


def investigate_filter(monitor: ScoreMonitor | InputMonitor) -> str:
    if isinstance(monitor, ScoreMonitor):
        return f"has score.{monitor.evaluator}"
    return span_filter_text(monitor.filter)


@dataclass(frozen=True)
class WindowRow:
    start: str
    end: str
    n: int
    value: str
    z: str
    cusum: str
    status: str
    baseline: bool
    search_url: str


@dataclass(frozen=True)
class AlertRow:
    id: str
    state: str
    summary: str
    opened: str
    resolved: str
    resolved_by: str
    search_url: str


@dataclass(frozen=True)
class MonitorView:
    name: str
    kind: str
    watches: str
    direction: str
    k: float
    h: float
    status: str
    last_error: str
    next_window: str
    url: str
    value_chart: charts.LineChart | None
    cusum_chart: charts.LineChart | None
    windows: list[WindowRow]  # newest first
    alert: AlertRow | None  # the firing one
    alerts: list[AlertRow]
    statistic: str  # what the value is, in words
    page: int
    pages: int


def _fmt(value: float | None, digits: str = ".3g") -> str:
    return "" if value is None or not math.isfinite(value) else format(value, digits)


def _side(window: DriftWindow, direction: str) -> float:
    if direction == "decrease":
        return window.cusum_lo
    if direction == "increase":
        return window.cusum_hi
    return max(window.cusum_hi, window.cusum_lo)


def _search_url(
    project: ProjectView, expr: str, start: datetime | None, end: datetime | None
) -> str:
    query = {"filter": expr, "since": moment_value(start), "until": moment_value(end)}
    return f"{project.url}/traces?" + urlencode({k: v for k, v in query.items() if v})


def _alert_row(project: ProjectView, alert: Alert, expr: str) -> AlertRow:
    details = alert.details or {}
    start = details.get("window_start")
    end = details.get("window_end")

    def moment(text: object) -> datetime | None:
        if not isinstance(text, str):
            return None
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None

    return AlertRow(
        id=alert.id,
        state=alert.state,
        summary=alert.summary,
        opened=_when(alert.opened_at),
        resolved=_when(alert.resolved_at),
        resolved_by=alert.resolved_by or "",
        search_url=_search_url(project, expr, moment(start), moment(end)),
    )


def monitor_view(
    session: Session,
    project: ProjectView,
    config: DriftConfig,
    monitor: ScoreMonitor | InputMonitor,
    *,
    windows: int = WINDOWS_PER_PAGE,
    page: int = 1,
    alerts: int = ALERTS_SHOWN,
) -> MonitorView:
    """One monitor's state, one page of its windows (newest page first, drawn
    oldest to newest), its firing alert and its latest alerts."""
    row = session.get(DriftMonitor, (project.id, monitor.name))
    total = int(
        session.scalar(
            select(func.count()).select_from(DriftWindow).where(DriftWindow.monitor == monitor.name)
        )
        or 0
    )
    recent = list(
        session.scalars(
            select(DriftWindow)
            .where(DriftWindow.monitor == monitor.name)
            .order_by(DriftWindow.start.desc())
            .offset((page - 1) * windows)
            .limit(windows)
        )
    )
    shown = list(reversed(recent))
    direction = monitor.direction if isinstance(monitor, ScoreMonitor) else "increase"
    expr = investigate_filter(monitor)
    statistic = (
        f"mean {monitor.evaluator} score"
        if isinstance(monitor, ScoreMonitor)
        else "distance of the inputs' centroid from the baseline's"
    )
    rows = [
        WindowRow(
            start=_when(w.start),
            end=_when(w.end),
            n=w.n,
            value=_fmt(w.value, ".4g"),
            z=_fmt(w.z, ".2f"),
            cusum=_fmt(_side(w, direction), ".2f"),
            status=w.status,
            baseline=w.baseline,
            search_url=_search_url(project, expr, as_utc(w.start), as_utc(w.end)),
        )
        for w in recent
    ]
    value_chart = cusum_chart = None
    if shown:
        labels = [as_utc(w.start).strftime("%m-%d %H:%M") for w in shown]
        titles = [
            f"{_when(w.start)}: {w.status}, n={w.n}"
            + (f", value {_fmt(w.value, '.4g')}" if w.value is not None else "")
            + (f", z {_fmt(w.z, '.2f')}" if w.z is not None else "")
            for w in shown
        ]
        tones = [w.status for w in shown]
        alarms = sum(w.status == "alarm" for w in shown)
        span_text = f"{len(shown)} windows from {_when(shown[0].start)} to {_when(shown[-1].start)}"
        latest = next((w for w in reversed(shown) if w.value is not None), None)
        rules: list[tuple[float, str, str]] = []
        base = [(w.value, w.n) for w in shown if w.baseline and w.value is not None]
        if isinstance(monitor, ScoreMonitor) and base:
            weight = sum(n for _, n in base) or 1
            mean = sum(float(v) * n for v, n in base) / weight
            rules.append((mean, "baseline", f"baseline windows' mean {mean:.3g}"))
        value_chart = charts.line_chart(
            [w.value for w in shown],
            tones=tones,
            titles=titles,
            x_labels=labels,
            rules=rules,
            label=(
                f"{statistic.capitalize()} over {span_text}; "
                + (f"latest {_fmt(latest.value, '.4g')}; " if latest is not None else "")
                + f"{alarms} in alarm."
            ),
        )
        sides = [_side(w, direction) for w in shown]
        cusum_chart = charts.line_chart(
            [
                None if w.status in ("skipped", "learning") else s
                for w, s in zip(shown, sides, strict=True)
            ],
            tones=tones,
            titles=[f"{t}, CUSUM {s:.2f}" for t, s in zip(titles, sides, strict=True)],
            x_labels=labels,
            rules=[(monitor.h, "threshold", f"threshold h = {monitor.h:g}")],
            low=0.0,
            high=max([monitor.h * 1.25, *sides]),
            label=(
                f"CUSUM watching {direction}s over {span_text}, against the threshold "
                f"{monitor.h:g}; it passed the threshold in {alarms} windows."
            ),
        )
    firing = session.scalar(
        select(Alert).where(Alert.monitor == monitor.name, Alert.state == "firing")
    )
    latest_alerts = list(
        session.scalars(
            select(Alert)
            .where(Alert.monitor == monitor.name)
            .order_by(Alert.opened_at.desc(), Alert.id.desc())
            .limit(alerts)
        )
    )
    return MonitorView(
        name=monitor.name,
        kind=monitor.kind,
        watches=monitor.evaluator if isinstance(monitor, ScoreMonitor) else monitor.model,
        direction=direction,
        k=monitor.k,
        h=monitor.h,
        status=row.status if row else "new",
        last_error=row.last_error if row else "",
        next_window=_when(row.next_start) if row else "",
        url=f"{project.url}/drift/{monitor.name}",
        value_chart=value_chart,
        cusum_chart=cusum_chart,
        windows=rows,
        alert=None if firing is None else _alert_row(project, firing, expr),
        alerts=[_alert_row(project, a, expr) for a in latest_alerts],
        statistic=statistic,
        page=page,
        pages=_pages(total, windows),
    )


def overview(session: Session, project: ProjectView, config: DriftConfig) -> list[MonitorView]:
    """Every configured monitor with its latest windows."""
    return [
        monitor_view(session, project, config, m, windows=OVERVIEW_WINDOWS, alerts=0)
        for m in config.monitors
    ]


# Pages --------------------------------------------------------------------------------


async def drift_page(request: Request, project: str) -> Response:
    """Every drift monitor: its status, firing alert and latest windows."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
    except _Page as stop:
        return stop.response
    svc = _services(request)
    config = svc.settings.drift

    def load() -> list[MonitorView]:
        with using(found.id), svc.sessions() as session:
            return overview(session, found, config)

    monitors = await asyncio.to_thread(load)
    return render(
        request,
        "drift.html",
        {"project": found, "page": "drift", "monitors": monitors},
        viewer=viewer,
    )


async def monitor_page(
    request: Request,
    project: str,
    monitor: Annotated[str, Path(max_length=64)],
    *,
    page: Page = 1,
) -> Response:
    """One monitor: its windows as charts and a table, and its alerts."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
    except _Page as stop:
        return stop.response
    svc = _services(request)
    config = svc.settings.drift
    try:
        chosen = config.monitor(monitor)
    except KeyError:
        raise NotFoundError(f"there is no drift monitor {monitor[:64]!r}") from None

    def load() -> MonitorView:
        with using(found.id), svc.sessions() as session:
            return monitor_view(session, found, config, chosen, page=page)

    view = await asyncio.to_thread(load)
    return render(
        request,
        "drift_monitor.html",
        {"project": found, "page": "drift", "m": view},
        viewer=viewer,
    )


__all__ = [
    "MonitorView",
    "drift_page",
    "investigate_filter",
    "monitor_page",
    "monitor_view",
    "overview",
    "span_filter_text",
]
