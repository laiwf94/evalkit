"""Interval charts drawn on the server as SVG, so they need no JavaScript.

A chart is one small SVG per table row (:class:`IntervalBar`), all on the same
scale, plus an axis in the column header (:class:`Axis`). Keeping each interval
in its row means the numbers beside it stay readable at phone width (the
table scrolls; nothing shrinks to an unreadable SVG font), and a screen reader
gets the same numbers from the cell's label. The geometry is computed here and
drawn by the ``interval`` and ``axis`` macros in ``templates/_charts.html``;
colours come from classes in ``console.css``, because the Content Security
Policy allows no inline style.

Positions are in viewBox units: every bar is :data:`WIDTH` wide with
:data:`PAD` on each side, so the ends of the interval are never clipped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

WIDTH: Final = 240.0
HEIGHT: Final = 22.0
AXIS_HEIGHT: Final = 18.0
PAD: Final = 8.0
# Half-widths a difference chart may use, smallest first: the first that holds
# every interval (and the minimum effect) is the scale.
NICE_SPANS: Final = (0.05, 0.1, 0.2, 0.25, 0.5, 1.0)


@dataclass(frozen=True)
class Scale:
    low: float
    high: float

    def x(self, value: float) -> float:
        """Where ``value`` falls, clamped to the drawing area."""
        span = self.high - self.low
        fraction = 0.0 if span <= 0 else (value - self.low) / span
        fraction = min(1.0, max(0.0, fraction))
        return round(PAD + fraction * (WIDTH - 2 * PAD), 2)


UNIT: Final = Scale(0.0, 1.0)


@dataclass(frozen=True)
class IntervalBar:
    """One estimate and its interval on a scale. ``tone`` is a CSS class
    (``better``, ``worse``, ``same`` or ``plain``); ``label`` is what a
    screen reader hears instead of the picture."""

    x: float
    x_low: float
    x_high: float
    zero: float | None  # where 0 is, for a difference chart
    band: tuple[float, float] | None  # the minimum effect either side of 0
    tone: str
    label: str
    clipped: bool  # the interval runs past the scale


@dataclass(frozen=True)
class Tick:
    x: float
    text: str


@dataclass(frozen=True)
class Axis:
    ticks: tuple[Tick, ...]
    zero: float | None


def percent(value: float, *, signed: bool = False) -> str:
    """A score or a difference as a percentage, to one decimal place."""
    text = f"{value * 100:+.1f}" if signed else f"{value * 100:.1f}"
    if text in ("+0.0", "-0.0"):
        text = "0.0"
    return text + "%"


def interval(
    value: float,
    low: float,
    high: float,
    *,
    scale: Scale = UNIT,
    tone: str = "plain",
    signed: bool = False,
    min_effect: float = 0.0,
    what: str = "mean",
) -> IntervalBar:
    if not all(math.isfinite(v) for v in (value, low, high)):
        raise ValueError("an interval needs finite numbers")
    if low > high:
        low, high = high, low
    difference = scale.low < 0 < scale.high
    band = None
    if difference and min_effect > 0:
        band = (scale.x(-min_effect), scale.x(min_effect))
    label = (
        f"{what} {percent(value, signed=signed)}, interval "
        f"{percent(low, signed=signed)} to {percent(high, signed=signed)}"
    )
    return IntervalBar(
        x=scale.x(value),
        x_low=scale.x(low),
        x_high=scale.x(high),
        zero=scale.x(0.0) if difference else None,
        band=band,
        tone=tone,
        label=label,
        clipped=low < scale.low or high > scale.high,
    )


def difference_scale(bounds: list[float], min_effect: float = 0.0) -> Scale:
    """A scale centred on 0 wide enough for every bound and the minimum effect,
    from :data:`NICE_SPANS`; differences of scores in [0, 1] never need more
    than 1 either side."""
    widest = max([abs(b) for b in bounds if math.isfinite(b)] + [min_effect, 0.0])
    for span in NICE_SPANS:
        if widest <= span + 1e-12:
            return Scale(-span, span)
    return Scale(-1.0, 1.0)


def axis(scale: Scale, *, signed: bool = False) -> Axis:
    """Five evenly spaced ticks across ``scale``."""
    steps = 4
    ticks = []
    for i in range(steps + 1):
        value = scale.low + (scale.high - scale.low) * i / steps
        text = f"{value * 100:+.0f}" if signed and abs(value) > 1e-12 else f"{value * 100:.0f}"
        ticks.append(Tick(scale.x(value), text))
    zero = scale.x(0.0) if scale.low < 0 < scale.high else None
    return Axis(tuple(ticks), zero)


# Span waterfalls ---------------------------------------------------------------


@dataclass(frozen=True)
class SpanBar:
    """Where one span sits in its trace's time: ``x`` and ``width`` in the
    same viewBox as an interval bar, so a column of them lines up."""

    x: float
    width: float
    tone: str  # "error" or "plain"
    label: str


MIN_SPAN_WIDTH: Final = 1.5


def duration(ms: float) -> str:
    """A duration for people: microseconds, milliseconds or seconds."""
    if ms < 1:
        return f"{ms * 1000:.0f} µs"
    if ms < 1000:
        return f"{ms:.1f} ms" if ms < 10 else f"{ms:.0f} ms"
    return f"{ms / 1000:.2f} s"


def span_bar(
    start_ns: int, end_ns: int, trace_start: int, trace_end: int, *, error: bool
) -> SpanBar:
    """A span from ``start_ns`` to ``end_ns`` drawn against the whole trace.
    A span too short to see is drawn :data:`MIN_SPAN_WIDTH` wide; one that
    (by clock skew) starts before or ends after the trace is clamped."""
    total = max(1, trace_end - trace_start)
    usable = WIDTH - 2 * PAD
    begin = min(max(start_ns - trace_start, 0), total) / total
    end = min(max(end_ns - trace_start, 0), total) / total
    x = PAD + begin * usable
    width = max(MIN_SPAN_WIDTH, (end - begin) * usable)
    x = min(x, WIDTH - PAD - width)
    offset = (start_ns - trace_start) / 1e6
    label = f"starts at {duration(max(offset, 0.0))}, lasts {duration((end_ns - start_ns) / 1e6)}"
    return SpanBar(round(x, 2), round(width, 2), "error" if error else "plain", label)


# Line charts --------------------------------------------------------------------

LINE_WIDTH: Final = 720.0
LINE_HEIGHT: Final = 180.0
LINE_LEFT: Final = 48.0  # room for the y labels
LINE_RIGHT: Final = 8.0
LINE_TOP: Final = 8.0
LINE_BOTTOM: Final = 22.0  # room for the x labels


@dataclass(frozen=True)
class Point:
    x: float
    y: float
    tone: str  # a CSS class: the window's status
    title: str  # shown on hover, and read by screen readers that read titles


@dataclass(frozen=True)
class LineChart:
    """A series over time drawn as an SVG: ``paths`` are the polylines
    (broken where a value is missing), ``points`` the markers, ``rules``
    horizontal reference lines (a threshold, a baseline) and the ticks the
    labels of both axes. ``label`` is the chart's text alternative."""

    paths: tuple[str, ...]
    points: tuple[Point, ...]
    rules: tuple[tuple[float, str, str], ...]  # (y, css class, text)
    y_ticks: tuple[Tick, ...]  # Tick.x holds the y position here
    x_ticks: tuple[Tick, ...]
    label: str

    width: float = LINE_WIDTH
    height: float = LINE_HEIGHT
    left: float = LINE_LEFT
    right: float = LINE_WIDTH - LINE_RIGHT
    top: float = LINE_TOP
    bottom: float = LINE_HEIGHT - LINE_BOTTOM


def _nice_bounds(values: list[float]) -> tuple[float, float]:
    low, high = min(values), max(values)
    if high - low < 1e-9:
        pad = max(abs(high) * 0.1, 0.05)
        return low - pad, high + pad
    pad = (high - low) * 0.08
    return low - pad, high + pad


def _number(value: float) -> str:
    return f"{value:.3g}"


def line_chart(
    values: list[float | None],
    *,
    tones: list[str],
    titles: list[str],
    x_labels: list[str],
    rules: list[tuple[float, str, str]] | None = None,
    low: float | None = None,
    high: float | None = None,
    label: str,
) -> LineChart:
    """A line through ``values`` at evenly spaced x, one per window. A None
    value (a skipped window) breaks the line and has no marker. The y range
    covers every value and rule unless ``low`` and ``high`` fix it."""
    if not (len(values) == len(tones) == len(titles) == len(x_labels)):
        raise ValueError("a value, tone, title and x label for every point")
    rules = rules or []
    present = [v for v in values if v is not None and math.isfinite(v)]
    covered = present + [r[0] for r in rules if math.isfinite(r[0])]
    if low is None or high is None:
        auto_low, auto_high = _nice_bounds(covered or [0.0, 1.0])
        low = auto_low if low is None else low
        high = auto_high if high is None else high
    span = (high - low) or 1.0
    top, bottom = LINE_TOP, LINE_HEIGHT - LINE_BOTTOM
    left, right = LINE_LEFT, LINE_WIDTH - LINE_RIGHT
    count = len(values)

    def x_of(i: int) -> float:
        if count <= 1:
            return round((left + right) / 2, 2)
        return round(left + (right - left) * i / (count - 1), 2)

    def y_of(v: float) -> float:
        fraction = min(1.0, max(0.0, (v - low) / span))
        return round(bottom - fraction * (bottom - top), 2)

    paths: list[str] = []
    run: list[str] = []
    points: list[Point] = []
    for i, v in enumerate(values):
        if v is None or not math.isfinite(v):
            if len(run) > 1:
                paths.append(" ".join(run))
            run = []
            continue
        x, y = x_of(i), y_of(v)
        run.append(f"{x},{y}")
        points.append(Point(x, y, tones[i], titles[i]))
    if len(run) > 1:
        paths.append(" ".join(run))
    y_ticks = tuple(Tick(y_of(low + span * i / 4), _number(low + span * i / 4)) for i in range(5))
    x_ticks: tuple[Tick, ...] = ()
    if count:
        picks = sorted({0, count // 2, count - 1})
        x_ticks = tuple(Tick(x_of(i), x_labels[i]) for i in picks)
    return LineChart(
        paths=tuple(paths),
        points=tuple(points),
        rules=tuple((y_of(v), css, text) for v, css, text in rules if math.isfinite(v)),
        y_ticks=y_ticks,
        x_ticks=x_ticks,
        label=label,
    )


__all__ = [
    "AXIS_HEIGHT",
    "HEIGHT",
    "NICE_SPANS",
    "PAD",
    "UNIT",
    "WIDTH",
    "Axis",
    "IntervalBar",
    "LineChart",
    "Point",
    "Scale",
    "SpanBar",
    "Tick",
    "axis",
    "difference_scale",
    "duration",
    "interval",
    "line_chart",
    "percent",
    "span_bar",
]
