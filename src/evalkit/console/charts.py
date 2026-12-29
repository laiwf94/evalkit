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


__all__ = [
    "AXIS_HEIGHT",
    "HEIGHT",
    "NICE_SPANS",
    "PAD",
    "UNIT",
    "WIDTH",
    "Axis",
    "IntervalBar",
    "Scale",
    "Tick",
    "axis",
    "difference_scale",
    "interval",
    "percent",
]
