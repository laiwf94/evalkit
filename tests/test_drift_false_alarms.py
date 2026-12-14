"""False-alarm rates and detection delays of the drift detector, measured.

These tests run ``decide`` itself, window after window, on simulated traffic.
``decide`` reads the baseline through ``_baseline_rows``, which is replaced
with an in-memory store that keeps the windows ``decide`` marks as baseline,
newest last, exactly as the database rows would be. So the measurements
include everything the real detector does: the learning period, the rolling
baseline, which windows it keeps out of the baseline, the between-window
variance term, CUSUM, and resolution. Only the storage is left out.

Stationary traffic covers the score shapes online judges produce (pass/fail
at high and low volume with hour-to-hour wander, continuous scores,
five-point scales) and topic mixes for input monitors. Planted shifts check
detection delays. The seeds are fixed, so every figure is reproducible.
docs/DESIGN.md quotes the rates measured over more seeds.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from evalkit import drift
from evalkit.drift import (
    DetectorState,
    InputMonitor,
    Moments,
    Observation,
    ScoreMonitor,
    decide,
)

T0 = datetime(2025, 12, 1, tzinfo=UTC)
HOUR = timedelta(hours=1)

Draw = Callable[[np.random.Generator, bool], Observation]


@dataclass
class Run:
    fires: list[int]  # windows that raised an alert
    resolves: list[int]  # windows that resolved one
    alarm_windows: int  # windows spent in alarm
    alarm_at: set[int]  # windows that started in alarm
    z: list[float]  # the z of every window scored while not in alarm


class Store:
    """The baseline windows ``decide`` asked to keep, as ``DriftWindow`` rows."""

    def __init__(self) -> None:
        self.kept: list[SimpleNamespace] = []

    def rows(self, session: Any, name: str, before: datetime, limit: int) -> list[Any]:
        return [r for r in reversed(self.kept) if r.start < before][:limit]


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> Store:
    s = Store()
    monkeypatch.setattr(drift, "_baseline_rows", s.rows)
    return s


def simulate(
    store: Store,
    monitor: ScoreMonitor | InputMonitor,
    draw: Draw,
    windows: int,
    seed: int,
    *,
    shift_at: int | None = None,
) -> Run:
    store.kept.clear()
    rng = np.random.default_rng(seed)
    state = DetectorState()
    run = Run([], [], 0, set(), [])
    for w in range(windows):
        if state.status == "alarm":
            run.alarm_at.add(w)
        seen = draw(rng, shift_at is not None and w >= shift_at)
        start = T0 + w * HOUR
        out = decide(None, monitor, state=state, start=start, end=start + HOUR, seen=seen)  # type: ignore[arg-type]
        if out.window["z"] is not None and state.status != "alarm":
            run.z.append(out.window["z"])
        state = out.state
        if out.event == "fire":
            run.fires.append(w)
        elif out.event == "resolve":
            run.resolves.append(w)
        run.alarm_windows += state.status == "alarm"
        win = out.window
        if win["baseline"]:
            store.kept.append(
                SimpleNamespace(
                    start=start,
                    n=win["n"],
                    mean=win["mean"],
                    sd=win["sd"],
                    centroid=win["centroid"],
                    dims=win["dims"],
                )
            )
    return run


def observed(scores: np.ndarray[Any, Any]) -> Observation:
    return Observation(
        len(scores), Moments(len(scores), float(scores.mean()), float(scores.var(ddof=1)))
    )


def pass_fail(
    p: float, n: Callable[[np.random.Generator], int], tau: float, drop: float = 0.0
) -> Draw:
    """Pass/fail judge scores whose true rate wanders by ``tau`` from window to window."""

    def draw(rng: np.random.Generator, shifted: bool) -> Observation:
        rate = min(max(p + rng.normal(0, tau) - (drop if shifted else 0.0), 0.0), 1.0)
        return observed((rng.random(n(rng)) < rate).astype(np.float64))

    return draw


def continuous(n: int) -> Draw:
    """Scores in [0, 1] from a skewed continuous distribution (Beta(8, 2))."""

    def draw(rng: np.random.Generator, shifted: bool) -> Observation:
        return observed(rng.beta(8, 2, n))

    return draw


def five_point(n: int) -> Draw:
    """A 1-5 rubric scaled to [0, 1], its mix wandering from window to window."""
    mix = np.array([0.03, 0.05, 0.12, 0.40, 0.40])

    def draw(rng: np.random.Generator, shifted: bool) -> Observation:
        return observed(rng.choice(5, size=n, p=rng.dirichlet(mix * 400)) / 4.0)

    return draw


def fixed(n: int) -> Callable[[np.random.Generator], int]:
    return lambda rng: n


SCORE = ScoreMonitor(name="quality", kind="score", evaluator="helpful")

# (scenario, traffic, false alarms per 1,000 windows measured over 50 seeds
# of 2,000 windows, as quoted in docs/DESIGN.md)
STATIONARY: list[tuple[str, Draw, float]] = [
    ("pass/fail, 400 a window, wandering 0.03", pass_fail(0.78, fixed(400), 0.03), 2.4),
    (
        "pass/fail, Poisson(150) a window, wandering 0.02",
        pass_fail(0.78, lambda rng: max(30, int(rng.poisson(150))), 0.02),
        1.6,
    ),
    (
        "pass/fail at p 0.9, 30 to 45 a window",
        pass_fail(0.9, lambda rng: int(rng.integers(30, 46)), 0.0),
        2.3,
    ),
    ("continuous Beta(8, 2), 200 a window", continuous(200), 1.3),
    ("five-point rubric, 300 a window, wandering mix", five_point(300), 2.2),
]


@pytest.mark.parametrize(("label", "draw", "measured"), STATIONARY, ids=[s[0] for s in STATIONARY])
def test_stationary_scores_raise_few_false_alarms(
    store: Store, label: str, draw: Draw, measured: float
) -> None:
    seeds, windows = 8, 1500
    runs = [simulate(store, SCORE, draw, windows, seed) for seed in range(seeds)]
    fires = sum(len(r.fires) for r in runs)
    watched = seeds * (windows - SCORE.min_baseline_windows)
    # At most 3 per 1,000 windows: one false page every six weeks of hourly windows.
    assert fires <= 3 * watched / 1000, (label, fires, watched, measured)
    # Every false alarm resolves, and the monitor spends little time in alarm.
    for r in runs:
        assert len(r.resolves) >= len(r.fires) - 1
    assert sum(r.alarm_windows for r in runs) <= 0.02 * seeds * windows


def test_the_learning_period_raises_nothing(store: Store) -> None:
    draw = pass_fail(0.78, fixed(400), 0.03)
    for seed in range(20):
        r = simulate(store, SCORE, draw, SCORE.min_baseline_windows, seed)
        assert r.fires == []
        assert len(store.kept) == SCORE.min_baseline_windows


def test_thin_windows_are_skipped_not_scored(store: Store) -> None:
    thin = pass_fail(0.78, lambda rng: int(rng.integers(2, SCORE.min_samples)), 0.0)
    r = simulate(store, SCORE, thin, 300, 0)
    assert (r.fires, store.kept) == ([], [])


def delays(
    store: Store,
    monitor: ScoreMonitor | InputMonitor,
    draw: Draw,
    seeds: range,
    *,
    shift_at: int = 120,
    horizon: int = 60,
) -> list[int | None]:
    """Windows from the start of a planted shift to its first alert (None:
    not within ``horizon``). Seeds already in alarm when the shift starts are
    left out, since that alarm is not about the shift."""
    out: list[int | None] = []
    for seed in seeds:
        r = simulate(store, monitor, draw, shift_at + horizon, seed, shift_at=shift_at)
        if shift_at in r.alarm_at:
            continue
        after = [w for w in r.fires if w >= shift_at]
        out.append(after[0] - shift_at + 1 if after else None)
    return out


# The spread of a window's mean in the pass/fail scenario: sampling noise plus
# the hour-to-hour wander.
WINDOW_SD = math.sqrt(0.78 * 0.22 / 400 + 0.03**2)


@pytest.mark.parametrize(
    ("sds", "within", "share", "median"),
    [(2, 12, 0.95, 5), (3, 6, 1.0, 3)],
)
def test_planted_score_drops_are_caught_quickly(
    store: Store, sds: int, within: int, share: float, median: int
) -> None:
    draw = pass_fail(0.78, fixed(400), 0.03, drop=sds * WINDOW_SD)
    found = delays(store, SCORE, draw, range(1000, 1060))
    assert len(found) >= 55
    caught = [d for d in found if d is not None and d <= within]
    assert len(caught) >= share * len(found)
    assert float(np.median([d if d is not None else 10**6 for d in found])) <= median


def test_a_one_sd_drop_is_caught_within_thirty_windows(store: Store) -> None:
    """Its windows are within h on their own, so only the rule that admits a
    window when the sums were at zero keeps them out of the baseline (#98).
    Measured over 294 seeds: 4 not caught within 30 windows, median delay 8."""
    draw = pass_fail(0.78, fixed(400), 0.03, drop=WINDOW_SD)
    found = delays(store, SCORE, draw, range(2000, 2060), horizon=100)
    assert len(found) >= 55
    caught = [d for d in found if d is not None and d <= 30]
    assert len(caught) >= 0.9 * len(found)
    assert float(np.median([d if d is not None else 10**6 for d in found])) <= 10


def test_a_one_sd_drop_mostly_stays_out_of_the_baseline(store: Store) -> None:
    """Between the start of a one-sd drop and its alert, few shifted windows
    join the baseline: only those that follow a window whose sum drained to
    zero: 85 of 585 over these seeds, where the old rule admitted them all."""
    draw = pass_fail(0.78, fixed(400), 0.03, drop=WINDOW_SD)
    shift_at, horizon = 120, 100
    joined = shifted = 0
    for seed in range(2000, 2060):
        r = simulate(store, SCORE, draw, shift_at + horizon, seed, shift_at=shift_at)
        if shift_at in r.alarm_at:
            continue
        end = next((w for w in r.fires if w >= shift_at), shift_at + horizon)
        lo, hi = T0 + shift_at * HOUR, T0 + end * HOUR
        joined += sum(lo <= k.start < hi for k in store.kept)
        shifted += end - shift_at
    assert shifted > 0
    assert joined <= 0.25 * shifted


def test_the_default_baseline_is_three_days_of_hourly_windows() -> None:
    """72 windows: the reference error a CUSUM accumulates shrinks with the
    baseline, which is what keeps the stricter admission rule calibrated."""
    assert SCORE.baseline_windows == INPUT.baseline_windows == 72


def test_a_rise_is_not_a_drop(store: Store) -> None:
    """A decrease monitor ignores an improvement, however large, while the
    baseline moves up to it."""
    draw = pass_fail(0.6, fixed(400), 0.03, drop=-0.2)
    for seed in range(20):
        r = simulate(store, SCORE, draw, 160, seed, shift_at=120)
        assert [w for w in r.fires if w >= 120] == []


# --- Inputs ---------------------------------------------------------------------

INPUT = InputMonitor(name="topics", kind="input", model="embedder")
DIMS = 32


_t = np.random.default_rng(7).normal(size=(6, DIMS))
TOPICS = _t / np.linalg.norm(_t, axis=1, keepdims=True)


def topic_mix(n: int, noise: float, *, wander: float | None = None, new_share: float = 0.0) -> Draw:
    """Unit embeddings around five fixed topics, with a sixth topic taking
    ``new_share`` of the traffic once the shift starts. ``wander`` lets the
    mix change from window to window (a Dirichlet concentration)."""
    weights = np.array([0.3, 0.25, 0.2, 0.15, 0.1])

    def draw(rng: np.random.Generator, shifted: bool) -> Observation:
        mix = rng.dirichlet(weights * wander) if wander else weights
        share = new_share if shifted else 0.0
        p = np.append(mix * (1 - share), share)
        vectors = TOPICS[rng.choice(6, size=n, p=p)] + rng.normal(0, noise, (n, DIMS))
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        return Observation(n, centroid=vectors.mean(axis=0).astype(np.float32))

    return draw


# (scenario, traffic, false alarms per 1,000 windows and skew of z on the
# plain distance, then on log(distance + min_sd), measured over 16 seeds of
# 1,500 windows, as quoted in docs/DESIGN.md)
INPUT_STATIONARY: list[tuple[str, Draw, tuple[float, float], tuple[float, float]]] = [
    ("loose topics, 200 a window", topic_mix(200, 1.0), (4.0, 2.1), (0.58, -0.20)),
    ("60 a window", topic_mix(60, 0.5), (3.2, 1.6), (0.70, -0.21)),
    ("tight topics, 200 a window", topic_mix(200, 0.15), (7.8, 2.3), (1.23, 0.19)),
    (
        "tight topics, wandering mix",
        topic_mix(200, 0.15, wander=200),
        (9.2, 2.4),
        (1.38, 0.13),
    ),
]


@pytest.mark.parametrize(
    ("label", "draw", "rates", "skews"), INPUT_STATIONARY, ids=[s[0] for s in INPUT_STATIONARY]
)
def test_stationary_inputs_raise_few_false_alarms(
    store: Store,
    label: str,
    draw: Draw,
    rates: tuple[float, float],
    skews: tuple[float, float],
) -> None:
    """Input monitors meet the score monitors' bound of 3 per 1,000 windows,
    tight topics with a wandering mix included. On the plain distance they
    raised up to 9 (#99): its z had a long right tail, which is exactly what a
    CUSUM watching for an increase adds up."""
    seeds, windows = 4, 1000
    fires = 0
    z: list[float] = []
    for seed in range(seeds):
        r = simulate(store, INPUT, draw, windows, seed)
        fires += len(r.fires)
        z += r.z
        assert len(r.resolves) >= len(r.fires) - 1
    assert fires <= 3 * seeds * (windows - INPUT.min_baseline_windows) / 1000, (label, fires, rates)
    # The z on the log scale is close to symmetric (the plain one: 0.58 to 1.38).
    values = np.array(z)
    skew = float(np.mean((values - values.mean()) ** 3) / values.std() ** 3)
    assert abs(skew) <= 0.35, (label, skew, skews)


def test_a_new_topic_is_caught(store: Store) -> None:
    found = delays(store, INPUT, topic_mix(60, 0.5, new_share=0.3), range(3000, 3030))
    caught = [d for d in found if d is not None and d <= 5]
    assert len(caught) >= 0.9 * len(found)


@pytest.mark.parametrize(
    ("draw", "within", "share", "median"),
    [
        # Loose topics, 60 a window. Measured over 100 seeds: median 11 windows,
        # 90 caught within 30 (the plain distance: 9 and 94, at twice the
        # false alarms).
        (topic_mix(60, 0.5, new_share=0.1), 30, 0.85, 12),
        # Tight topics with a wandering mix: median 4, 99 within 30 (plain: 3).
        (topic_mix(200, 0.15, wander=200, new_share=0.1), 8, 0.95, 5),
    ],
    ids=["loose", "tight-wandering"],
)
def test_a_new_topic_taking_a_tenth_of_traffic_is_caught(
    store: Store, draw: Draw, within: int, share: float, median: int
) -> None:
    found = delays(store, INPUT, draw, range(3000, 3040))
    assert len(found) >= 38
    caught = [d for d in found if d is not None and d <= within]
    assert len(caught) >= share * len(found)
    assert float(np.median([d if d is not None else 10**6 for d in found])) <= median
