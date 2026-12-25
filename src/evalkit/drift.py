"""Drift detection: windowed aggregates of production traffic, CUSUM on them,
and alerts when quality or inputs move (``EVALKIT_DRIFT_FILE``).

A monitor watches one statistic per fixed window (``window_seconds``, aligned
to the Unix epoch, so every process agrees where windows start):

* ``kind = "score"``: an online evaluator's scores (``evalkit.online``) saved
  in the window, as count, mean and variance, aggregated in the database.
* ``kind = "input"``: the inputs of spans that a filter selects and that
  started in the window. A deterministic sample of up to ``sample_size`` is
  embedded, and the statistic is the cosine distance of the window's centroid
  from the baseline's.

**The baseline** is the latest ``baseline_windows`` (72) windows that were in
control: a window joins it only when the sums were at zero before it, and
never during an alarm nor when it is more than ``h`` off on its own, so a
drop does not become the new normal while the sum is building (a window is
independent of the state before it, so under no drift the rule does not bias
the baseline). Monitoring starts once
``min_baseline_windows`` of them exist. A new monitor starts
``baseline_windows`` windows in the past, so with history it can watch at once.
For scores each window is standardised as::

    z = (mean - mu) / sqrt(s2 / n + tau2 + s2 / N + tau2 / W)

where ``mu`` is the baseline's mean score, ``s2`` the pooled within-window
variance (at least ``min_sd`` squared), ``tau2`` the between-window variance by
the method of moments (real traffic varies by hour more than sampling alone
explains, and ignoring it raises false alarms), and the last two terms the
uncertainty of ``mu`` itself from ``N`` scores in ``W`` windows. For inputs
each baseline window's distance from the centroid of the others gives the
mean and spread a new window's distance is standardised against, on the
scale of ``log(distance + min_sd)``: distances are right-skewed, and on the
plain scale the CUSUM added up that tail into 3 to 9 false alarms per 1,000
stationary windows (#99).

**CUSUM.** In control, ``hi = max(0, hi + z - k)`` and ``lo = max(0, lo - z -
k)``; the monitor alarms when a watched side passes ``h`` (``direction``:
``decrease`` watches ``lo``, ``increase`` ``hi``, ``both`` either). ``k`` is
half the shift, in standard deviations of a window, that should be caught
quickly; ``h`` sets the false-alarm rate. With the defaults, 0.5 and 5, a
baseline known exactly would give about one false alarm per 900 windows per
watched side; estimating it from up to 72 windows, as here, gives 1.3 to 2.4
per 1,000 for scores and 1.6 to 2.3 for inputs in simulation
(tests/test_drift_false_alarms.py). Traffic with a strong daily cycle is not
stationary at hourly windows: the troughs of the cycle accumulate like a drop,
so such services should use daily windows or a larger ``k``.
An alarm opens one alert (``evalkit.alerts``). During the alarm each window
counts as clear when its deviation in the watched direction is at most ``k``;
after ``resolve_windows`` clear windows in a row the alert resolves and the
statistics restart at zero.

**Processing.** A window is processed once it has ended and ``settle_seconds``
have passed (scores are bucketed by when they were saved, so a closed window
only waits out commits in flight; spans by when they started, so the settle
time should cover the ingestion delay). Workers take a monitor under a fenced
lease in ``drift_monitors``; the window's row, the monitor's new state and any
alert with its notifications are written in one transaction that checks the
fence, so each window is processed once and an alarm raises one alert however
many workers run. Windows with fewer than ``min_samples`` are recorded as
skipped and change nothing.

**Projects.** Every monitor runs separately in each project
(``evalkit.db.scoped``): its state, windows and alerts belong to the project,
and it reads that project's scores and spans alone. A worker serves every
project that has stored spans; each project's monitors run inside
``using(<project>)``.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import heapq
import json
import logging
import math
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy import ColumnElement, and_, delete, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session, sessionmaker

from evalkit import alerts, metrics
from evalkit.alerts import DeliveryPolicy, Webhook
from evalkit.db.models import (
    Alert,
    DriftMonitor,
    DriftWindow,
    OnlineScore,
    Project,
    TraceSpan,
    as_utc,
)
from evalkit.db.scoped import ALL_PROJECTS, current_scope, project_of, using
from evalkit.embeddings import Embedder, EmbeddingStore, Vector, pack, unpack
from evalkit.online import NAME_PATTERN, SpanFilter
from evalkit.providers.base import ProviderError
from evalkit.providers.registry import ProviderRegistry

log = logging.getLogger(__name__)

MAX_MONITORS = 64
MAX_WEBHOOKS = 32
KEY_CHUNK = 5000
RECENT_WINDOWS = 12

Direction = Literal["decrease", "increase", "both"]
Status = Literal["learning", "ok", "alarm"]
WindowStatus = Literal["learning", "ok", "alarm", "skipped"]
Event = Literal["fire", "resolve"]


# Configuration ---------------------------------------------------------------


class _Monitor(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=NAME_PATTERN)
    # Allowance per window, in standard deviations of a window's statistic.
    k: float = Field(default=0.5, ge=0, le=10)
    # Decision threshold for the cumulative sum.
    h: float = Field(default=5.0, gt=0, le=1000)
    min_samples: int = Field(default=30, ge=1, le=1_000_000)
    baseline_windows: int = Field(default=72, ge=2, le=2000)
    min_baseline_windows: int = Field(default=6, ge=2, le=2000)
    resolve_windows: int = Field(default=3, ge=1, le=1000)
    webhooks: tuple[str, ...] = Field(default=(), max_length=MAX_WEBHOOKS)

    @model_validator(mode="after")
    def _baseline(self) -> _Monitor:
        if self.min_baseline_windows > self.baseline_windows:
            raise ValueError("min_baseline_windows must not exceed baseline_windows")
        return self


class ScoreMonitor(_Monitor):
    """Watches an online evaluator's mean score."""

    kind: Literal["score"]
    evaluator: str = Field(pattern=NAME_PATTERN)
    direction: Direction = "decrease"
    # Floor for the per-score standard deviation (a baseline of identical scores).
    min_sd: float = Field(default=0.01, gt=0, le=1e6)


class InputMonitor(_Monitor):
    """Watches where the inputs of selected spans sit in embedding space."""

    kind: Literal["input"]
    filter: SpanFilter = SpanFilter()
    provider: str = Field(default="openai", min_length=1, max_length=64)
    model: str = Field(min_length=1, max_length=256)
    sample_size: int = Field(default=200, ge=2, le=5000)
    min_samples: int = Field(default=50, ge=2, le=5000)
    min_baseline_windows: int = Field(default=6, ge=3, le=2000)
    # Floor for the spread of baseline distances, and the offset in log(distance + min_sd).
    min_sd: float = Field(default=1e-4, gt=0, le=1)


Monitor = Annotated[ScoreMonitor | InputMonitor, Field(discriminator="kind")]


class DriftConfig(BaseModel):
    """The ``[drift]`` table of ``EVALKIT_DRIFT_FILE``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    window_seconds: int = Field(default=3600, ge=60, le=7 * 86400)
    settle_seconds: float = Field(default=60.0, ge=0, le=86400)
    check_seconds: float = Field(default=30.0, ge=0.05, le=3600)
    lease_seconds: float = Field(default=300.0, ge=2, le=3600)
    max_windows_per_check: int = Field(default=200, ge=1, le=100_000)
    monitors: tuple[Monitor, ...] = Field(default=(), max_length=MAX_MONITORS)
    webhooks: dict[str, Webhook] = Field(default_factory=dict, max_length=MAX_WEBHOOKS)
    delivery: DeliveryPolicy = DeliveryPolicy()

    @field_validator("webhooks")
    @classmethod
    def _webhook_names(cls, value: dict[str, Webhook]) -> dict[str, Webhook]:
        for name in value:
            if not re.fullmatch(alerts.WEBHOOK_NAME, name):
                raise ValueError(f"webhook name {name!r} must match {alerts.WEBHOOK_NAME}")
        return value

    @model_validator(mode="after")
    def _references(self) -> DriftConfig:
        names = [m.name for m in self.monitors]
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            raise ValueError(f"monitor names must be unique; repeated: {', '.join(repeated)}")
        for m in self.monitors:
            unknown = sorted(set(m.webhooks) - set(self.webhooks))
            if unknown:
                raise ValueError(f"monitor {m.name}: unknown webhooks {', '.join(unknown)}")
        return self

    def monitor(self, name: str) -> ScoreMonitor | InputMonitor:
        for m in self.monitors:
            if m.name == name:
                return m
        raise KeyError(name)

    def fingerprint(self, monitor: ScoreMonitor | InputMonitor) -> str:
        """What the statistics depend on (not the webhooks or resolution)."""
        spec = monitor.model_dump(mode="json", exclude={"webhooks", "resolve_windows"})
        spec["window_seconds"] = self.window_seconds
        canonical = json.dumps(spec, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


# Windows ---------------------------------------------------------------------


def window_start(at: datetime, seconds: int) -> datetime:
    """The start of the epoch-aligned window that contains ``at``."""
    stamp = math.floor(at.timestamp() / seconds) * seconds
    return datetime.fromtimestamp(stamp, UTC)


def days_between(start: datetime, end: datetime) -> list[date]:
    """UTC days that the half-open interval [start, end) touches."""
    first = start.date()
    last = (end - timedelta(microseconds=1)).date()
    return [first + timedelta(days=i) for i in range((last - first).days + 1)]


@dataclass(frozen=True)
class Moments:
    """Count, mean and sample variance of one window's scores."""

    n: int
    mean: float
    var: float


def score_moments(session: Session, evaluator: str, start: datetime, end: datetime) -> Moments:
    """One grouped query on the (evaluator, scored_at) index."""
    n, total, squares = session.execute(
        select(
            func.count(OnlineScore.value),
            func.sum(OnlineScore.value),
            func.sum(OnlineScore.value * OnlineScore.value),
        ).where(
            OnlineScore.evaluator == evaluator,
            OnlineScore.scored_at >= start,
            OnlineScore.scored_at < end,
            OnlineScore.state == "scored",
        )
    ).one()
    n = int(n or 0)
    if n == 0:
        return Moments(0, math.nan, math.nan)
    mean = float(total or 0.0) / n
    var = max(0.0, (float(squares or 0.0) - n * mean * mean) / (n - 1)) if n > 1 else 0.0
    return Moments(n, mean, var)


def filter_clause(f: SpanFilter) -> list[ColumnElement[bool]]:
    """The parts of a span filter that SQL can apply (all but attributes)."""

    def names(column: Any, patterns: Sequence[str]) -> ColumnElement[bool]:
        exact = [p for p in patterns if not p.endswith("*")]
        parts = [column.startswith(p[:-1], autoescape=True) for p in patterns if p.endswith("*")]
        if exact:
            parts.append(column.in_(exact))
        return or_(*parts)

    where: list[ColumnElement[bool]] = []
    if f.require_output:
        where.append(and_(TraceSpan.output_text.is_not(None), TraceSpan.output_text != ""))
    if f.services:
        where.append(TraceSpan.service.in_(f.services))
    if f.names:
        where.append(names(TraceSpan.name, f.names))
    if f.operations:
        where.append(TraceSpan.operation.in_(f.operations))
    if f.models:
        where.append(
            or_(names(TraceSpan.request_model, f.models), names(TraceSpan.response_model, f.models))
        )
    if f.statuses:
        where.append(TraceSpan.status.in_(f.statuses))
    return where


def _rank(monitor: str, trace_id: str, span_id: str) -> int:
    digest = hashlib.blake2b(f"{monitor}\0{trace_id}\0{span_id}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def sample_inputs(
    session: Session, monitor: InputMonitor, start: datetime, end: datetime
) -> list[str]:
    """Up to ``sample_size`` input texts of the selected spans that started in
    [start, end): the spans with the smallest hash of monitor, trace and span,
    so the sample is the same on every run and a uniform one. Keys are read
    first (streamed, a few columns), then only the chosen texts."""
    start_ns = round(start.timestamp() * 1e9)
    end_ns = round(end.timestamp() * 1e9)
    columns: list[Any] = [TraceSpan.day, TraceSpan.trace_id, TraceSpan.span_id]
    by_attributes = bool(monitor.filter.attributes)
    if by_attributes:
        columns.append(TraceSpan.attributes)
    query = select(*columns).where(
        TraceSpan.day.in_(days_between(start, end)),
        TraceSpan.start_ns >= start_ns,
        TraceSpan.start_ns < end_ns,
        TraceSpan.input_text.is_not(None),
        TraceSpan.input_text != "",
        *filter_clause(monitor.filter),
    )
    keep: list[tuple[int, date, str, str]] = []  # a max-heap on rank, by negation
    attribute_filter = SpanFilter(attributes=monitor.filter.attributes, require_output=False)
    for row in session.execute(query.execution_options(yield_per=KEY_CHUNK)):
        if by_attributes and not attribute_filter.matches({"attributes": row.attributes}):
            continue
        entry = (
            -_rank(monitor.name, row.trace_id, row.span_id),
            row.day,
            row.trace_id,
            row.span_id,
        )
        if len(keep) < monitor.sample_size:
            heapq.heappush(keep, entry)
        elif entry > keep[0]:
            heapq.heapreplace(keep, entry)
    chosen = sorted(keep, reverse=True)  # smallest rank first
    texts: dict[tuple[date, str, str], str] = {}
    keys = [(d, t, s) for _, d, t, s in chosen]
    for i in range(0, len(keys), 500):
        chunk = keys[i : i + 500]
        for day, trace_id, span_id, text in session.execute(
            select(
                TraceSpan.day, TraceSpan.trace_id, TraceSpan.span_id, TraceSpan.input_text
            ).where(
                TraceSpan.day.in_({k[0] for k in chunk}),
                TraceSpan.trace_id.in_({k[1] for k in chunk}),
                TraceSpan.span_id.in_({k[2] for k in chunk}),
            )
        ):
            texts[(day, trace_id, span_id)] = text or ""
    return [texts[k] for k in keys if k in texts]


def centroid(vectors: Sequence[Vector]) -> tuple[Vector | None, int]:
    """The mean of the unit-length versions of ``vectors`` (zero vectors are
    left out) and how many went into it."""
    units = []
    for v in vectors:
        norm = float(np.linalg.norm(v))
        if norm > 0 and math.isfinite(norm):
            units.append(v.astype(np.float64) / norm)
    if not units:
        return None, 0
    return np.mean(units, axis=0).astype(np.float32), len(units)


def cosine_distance(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return 1.0
    return float(1.0 - float(np.dot(a.astype(np.float64), b.astype(np.float64))) / (na * nb))


# References ------------------------------------------------------------------


@dataclass(frozen=True)
class ScoreReference:
    mean: float
    within_var: float
    tau2: float
    scores: int
    windows: int

    def z(self, m: Moments) -> float:
        scale2 = (
            self.within_var / m.n
            + self.tau2
            + self.within_var / self.scores
            + self.tau2 / self.windows
        )
        return (m.mean - self.mean) / math.sqrt(scale2)


def score_reference(windows: Sequence[Moments], min_sd: float) -> ScoreReference:
    """The baseline from earlier in-control windows (at least one, each with n >= 1)."""
    total = sum(w.n for w in windows)
    mean = sum(w.n * w.mean for w in windows) / total
    dof = sum(w.n - 1 for w in windows)
    within = sum((w.n - 1) * w.var for w in windows) / dof if dof > 0 else 0.0
    within = max(within, min_sd * min_sd)
    tau2 = 0.0
    count = len(windows)
    if count >= 2:
        plain = sum(w.mean for w in windows) / count
        between = sum((w.mean - plain) ** 2 for w in windows) / (count - 1)
        expected = sum(within / w.n for w in windows) / count
        tau2 = max(0.0, between - expected)
    return ScoreReference(mean, within, tau2, total, count)


@dataclass(frozen=True)
class InputReference:
    """The baseline an input window's centroid distance is judged against.

    Distances are non-negative and right-skewed (roughly a scaled chi-square:
    a squared offset of the centroid), and a CUSUM watching for an increase
    adds up exactly that tail, so the z is taken on ``log(distance + floor)``,
    which is close to normal for every topic mix measured (#99). ``floor`` is
    the monitor's ``min_sd``: differences below it count as noise, and a
    distance of zero stays finite. ``mean`` and ``sd`` are on the plain
    distance scale, for people reading an alert.
    """

    center: np.ndarray[Any, Any]  # sum of the baseline's unit vectors
    mean: float  # of the baseline windows' leave-one-out distances
    sd: float
    log_mean: float  # of log(distance + floor) over the same windows
    log_sd: float
    floor: float
    windows: int

    def distance(self, c: Vector) -> float:
        return cosine_distance(c, self.center)

    def z(self, distance: float) -> float:
        y = math.log(max(distance, 0.0) + self.floor)
        return (y - self.log_mean) / (self.log_sd * math.sqrt(1 + 1 / self.windows))


def input_reference(windows: Sequence[tuple[Vector, int]], min_sd: float) -> InputReference:
    """The baseline from earlier windows' centroids and sizes (at least three).

    The spread of the log distances is floored at ``min_sd / (mean + min_sd)``,
    the plain-scale floor carried through the logarithm at the baseline's mean
    distance, so a baseline of identical windows still has a finite z.
    """
    total = np.sum([c.astype(np.float64) * n for c, n in windows], axis=0)
    distances = [cosine_distance(c, total - c.astype(np.float64) * n) for c, n in windows]
    mean = float(np.mean(distances))
    sd = float(np.std(distances, ddof=1)) if len(distances) > 1 else 0.0
    logs = [math.log(max(d, 0.0) + min_sd) for d in distances]
    log_mean = float(np.mean(logs))
    log_sd = float(np.std(logs, ddof=1)) if len(logs) > 1 else 0.0
    log_floor = min_sd / (max(mean, 0.0) + min_sd)
    return InputReference(
        total,
        mean,
        max(sd, min_sd),
        log_mean,
        max(log_sd, log_floor),
        min_sd,
        len(windows),
    )


# The detector ----------------------------------------------------------------


@dataclass(frozen=True)
class DetectorState:
    status: Status = "learning"
    hi: float = 0.0
    lo: float = 0.0
    clear: int = 0


def deviation(z: float, direction: Direction) -> float:
    """How far ``z`` lies in the watched direction (negative when it lies the other way)."""
    if direction == "increase":
        return z
    if direction == "decrease":
        return -z
    return abs(z)


def step(
    state: DetectorState,
    z: float,
    *,
    k: float,
    h: float,
    direction: Direction,
    resolve_windows: int,
) -> tuple[DetectorState, Event | None]:
    """One window's update. ``state.status`` must be ``ok`` or ``alarm``."""
    watch_hi = direction in ("increase", "both")
    watch_lo = direction in ("decrease", "both")
    if state.status == "alarm":
        clear = state.clear + 1 if deviation(z, direction) <= k else 0
        if clear >= resolve_windows:
            return DetectorState("ok", 0.0, 0.0, 0), "resolve"
        return replace(state, clear=clear), None
    hi = max(0.0, state.hi + z - k) if watch_hi else 0.0
    lo = max(0.0, state.lo - z - k) if watch_lo else 0.0
    if (watch_hi and hi > h) or (watch_lo and lo > h):
        return DetectorState("alarm", hi, lo, 0), "fire"
    return DetectorState("ok", hi, lo, 0), None


# Monitor leases --------------------------------------------------------------


@dataclass(frozen=True)
class Lease:
    name: str
    fence: int
    state: DetectorState
    next_start: datetime
    project: str
    # The settings changed since the monitor's state was written.
    reconfigured: bool = False


def _insert(session: Session) -> Any:
    return pg_insert if session.get_bind().dialect.name == "postgresql" else sqlite_insert


def claim_monitor(
    session: Session,
    name: str,
    kind: str,
    fingerprint: str,
    *,
    owner: str,
    ttl: timedelta,
    now: datetime,
    first_start: datetime,
) -> Lease | None:
    """Take the monitor's lease if it is free or expired. A monitor seen for the
    first time, or whose settings changed, starts learning at ``first_start``.
    The session must be scoped to one project. The caller commits."""
    project = project_of(session)
    session.execute(
        _insert(session)(DriftMonitor)
        .values(
            name=name,
            kind=kind,
            fingerprint=fingerprint,
            status="learning",
            next_start=first_start,
            cusum_hi=0.0,
            cusum_lo=0.0,
            clear_windows=0,
            fence=0,
            last_error="",
            updated_at=now,
        )
        .on_conflict_do_nothing()
    )
    row = session.execute(
        update(DriftMonitor)
        .where(
            DriftMonitor.name == name,
            or_(DriftMonitor.owner.is_(None), DriftMonitor.expires_at < now),
        )
        .values(owner=owner, expires_at=now + ttl, fence=DriftMonitor.fence + 1, updated_at=now)
        .returning(
            DriftMonitor.fence,
            DriftMonitor.fingerprint,
            DriftMonitor.status,
            DriftMonitor.cusum_hi,
            DriftMonitor.cusum_lo,
            DriftMonitor.clear_windows,
            DriftMonitor.next_start,
        )
        .execution_options(synchronize_session=False)
    ).one_or_none()
    if row is None:
        return None
    if row.fingerprint != fingerprint:
        session.execute(delete(DriftWindow).where(DriftWindow.monitor == name))
        session.execute(
            update(DriftMonitor)
            .where(DriftMonitor.name == name)
            .values(
                kind=kind,
                fingerprint=fingerprint,
                status="learning",
                next_start=first_start,
                cusum_hi=0.0,
                cusum_lo=0.0,
                clear_windows=0,
            )
            .execution_options(synchronize_session=False)
        )
        return Lease(name, row.fence, DetectorState(), first_start, project, reconfigured=True)
    status: Status = row.status
    state = DetectorState(status, row.cusum_hi, row.cusum_lo, row.clear_windows)
    return Lease(name, row.fence, state, as_utc(row.next_start), project)


def release_monitor(session: Session, lease: Lease, owner: str) -> None:
    session.execute(
        update(DriftMonitor)
        .where(
            DriftMonitor.name == lease.name,
            DriftMonitor.owner == owner,
            DriftMonitor.fence == lease.fence,
        )
        .values(owner=None, expires_at=None)
        .execution_options(synchronize_session=False)
    )


# Processing ------------------------------------------------------------------


@dataclass(frozen=True)
class Observation:
    """One window's raw material, gathered before the detector runs."""

    n: int
    moments: Moments | None = None
    centroid: Vector | None = None
    cost_usd: float = 0.0


@dataclass(frozen=True)
class Outcome:
    window: dict[str, Any]
    state: DetectorState
    event: Event | None
    summary: str
    details: dict[str, Any]


def _baseline_rows(session: Session, name: str, before: datetime, limit: int) -> list[DriftWindow]:
    return list(
        session.scalars(
            select(DriftWindow)
            .where(DriftWindow.monitor == name, DriftWindow.baseline, DriftWindow.start < before)
            .order_by(DriftWindow.start.desc())
            .limit(limit)
        )
    )


def _iso(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


def decide(
    session: Session,
    monitor: ScoreMonitor | InputMonitor,
    *,
    state: DetectorState,
    start: datetime,
    end: datetime,
    seen: Observation,
) -> Outcome:
    """Run the detector on one window against the baseline before it."""
    window: dict[str, Any] = {
        "monitor": monitor.name,
        "start": start,
        "end": end,
        "n": seen.n,
        "mean": None,
        "sd": None,
        "value": None,
        "z": None,
        "centroid": None,
        "dims": 0,
        "cost_usd": seen.cost_usd,
    }
    if seen.moments is not None and seen.n:
        window["mean"] = seen.moments.mean
        window["sd"] = math.sqrt(seen.moments.var)
        window["value"] = seen.moments.mean
    if seen.centroid is not None:
        window["centroid"] = pack(seen.centroid)
        window["dims"] = int(seen.centroid.shape[0])

    def done(
        status: WindowStatus,
        new: DetectorState,
        *,
        baseline: bool,
        event: Event | None = None,
        summary: str = "",
        details: dict[str, Any] | None = None,
    ) -> Outcome:
        window.update(status=status, baseline=baseline, cusum_hi=new.hi, cusum_lo=new.lo)
        return Outcome(window, new, event, summary, details or {})

    if seen.n < monitor.min_samples or (
        isinstance(monitor, InputMonitor) and seen.centroid is None
    ):
        return done("skipped", state, baseline=False)
    rows = _baseline_rows(session, monitor.name, start, monitor.baseline_windows)
    if len(rows) < monitor.min_baseline_windows:
        # Still learning: the window joins the baseline.
        return done("learning", DetectorState(), baseline=True)
    direction: Direction
    if isinstance(monitor, ScoreMonitor) and seen.moments is not None:
        ref_s = score_reference(
            [Moments(r.n, r.mean or 0.0, (r.sd or 0.0) ** 2) for r in rows], monitor.min_sd
        )
        z = ref_s.z(seen.moments)
        direction = monitor.direction
        reference: dict[str, Any] = {
            "mean": ref_s.mean,
            "sd": math.sqrt(ref_s.within_var),
            "tau": math.sqrt(ref_s.tau2),
            "windows": ref_s.windows,
            "scores": ref_s.scores,
        }
    elif isinstance(monitor, InputMonitor) and seen.centroid is not None:
        ref_i = input_reference(
            [(unpack(r.centroid or b"", r.dims), r.n) for r in rows], monitor.min_sd
        )
        distance = ref_i.distance(seen.centroid)
        window["value"] = distance
        z = ref_i.z(distance)
        direction = "increase"
        reference = {
            "distance": ref_i.mean,
            "sd": ref_i.sd,
            "log_distance": ref_i.log_mean,
            "log_sd": ref_i.log_sd,
            "windows": ref_i.windows,
        }
    else:  # pragma: no cover - excluded by the skip above
        return done("skipped", state, baseline=False)
    window["z"] = z
    current = state if state.status != "learning" else DetectorState("ok")
    new, event = step(
        current,
        z,
        k=monitor.k,
        h=monitor.h,
        direction=direction,
        resolve_windows=monitor.resolve_windows,
    )
    details = {
        "kind": monitor.kind,
        "window_start": _iso(start),
        "window_end": _iso(end),
        "n": seen.n,
        "value": window["value"],
        "z": z,
        "cusum_hi": new.hi,
        "cusum_lo": new.lo,
        "k": monitor.k,
        "h": monitor.h,
        "direction": direction,
        "baseline": reference,
    }
    summary = ""
    if isinstance(monitor, ScoreMonitor):
        details["evaluator"] = monitor.evaluator
        if event == "fire":
            moved = "fell" if new.lo > monitor.h else "rose"
            summary = (
                f"{monitor.evaluator} scores {moved} to a mean of {window['value']:.3f} over "
                f"{seen.n} spans ({_iso(start)} to {_iso(end)}); baseline {reference['mean']:.3f}"
            )
    elif event == "fire":
        summary = (
            f"inputs moved: centroid distance {window['value']:.4f} over {seen.n} spans "
            f"({_iso(start)} to {_iso(end)}); baseline {reference['distance']:.4f} "
            f"± {reference['sd']:.4f}"
        )
    # A window joins the baseline only if the sums were at zero before it, so
    # a shift too small to stand out on its own is kept out while the sum is
    # building and never becomes the reference it is measured against (#98).
    # Under no drift a window is independent of the state before it, so the
    # rule does not bias the baseline. A window far off on its own stays out
    # too: it is the likely start of a shift.
    in_control = (
        new.status == "ok"
        and event is None
        and current.hi == 0.0
        and current.lo == 0.0
        and deviation(z, direction) <= monitor.h
    )
    status: WindowStatus = "alarm" if new.status == "alarm" else "ok"
    return done(status, new, baseline=in_control, event=event, summary=summary, details=details)


class DriftWatcher:
    """Processes closed windows of every monitor; one per worker process."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        config: DriftConfig,
        providers: ProviderRegistry | None,
        *,
        owner: str,
        clock: Any = time.time,
    ) -> None:
        self.sessions = sessions
        self.config = config
        self.owner = owner
        self.clock = clock
        self.ttl = timedelta(seconds=config.lease_seconds)
        self.window = timedelta(seconds=config.window_seconds)
        self.embedders: dict[str, Embedder] = {}
        for m in config.monitors:
            if isinstance(m, InputMonitor):
                if providers is None:
                    raise ValueError(f"monitor {m.name} needs a provider registry")
                self.embedders[m.name] = Embedder(
                    providers.get(m.provider),
                    m.model,
                    endpoint=providers.endpoint(m.provider),
                    store=EmbeddingStore(sessions),
                )

    def now(self) -> datetime:
        return datetime.fromtimestamp(self.clock(), UTC)

    async def serve(self, stop: asyncio.Event) -> None:
        log.info(
            "drift monitors started", extra={"monitors": [m.name for m in self.config.monitors]}
        )
        while not stop.is_set():
            try:
                await self.run_once()
            except Exception:
                log.warning("cannot check drift monitors; trying again", exc_info=True)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), self.config.check_seconds)

    async def run_once(self) -> dict[str, int]:
        """Process the closed windows of every monitor this process can lease:
        in every project with stored spans or online scores when the work is
        scoped to ``ALL_PROJECTS`` (a worker), else in the session's project.
        Each project's monitors run inside ``using(<project>)``, so a monitor
        sees and alerts on its own project's traffic alone. Returns the windows
        processed per monitor, summed over projects."""
        done: dict[str, int] = {m.name: 0 for m in self.config.monitors}
        scope = current_scope()
        if scope is ALL_PROJECTS:
            projects = await asyncio.to_thread(self._projects_with_traffic)
        else:
            projects = [await asyncio.to_thread(self._own_project)]
        for project in projects:
            with using(project):
                for m in self.config.monitors:
                    done[m.name] += await self.check(m)
        return done

    def _projects_with_traffic(self) -> list[str]:
        """Projects with stored spans or online scores: the ones a monitor can
        observe. Both tables lead their keys with the project, so each test
        is one index probe per project."""
        with self.sessions() as session:
            spans = select(TraceSpan.span_id).where(TraceSpan.project_id == Project.id)
            scores = select(OnlineScore.span_id).where(OnlineScore.project_id == Project.id)
            query = (
                select(Project.id).where(or_(spans.exists(), scores.exists())).order_by(Project.id)
            )
            return list(session.scalars(query))

    def _own_project(self) -> str:
        with self.sessions() as session:
            return project_of(session)

    async def check(self, monitor: ScoreMonitor | InputMonitor) -> int:
        lease = await asyncio.to_thread(self._claim, monitor)
        if lease is None:
            return 0
        processed = 0
        try:
            state, start = lease.state, lease.next_start
            while processed < self.config.max_windows_per_check:
                end = start + self.window
                if end + timedelta(seconds=self.config.settle_seconds) > self.now():
                    break
                try:
                    seen = await self._observe(monitor, start, end)
                except ProviderError as exc:
                    await asyncio.to_thread(self._error, lease, f"{exc.kind}: {exc}")
                    log.warning(
                        "drift monitor cannot embed its window; trying again",
                        extra={"monitor": monitor.name, "error": str(exc)},
                    )
                    break
                outcome = await asyncio.to_thread(
                    self._commit, monitor, lease, state=state, start=start, end=end, seen=seen
                )
                if outcome is None:
                    log.info("lost the drift monitor's lease", extra={"monitor": monitor.name})
                    return processed
                processed += 1
                state, start = outcome.state, end
        finally:
            await asyncio.shield(asyncio.to_thread(self._release, lease))
        return processed

    async def _observe(
        self, monitor: ScoreMonitor | InputMonitor, start: datetime, end: datetime
    ) -> Observation:
        if isinstance(monitor, ScoreMonitor):

            def read() -> Moments:
                with self.sessions() as session:
                    return score_moments(session, monitor.evaluator, start, end)

            moments = await asyncio.to_thread(read)
            return Observation(moments.n, moments=moments)

        def texts() -> list[str]:
            with self.sessions() as session:
                return sample_inputs(session, monitor, start, end)

        sample = await asyncio.to_thread(texts)
        if len(sample) < monitor.min_samples:
            return Observation(len(sample))
        embedded = await self.embedders[monitor.name].embed(sample)
        center, n = centroid(embedded.vectors)
        return Observation(n, centroid=center, cost_usd=embedded.usage.cost_usd)

    # Database work, run in threads ------------------------------------------------

    def _claim(self, monitor: ScoreMonitor | InputMonitor) -> Lease | None:
        now = self.now()
        first = (
            window_start(now, self.config.window_seconds) - self.window * monitor.baseline_windows
        )
        with self.sessions() as session:
            lease = claim_monitor(
                session,
                monitor.name,
                monitor.kind,
                self.config.fingerprint(monitor),
                owner=self.owner,
                ttl=self.ttl,
                now=now,
                first_start=first,
            )
            if lease is not None and lease.reconfigured:
                # Settings changed while an alert fired: the alert no longer applies.
                alert = alerts.firing(session, monitor.name)
                if alert is not None:
                    alerts.resolve_alert(
                        session,
                        alert,
                        by="monitor",
                        resolution={"reason": "the monitor was reconfigured"},
                        webhooks=monitor.webhooks,
                        now=now,
                    )
            session.commit()
        return lease

    def _commit(
        self,
        monitor: ScoreMonitor | InputMonitor,
        lease: Lease,
        *,
        state: DetectorState,
        start: datetime,
        end: datetime,
        seen: Observation,
    ) -> Outcome | None:
        now = self.now()
        with self.sessions() as session:
            # The fenced update first: it takes the monitor's row lock, so a
            # manual resolution waits for this window or makes it fail.
            outcome = decide(session, monitor, state=state, start=start, end=end, seen=seen)
            new = outcome.state
            kept = session.execute(
                update(DriftMonitor)
                .where(
                    DriftMonitor.name == monitor.name,
                    DriftMonitor.owner == self.owner,
                    DriftMonitor.fence == lease.fence,
                )
                .values(
                    status=new.status,
                    cusum_hi=new.hi,
                    cusum_lo=new.lo,
                    clear_windows=new.clear,
                    next_start=end,
                    expires_at=now + self.ttl,
                    last_error="",
                    updated_at=now,
                )
                .execution_options(synchronize_session=False)
            ).rowcount  # type: ignore[attr-defined]
            if not kept:
                session.rollback()
                return None
            session.add(DriftWindow(**outcome.window, created_at=now))
            if outcome.event == "fire":
                alerts.open_alert(
                    session,
                    monitor.name,
                    summary=outcome.summary,
                    details=outcome.details,
                    webhooks=monitor.webhooks,
                    now=now,
                )
            elif outcome.event == "resolve":
                alert = alerts.firing(session, monitor.name)
                if alert is not None:
                    alerts.resolve_alert(
                        session,
                        alert,
                        by="monitor",
                        resolution=outcome.details,
                        webhooks=monitor.webhooks,
                        now=now,
                    )
            session.commit()
        project = lease.project
        metrics.DRIFT_WINDOWS.labels(project, monitor.name, outcome.window["status"]).inc()
        metrics.DRIFT_CUSUM.labels(project, monitor.name, "hi").set(new.hi)
        metrics.DRIFT_CUSUM.labels(project, monitor.name, "lo").set(new.lo)
        if outcome.window["z"] is not None:
            metrics.DRIFT_Z.labels(project, monitor.name).set(outcome.window["z"])
        if outcome.event == "fire":
            log.warning(
                "drift alert raised", extra={"monitor": monitor.name, "summary": outcome.summary}
            )
        elif outcome.event == "resolve":
            log.info("drift alert resolved", extra={"monitor": monitor.name})
        return outcome

    def _error(self, lease: Lease, message: str) -> None:
        with self.sessions() as session:
            session.execute(
                update(DriftMonitor)
                .where(DriftMonitor.name == lease.name, DriftMonitor.fence == lease.fence)
                .values(last_error=message[:2000])
                .execution_options(synchronize_session=False)
            )
            session.commit()

    def _release(self, lease: Lease) -> None:
        with self.sessions() as session:
            release_monitor(session, lease, self.owner)
            session.commit()


# Operator actions ------------------------------------------------------------


def resolve_manually(
    session: Session, alert_id: str, config: DriftConfig, note: str, now: datetime
) -> Alert | None:
    """Resolve a firing alert by hand and re-arm its monitor (statistics back to
    zero; the baseline is kept, so a drop that persists alarms again). Bumping
    the fence makes a worker processing the monitor right now lose its lease
    rather than overwrite this. The caller commits."""
    alert = session.get(Alert, alert_id)
    if alert is None or alert.state != "firing":
        return None
    try:
        webhooks: tuple[str, ...] = config.monitor(alert.monitor).webhooks
    except KeyError:
        webhooks = ()
    alerts.resolve_alert(
        session,
        alert,
        by="manual",
        resolution={"note": note[:2000]},
        webhooks=webhooks,
        now=now,
    )
    session.execute(
        update(DriftMonitor)
        .where(DriftMonitor.name == alert.monitor, DriftMonitor.status == "alarm")
        .values(
            status="ok",
            cusum_hi=0.0,
            cusum_lo=0.0,
            clear_windows=0,
            fence=DriftMonitor.fence + 1,
            owner=None,
            expires_at=None,
            updated_at=now,
        )
        .execution_options(synchronize_session=False)
    )
    return alert


def reset(session: Session, name: str, config: DriftConfig, now: datetime) -> bool:
    """Forget a monitor's windows and baseline so it learns again from the
    current window: for a change that is the new normal. A firing alert is
    resolved by hand. The caller commits. Returns False for an unknown monitor."""
    row = session.get(DriftMonitor, (project_of(session), name))
    if row is None:
        return False
    alert = alerts.firing(session, name)
    if alert is not None:
        resolve_manually(session, alert.id, config, "the monitor was reset", now)
    session.execute(delete(DriftWindow).where(DriftWindow.monitor == name))
    session.execute(
        update(DriftMonitor)
        .where(DriftMonitor.name == name)
        .values(
            status="learning",
            next_start=window_start(now, config.window_seconds),
            cusum_hi=0.0,
            cusum_lo=0.0,
            clear_windows=0,
            fence=DriftMonitor.fence + 1,
            owner=None,
            expires_at=None,
            last_error="",
            updated_at=now,
        )
        .execution_options(synchronize_session=False)
    )
    return True


# Status ----------------------------------------------------------------------


def status(session: Session, config: DriftConfig) -> list[dict[str, Any]]:
    """Each configured monitor's state, latest windows and firing alert."""
    out = []
    for m in config.monitors:
        row = session.get(DriftMonitor, (project_of(session), m.name))
        recent = list(
            session.scalars(
                select(DriftWindow)
                .where(DriftWindow.monitor == m.name)
                .order_by(DriftWindow.start.desc())
                .limit(RECENT_WINDOWS)
            )
        )
        alert = alerts.firing(session, m.name)
        baseline = session.scalar(
            select(func.count())
            .select_from(DriftWindow)
            .where(DriftWindow.monitor == m.name, DriftWindow.baseline)
        )
        out.append(
            {
                "monitor": m.name,
                "kind": m.kind,
                "watches": m.evaluator if isinstance(m, ScoreMonitor) else m.model,
                "status": row.status if row else "new",
                "next_window": _iso(as_utc(row.next_start)) if row else None,
                "cusum_hi": row.cusum_hi if row else 0.0,
                "cusum_lo": row.cusum_lo if row else 0.0,
                "h": m.h,
                "baseline_windows": min(int(baseline or 0), m.baseline_windows),
                "last_error": row.last_error if row else "",
                "alert": alert.id if alert else None,
                "windows": [
                    {
                        "start": _iso(as_utc(w.start)),
                        "n": w.n,
                        "value": w.value,
                        "z": w.z,
                        "status": w.status,
                    }
                    for w in recent
                ],
            }
        )
    return out


__all__ = [
    "DetectorState",
    "DriftConfig",
    "DriftWatcher",
    "InputMonitor",
    "InputReference",
    "Moments",
    "ScoreMonitor",
    "ScoreReference",
    "centroid",
    "claim_monitor",
    "cosine_distance",
    "decide",
    "filter_clause",
    "input_reference",
    "reset",
    "resolve_manually",
    "sample_inputs",
    "score_moments",
    "score_reference",
    "status",
    "step",
    "window_start",
]
