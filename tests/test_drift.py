"""Drift monitors: windowed aggregates, the baseline, CUSUM, input centroids,
leases, and the alerts they raise and resolve, end to end through webhooks."""

from __future__ import annotations

import asyncio
import itertools
import json
import math
import random
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Any

import httpx2
import numpy as np
import pytest
from pydantic import ValidationError
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, sessionmaker

from evalkit import drift
from evalkit.alerts import DeliveryPolicy, Dispatcher, WebhookSender, verify_signature
from evalkit.config import Settings
from evalkit.db.models import Alert, AlertDelivery, DriftMonitor, DriftWindow, OnlineScore
from evalkit.drift import (
    DetectorState,
    DriftConfig,
    DriftWatcher,
    InputMonitor,
    Moments,
    ScoreMonitor,
    centroid,
    claim_monitor,
    cosine_distance,
    days_between,
    input_reference,
    sample_inputs,
    score_moments,
    score_reference,
    step,
    window_start,
)
from evalkit.online import SpanFilter
from evalkit.otlp import parse_export
from evalkit.pricing import PriceBook
from evalkit.providers.base import Provider
from evalkit.providers.registry import ProviderRegistry, builtin_providers
from evalkit.redaction import Redactor
from evalkit.traces import Ingestor, TraceConfig
from tests.fake_embeddings import MODEL, FakeEmbedder, bag_of_words, refused
from tests.otlp_payloads import chat_span, export
from tests.test_alerts import PUBLIC, SECRET, Clock, Receiver, hook, public

pytestmark = pytest.mark.anyio

HOUR = 3600
T0 = datetime(2026, 12, 14, tzinfo=UTC)  # a Monday, midnight UTC
WEBHOOKS = {"oncall": hook()}
OPENAI = Settings.from_env({}).price_book().table("openai")


def config(*monitors: dict[str, Any], **kw: Any) -> DriftConfig:
    return DriftConfig.model_validate(
        {
            "monitors": list(monitors) or [score_monitor()],
            "webhooks": {"oncall": {"url": "https://hooks.example.com/evalkit", "secret": SECRET}},
            **kw,
        }
    )


def score_monitor(**kw: Any) -> dict[str, Any]:
    return {
        "kind": "score",
        "name": "helpful_drop",
        "evaluator": "helpful",
        "min_samples": 20,
        # A day of hourly windows keeps these histories short; the default is 72.
        "baseline_windows": 24,
        "webhooks": ["oncall"],
        **kw,
    }


def add_scores(
    sessions: sessionmaker[Session],
    start: datetime,
    values: Sequence[float],
    *,
    evaluator: str = "helpful",
    state: str = "scored",
) -> None:
    """Scores saved through the window that starts at ``start``."""
    step_s = HOUR / (len(values) + 1)
    with sessions() as s:
        for i, v in enumerate(values):
            at = start + timedelta(seconds=(i + 1) * step_s)
            s.add(
                OnlineScore(
                    evaluator=evaluator,
                    day=at.date(),
                    trace_id=f"{int(at.timestamp()):016x}{i:016x}",
                    span_id=f"{i:016x}",
                    state=state,
                    enqueued_at=at - timedelta(seconds=5),
                    fence=1,
                    attempts=1,
                    value=v if state == "scored" else None,
                    detail="",
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    scored_at=at,
                )
            )
        s.commit()


def bernoulli(rng: random.Random, p: float, n: int) -> list[float]:
    return [1.0 if rng.random() < p else 0.0 for _ in range(n)]


def watcher(
    sessions: sessionmaker[Session],
    cfg: DriftConfig,
    clock: Clock,
    *,
    providers: ProviderRegistry | None = None,
    owner: str = "w1",
) -> DriftWatcher:
    return DriftWatcher(sessions, cfg, providers, owner=owner, clock=clock)


def dispatcher(sessions: sessionmaker[Session], receiver: Receiver, clock: Clock) -> Dispatcher:
    sender = WebhookSender(
        resolver=public, transport=httpx2.MockTransport(receiver.handle), clock=clock
    )
    return Dispatcher(sessions, WEBHOOKS, DeliveryPolicy(), owner="w1", sender=sender, clock=clock)


def windows(sessions: sessionmaker[Session], name: str = "helpful_drop") -> list[DriftWindow]:
    with sessions() as s:
        return list(
            s.scalars(
                select(DriftWindow).where(DriftWindow.monitor == name).order_by(DriftWindow.start)
            )
        )


def all_alerts(sessions: sessionmaker[Session]) -> list[Alert]:
    with sessions() as s:
        return list(s.scalars(select(Alert).order_by(Alert.opened_at)))


def at_hour(h: float) -> datetime:
    return T0 + timedelta(hours=h)


# Configuration -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"monitors": [score_monitor(), score_monitor()]}, "repeated: helpful_drop"),
        ({"monitors": [score_monitor(webhooks=["pager"])]}, "unknown webhooks pager"),
        ({"monitors": [score_monitor(min_baseline_windows=30)]}, "must not exceed"),
        ({"webhooks": {"Bad Name": {"url": "https://x.example.com", "secret": SECRET}}}, "match"),
        ({"monitors": [{"kind": "input", "name": "x"}]}, "model"),
        ({"monitors": [{"kind": "latency", "name": "x"}]}, "kind"),
    ],
)
def test_config_validation(change: dict[str, Any], error: str) -> None:
    raw = {
        "monitors": [score_monitor()],
        "webhooks": {"oncall": {"url": "https://hooks.example.com/x", "secret": SECRET}},
        **change,
    }
    with pytest.raises(ValidationError, match=error):
        DriftConfig.model_validate(raw)


def test_fingerprint_covers_statistics_not_notifications() -> None:
    cfg = config()
    m = cfg.monitors[0]
    same = config(score_monitor(webhooks=[], resolve_windows=9))
    assert cfg.fingerprint(m) == same.fingerprint(same.monitors[0])
    for change in ({"k": 0.7}, {"evaluator": "polite"}, {"min_samples": 5}):
        other = config(score_monitor(**change))
        assert cfg.fingerprint(m) != other.fingerprint(other.monitors[0])
    wider = config(window_seconds=7200)
    assert cfg.fingerprint(m) != wider.fingerprint(wider.monitors[0])
    assert cfg.monitor("helpful_drop") is m
    with pytest.raises(KeyError):
        cfg.monitor("missing")


# Windows -----------------------------------------------------------------------


def test_windows_align_to_the_epoch() -> None:
    assert window_start(at_hour(5.5), HOUR) == at_hour(5)
    assert window_start(at_hour(5), HOUR) == at_hour(5)
    assert window_start(at_hour(5.5), 900) == at_hour(5.5)
    assert window_start(datetime(2026, 12, 14, 0, 7, tzinfo=UTC), 600) == datetime(
        2026, 12, 14, 0, 0, tzinfo=UTC
    )
    assert days_between(at_hour(23), at_hour(24)) == [date(2026, 12, 14)]
    assert days_between(at_hour(23), at_hour(25)) == [date(2026, 12, 14), date(2026, 12, 15)]


def test_score_moments_count_only_scored_spans_in_the_window(
    sessions: sessionmaker[Session],
) -> None:
    add_scores(sessions, at_hour(0), [1.0, 0.0, 1.0, 1.0])
    add_scores(sessions, at_hour(0), [0.0] * 3, state="unscorable")
    add_scores(sessions, at_hour(1), [0.0] * 5)
    add_scores(sessions, at_hour(0), [0.0] * 5, evaluator="polite")
    with sessions() as s:
        m = score_moments(s, "helpful", at_hour(0), at_hour(1))
        assert (m.n, m.mean) == (4, 0.75)
        assert m.var == pytest.approx(0.25)  # sum of squared deviations 0.75, over 3
        empty = score_moments(s, "helpful", at_hour(3), at_hour(4))
        assert empty.n == 0
        assert math.isnan(empty.mean)
        one = score_moments(s, "polite", at_hour(0), at_hour(0) + timedelta(minutes=12))
        assert (one.n, one.mean, one.var) == (1, 0.0, 0.0)


# The baseline and the detector -------------------------------------------------


def test_score_reference_by_hand() -> None:
    # Two windows of 4: means 0.5 and 0.7, variance 0.1 each.
    ref = score_reference([Moments(4, 0.5, 0.1), Moments(4, 0.7, 0.1)], min_sd=0.01)
    assert ref.mean == pytest.approx(0.6)
    assert ref.within_var == pytest.approx(0.1)
    # Between-window variance of the means 0.02, expected from sampling 0.1/4 = 0.025.
    assert ref.tau2 == 0.0
    assert (ref.scores, ref.windows) == (8, 2)
    # z of a window of 10 at mean 0.4: -0.2 / sqrt(0.1/10 + 0.1/8).
    assert ref.z(Moments(10, 0.4, 0.1)) == pytest.approx(-0.2 / math.sqrt(0.01 + 0.0125))

    # Means far apart for their size: the excess is between-window variance.
    wide = score_reference(
        [Moments(100, 0.6, 0.04), Moments(100, 0.8, 0.04), Moments(100, 0.7, 0.04)], min_sd=0.01
    )
    assert wide.mean == pytest.approx(0.7)
    assert wide.tau2 == pytest.approx(0.01 - 0.0004)
    scale = math.sqrt(0.04 / 100 + 0.0096 + 0.04 / 300 + 0.0096 / 3)
    assert wide.z(Moments(100, 0.5, 0.04)) == pytest.approx(-0.2 / scale)

    # Identical scores everywhere: the floor keeps z finite.
    flat = score_reference([Moments(50, 1.0, 0.0)] * 3, min_sd=0.05)
    assert flat.within_var == pytest.approx(0.0025)
    one = score_reference([Moments(1, 1.0, 0.0)], min_sd=0.1)
    assert one.within_var == pytest.approx(0.01)
    assert one.tau2 == 0.0


def test_cusum_steps_by_hand() -> None:
    kw: dict[str, Any] = {"k": 0.5, "h": 4.0, "direction": "decrease", "resolve_windows": 2}
    state = DetectorState("ok")
    state, event = step(state, -1.5, **kw)
    assert (state.lo, state.hi, event) == (1.0, 0.0, None)
    state, event = step(state, 0.2, **kw)
    assert state.lo == pytest.approx(0.3)
    state, event = step(state, 2.0, **kw)  # an upward window cannot go below zero
    assert state.lo == 0.0
    for z, lo in ((-2.0, 1.5), (-2.0, 3.0)):
        state, event = step(state, z, **kw)
        assert state.lo == pytest.approx(lo)
        assert event is None
    state, event = step(state, -2.0, **kw)
    assert state.status == "alarm"
    assert state.lo == pytest.approx(4.5)
    assert event == "fire"
    # In alarm: clear windows (no more than k below) count; a bad one resets them.
    state, event = step(state, -0.4, **kw)
    assert (state.clear, event) == (1, None)
    state, event = step(state, -0.6, **kw)
    assert (state.clear, event) == (0, None)
    state, event = step(state, 0.0, **kw)
    state, event = step(state, 3.0, **kw)
    assert (state, event) == (DetectorState("ok"), "resolve")


def test_cusum_directions() -> None:
    kw: dict[str, Any] = {"k": 0.5, "h": 2.0, "resolve_windows": 1}
    up = DetectorState("ok")
    for _ in range(3):
        up, event = step(up, 1.5, direction="increase", **kw)
    assert (up.status, up.hi, up.lo, event) == ("alarm", 3.0, 0.0, "fire")
    # A decrease monitor ignores rises entirely.
    down = DetectorState("ok")
    for _ in range(10):
        down, event = step(down, 3.0, direction="decrease", **kw)
        assert event is None
        assert down.hi == 0.0
    both = DetectorState("ok")
    both, _ = step(both, 1.5, direction="both", **kw)
    both, _ = step(both, -1.5, direction="both", **kw)
    assert (both.hi, both.lo) == (0.0, 1.0)
    both, _ = step(both, -2.0, direction="both", **kw)
    assert both.status == "alarm"
    # Clear in "both" means within k on either side.
    both, event = step(both, 0.7, direction="both", **kw)
    assert event is None
    both, event = step(both, -0.3, direction="both", **kw)
    assert event == "resolve"


def test_hour_to_hour_variation_is_not_read_as_drift() -> None:
    """Stationary traffic whose true rate wanders from hour to hour (sd 0.03, far
    above the sampling noise of 400 scores): with the between-window term the
    detector raises about one false alarm per 400 windows; standardising by
    sampling noise alone raises one every 40 or so."""
    alarms = naive_alarms = windows_seen = 0
    for seed in range(8):
        rng = np.random.default_rng(seed)
        history: list[Moments] = []
        state = naive = DetectorState("ok")
        for _ in range(600):
            draws = rng.random(400) < 0.78 + rng.normal(0, 0.03)
            m = Moments(400, float(draws.mean()), float(draws.var(ddof=1)))
            if len(history) >= 24:
                windows_seen += 1
                ref = score_reference(history[-24:], 0.01)
                kw: dict[str, Any] = {"k": 0.5, "h": 5.0, "direction": "decrease"}
                state, event = step(state, ref.z(m), resolve_windows=3, **kw)
                alarms += event == "fire"
                plain = (m.mean - ref.mean) / math.sqrt(ref.within_var / m.n)
                naive, event = step(naive, plain, resolve_windows=3, **kw)
                naive_alarms += event == "fire"
            if state.status != "alarm":
                history.append(m)
    assert windows_seen == 8 * 576
    assert alarms <= windows_seen / 300
    assert naive_alarms >= windows_seen / 60


def test_input_reference_and_distances() -> None:
    x, y = np.array([1.0, 0.0], np.float32), np.array([0.0, 1.0], np.float32)
    assert cosine_distance(x, x) == pytest.approx(0.0)
    assert cosine_distance(x, y) == pytest.approx(1.0)
    assert cosine_distance(x, np.zeros(2, np.float32)) == 1.0
    c, n = centroid([x * 3, y, np.zeros(2, np.float32), np.array([np.inf, 0], np.float32)])
    assert n == 2
    assert c is not None
    np.testing.assert_allclose(c, [0.5, 0.5])
    assert centroid([np.zeros(2, np.float32)]) == (None, 0)
    # Three windows: two at 0 and one at 90 degrees.
    a = np.array([1.0, 0.0], np.float32)
    b = np.array([0.0, 1.0], np.float32)
    ref = input_reference([(a, 10), (a, 10), (b, 10)], min_sd=1e-4)
    # Leave-one-out distances: a vs (a + b) is 1 - 1/sqrt(2) twice; b vs 2a is 1.
    d1 = 1 - 1 / math.sqrt(2)
    assert ref.mean == pytest.approx((2 * d1 + 1) / 3)
    assert ref.sd == pytest.approx(float(np.std([d1, d1, 1.0], ddof=1)))
    assert ref.distance(a) == pytest.approx(1 - 2 / math.sqrt(5))
    # The z is taken on log(distance + min_sd), against the same windows' logs.
    logs = [math.log(d1 + 1e-4), math.log(d1 + 1e-4), math.log(1 + 1e-4)]
    assert ref.log_mean == pytest.approx(sum(logs) / 3)
    assert ref.log_sd == pytest.approx(float(np.std(logs, ddof=1)))
    assert ref.floor == 1e-4
    assert ref.z(math.exp(ref.log_mean) - 1e-4) == pytest.approx(0.0, abs=1e-12)
    expected = (math.log(0.5 + 1e-4) - ref.log_mean) / (ref.log_sd * math.sqrt(1 + 1 / 3))
    assert ref.z(0.5) == pytest.approx(expected)
    # A tiny negative distance from rounding is read as zero.
    assert ref.z(-1e-17) == ref.z(0.0)
    # Identical windows: the plain spread is floored at min_sd, and the log
    # spread at min_sd / (mean + min_sd), here 1.
    tight = input_reference([(a, 5)] * 4, min_sd=0.01)
    assert tight.mean == pytest.approx(0.0, abs=1e-6)
    assert tight.sd == 0.01
    assert tight.log_mean == pytest.approx(math.log(0.01), abs=1e-4)
    assert tight.log_sd == pytest.approx(1.0, abs=1e-4)
    # So a window that moves away from them stands out without dividing by zero.
    assert tight.z(0.01) == pytest.approx(math.log(2) / math.sqrt(1.25), abs=1e-3)
    assert math.isfinite(tight.z(0.0))


# Score monitors end to end -----------------------------------------------------


def score_traffic(
    sessions: sessionmaker[Session], hours: range, p: float, *, seed: int, n: int = 200
) -> None:
    rng = random.Random(seed)
    for h in hours:
        add_scores(sessions, at_hour(h), bernoulli(rng, p, n))


async def test_a_planted_quality_drop_raises_one_signed_alert_and_resolves(
    sessions: sessionmaker[Session],
) -> None:
    score_traffic(sessions, range(36), 0.8, seed=1)
    score_traffic(sessions, range(36, 48), 0.65, seed=2)  # the drop
    clock = Clock(at_hour(48) + timedelta(minutes=2))
    cfg = config()
    w = watcher(sessions, cfg, clock)
    done = await w.run_once()
    # A new monitor starts 24 windows back: hours 24..47.
    assert done == {"helpful_drop": 24}
    rows = windows(sessions)
    assert [r.start.replace(tzinfo=UTC) for r in rows] == [at_hour(h) for h in range(24, 48)]
    assert [r.status for r in rows[:6]] == ["learning"] * 6
    assert all(r.status == "ok" for r in rows[6:12])
    assert all(r.baseline for r in rows[:6])
    # In control, a window joins the baseline exactly when the sums were at
    # zero before it.
    for before, after in itertools.pairwise(rows[5:12]):
        assert after.baseline == (before.cusum_hi == 0 and before.cusum_lo == 0)
    first_alarm = next(i for i, r in enumerate(rows) if r.status == "alarm")
    # Hour 36 is the first bad window; the sum passes h on the second.
    assert first_alarm == 13
    assert not any(r.baseline for r in rows[first_alarm:])
    assert all(r.status == "alarm" for r in rows[first_alarm:])

    (alert,) = all_alerts(sessions)
    assert (alert.state, alert.monitor) == ("firing", "helpful_drop")
    assert alert.summary.startswith("helpful scores fell to a mean of 0.6")
    assert alert.details["evaluator"] == "helpful"
    assert alert.details["baseline"]["mean"] == pytest.approx(0.8, abs=0.02)
    assert alert.details["cusum_lo"] > 5.0

    # Running again changes nothing: no new window has closed.
    assert await w.run_once() == {"helpful_drop": 0}

    # The notification goes out signed, once.
    receiver = Receiver()
    dispatch = dispatcher(sessions, receiver, clock)
    assert await dispatch.run_once() == 1
    assert await dispatch.run_once() == 0
    (request,) = receiver.requests
    assert request.url.host == PUBLIC
    assert verify_signature(
        SECRET, request.headers["evalkit-signature"], request.content, now=clock()
    )
    body = json.loads(request.content)
    assert body["type"] == "alert.firing"
    assert body["alert"]["id"] == alert.id

    # Quality comes back: three clear windows resolve the alert.
    score_traffic(sessions, range(48, 52), 0.8, seed=3)
    clock.t = (at_hour(52) + timedelta(minutes=2)).timestamp()
    assert await w.run_once() == {"helpful_drop": 4}
    (alert,) = all_alerts(sessions)
    assert alert.state == "resolved"
    assert alert.resolved_by == "monitor"
    assert alert.resolution is not None
    assert abs(alert.resolution["z"]) < 2
    assert windows(sessions)[-1].status == "ok"
    await dispatch.run_once()
    assert [json.loads(r.content)["type"] for r in receiver.requests] == [
        "alert.firing",
        "alert.resolved",
    ]
    with sessions() as s:
        row = s.get(DriftMonitor, ("default", "helpful_drop"))
        assert row is not None
        assert (row.status, row.cusum_lo, row.owner) == ("ok", 0.0, None)
        assert row.next_start.replace(tzinfo=UTC) == at_hour(52)


async def test_windows_wait_for_the_settle_time(sessions: sessionmaker[Session]) -> None:
    score_traffic(sessions, range(10), 0.8, seed=1)
    cfg = config(score_monitor(baseline_windows=4, min_baseline_windows=2), settle_seconds=300)
    clock = Clock(at_hour(10) + timedelta(seconds=299))
    w = watcher(sessions, cfg, clock)
    # Starts at hour 6; hour 9 ended 299 seconds ago, inside the settle time.
    assert await w.run_once() == {"helpful_drop": 3}
    clock.advance(1)
    assert await w.run_once() == {"helpful_drop": 1}


async def test_thin_windows_are_skipped(sessions: sessionmaker[Session]) -> None:
    rng = random.Random(4)
    for h in range(8):
        add_scores(sessions, at_hour(h), bernoulli(rng, 0.8, 5 if h == 5 else 50))
    cfg = config(score_monitor(baseline_windows=8, min_baseline_windows=3))
    clock = Clock(at_hour(8) + timedelta(minutes=5))
    await watcher(sessions, cfg, clock).run_once()
    rows = windows(sessions)
    assert [r.status for r in rows] == ["learning"] * 3 + ["ok", "ok", "skipped", "ok", "ok"]
    skipped = rows[5]
    assert (skipped.n, skipped.baseline, skipped.z) == (5, False, None)


async def test_an_increase_monitor_watches_rises(sessions: sessionmaker[Session]) -> None:
    rng = random.Random(5)
    for h in range(20):
        add_scores(sessions, at_hour(h), bernoulli(rng, 0.1 if h < 14 else 0.3, 200))
    cfg = config(score_monitor(name="toxicity_rise", direction="increase", baseline_windows=12))
    await watcher(sessions, cfg, Clock(at_hour(20) + timedelta(minutes=5))).run_once()
    (alert,) = all_alerts(sessions)
    assert alert.monitor == "toxicity_rise"
    assert "rose to a mean of 0.3" in alert.summary


async def test_one_alert_however_many_workers(sessions: sessionmaker[Session]) -> None:
    score_traffic(sessions, range(30), 0.8, seed=1)
    score_traffic(sessions, range(30, 40), 0.6, seed=2)
    cfg = config()
    clock = Clock(at_hour(40) + timedelta(minutes=5))
    first, second = watcher(sessions, cfg, clock), watcher(sessions, cfg, clock, owner="w2")
    results = await asyncio.gather(first.run_once(), second.run_once())
    assert sorted(r["helpful_drop"] for r in results) == [0, 24]
    assert len(all_alerts(sessions)) == 1
    with sessions() as s:
        assert s.scalar(select(func.count()).select_from(AlertDelivery)) == 1


def test_a_held_lease_is_not_taken_until_it_expires(sessions: sessionmaker[Session]) -> None:
    ttl = timedelta(seconds=60)
    first = at_hour(0)
    with sessions() as s:
        lease = claim_monitor(
            s, "m", "score", "f1", owner="w1", ttl=ttl, now=at_hour(1), first_start=first
        )
        s.commit()
        assert lease is not None
        assert lease.fence == 1
        assert lease.state.status == "learning"
        assert (
            claim_monitor(
                s, "m", "score", "f1", owner="w2", ttl=ttl, now=at_hour(1), first_start=first
            )
            is None
        )
        later = at_hour(1) + timedelta(seconds=61)
        taken = claim_monitor(
            s, "m", "score", "f1", owner="w2", ttl=ttl, now=later, first_start=first
        )
        s.commit()
        assert taken is not None
        assert taken.fence == 2
        assert not taken.reconfigured


async def test_a_worker_that_lost_its_lease_writes_nothing(sessions: sessionmaker[Session]) -> None:
    score_traffic(sessions, range(10), 0.8, seed=1)
    cfg = config(score_monitor(baseline_windows=4, min_baseline_windows=2))
    clock = Clock(at_hour(10) + timedelta(minutes=5))
    w = watcher(sessions, cfg, clock)
    original = w._observe

    async def observe_then_lose(*args: Any) -> Any:
        seen = await original(*args)
        with sessions() as s:  # someone else takes the monitor over meanwhile
            s.execute(update(DriftMonitor).values(fence=DriftMonitor.fence + 1))
            s.commit()
        return seen

    w._observe = observe_then_lose  # type: ignore[method-assign,assignment]
    assert await w.run_once() == {"helpful_drop": 0}
    assert windows(sessions) == []


async def test_reconfiguring_a_monitor_starts_it_over(sessions: sessionmaker[Session]) -> None:
    score_traffic(sessions, range(30), 0.8, seed=1)
    score_traffic(sessions, range(30, 40), 0.55, seed=2)
    clock = Clock(at_hour(40) + timedelta(minutes=5))
    await watcher(sessions, config(), clock).run_once()
    assert all_alerts(sessions)[0].state == "firing"
    # A new threshold: the old windows and the alert no longer apply.
    retuned = config(score_monitor(h=8.0))
    clock.advance(60)
    await watcher(sessions, retuned, clock).run_once()
    # The old alert resolves; relearning from hour 16, the new monitor sees the
    # drop at hour 30 on its own terms and raises its own alert.
    old, new = all_alerts(sessions)
    assert old.state == "resolved"
    assert old.resolution == {"reason": "the monitor was reconfigured"}
    assert new.state == "firing"
    assert new.details["h"] == 8.0
    rows = windows(sessions)
    assert rows[0].start.replace(tzinfo=UTC) == at_hour(16)
    assert rows[0].status == "learning"


async def test_manual_resolution_rearms_and_reset_relearns(sessions: sessionmaker[Session]) -> None:
    score_traffic(sessions, range(30), 0.8, seed=1)
    score_traffic(sessions, range(30, 44), 0.55, seed=2)
    cfg = config()
    clock = Clock(at_hour(40) + timedelta(minutes=5))
    w = watcher(sessions, cfg, clock)
    await w.run_once()
    (alert,) = all_alerts(sessions)
    with sessions() as s:
        assert drift.resolve_manually(s, "missing", cfg, "", clock.now) is None
        done = drift.resolve_manually(s, alert.id, cfg, "known incident", clock.now)
        s.commit()
        assert done is not None
        assert drift.resolve_manually(s, alert.id, cfg, "", clock.now) is None
        row = s.get(DriftMonitor, ("default", "helpful_drop"))
        assert row is not None
        assert (row.status, row.cusum_lo) == ("ok", 0.0)
    (alert,) = all_alerts(sessions)
    assert (alert.resolved_by, alert.resolution) == ("manual", {"note": "known incident"})
    # The drop persists, so the re-armed monitor alarms again.
    clock.t = (at_hour(44) + timedelta(minutes=5)).timestamp()
    await w.run_once()
    alerts_now = all_alerts(sessions)
    assert [a.state for a in alerts_now] == ["resolved", "firing"]
    # Accept the new level: reset forgets the baseline and resolves the alert.
    with sessions() as s:
        assert drift.reset(s, "helpful_drop", cfg, clock.now)
        assert not drift.reset(s, "unknown", cfg, clock.now)
        s.commit()
    assert [a.state for a in all_alerts(sessions)] == ["resolved", "resolved"]
    assert windows(sessions) == []
    with sessions() as s:
        row = s.get(DriftMonitor, ("default", "helpful_drop"))
        assert row is not None
        assert row.status == "learning"
        assert row.next_start.replace(tzinfo=UTC) == at_hour(44)


async def test_status_reports_state_windows_and_alert(sessions: sessionmaker[Session]) -> None:
    cfg = config()
    with sessions() as s:
        (fresh,) = drift.status(s, cfg)
    assert (fresh["status"], fresh["windows"], fresh["alert"]) == ("new", [], None)
    score_traffic(sessions, range(30), 0.8, seed=1)
    score_traffic(sessions, range(30, 40), 0.55, seed=2)
    await watcher(sessions, cfg, Clock(at_hour(40) + timedelta(minutes=5))).run_once()
    with sessions() as s:
        (found,) = drift.status(s, cfg)
    (alert,) = all_alerts(sessions)
    assert found["status"] == "alarm"
    assert found["alert"] == alert.id
    in_baseline = sum(w.baseline for w in windows(sessions))
    assert 12 <= in_baseline < 24
    assert found["watches"] == "helpful"
    assert found["baseline_windows"] == in_baseline
    assert len(found["windows"]) == 12
    assert found["windows"][0]["start"] == "2026-12-15T15:00:00Z"  # hour 39
    assert found["next_window"] == "2026-12-15T16:00:00Z"


async def test_serve_runs_until_stopped(
    sessions: sessionmaker[Session], caplog: pytest.LogCaptureFixture
) -> None:
    score_traffic(sessions, range(4), 0.8, seed=1, n=30)
    cfg = config(score_monitor(baseline_windows=4, min_baseline_windows=2), check_seconds=0.05)
    w = watcher(sessions, cfg, Clock(at_hour(4) + timedelta(minutes=5)))
    calls = 0
    original = w.run_once

    async def flaky() -> dict[str, int]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("database down")
        return await original()

    w.run_once = flaky  # type: ignore[method-assign]
    stop = asyncio.Event()
    task = asyncio.create_task(w.serve(stop))
    for _ in range(100):
        if len(windows(sessions)) == 4:
            break
        await asyncio.sleep(0.02)
    stop.set()
    await task
    assert len(windows(sessions)) == 4
    assert "cannot check drift monitors" in caplog.text


# Input monitors ----------------------------------------------------------------


class FakeRegistry(ProviderRegistry):
    def __init__(self, provider: Provider) -> None:
        self.provider = provider

    def get(self, name: str) -> Provider:
        return self.provider

    def endpoint(self, name: str) -> str | None:
        return None


BILLING = ["refund", "invoice", "charge", "payment", "billing", "receipt", "card"]
SHIPPING = ["parcel", "courier", "tracking", "delivery", "warehouse", "address", "shipping"]


def question(rng: random.Random, words: list[str]) -> str:
    return " ".join(rng.choice(words) for _ in range(6)) + " please help"


def ingest_questions(
    sessions: sessionmaker[Session], hours: range, mix: float, *, per_hour: int = 40, seed: int = 0
) -> None:
    """``per_hour`` chat spans each hour; a share ``mix`` ask about shipping."""
    rng = random.Random(seed)
    clock_end = at_hour(hours.stop + 1).timestamp()
    ing = Ingestor(sessions, TraceConfig(), Redactor(), clock=lambda: clock_end)
    spans = []
    for h in hours:
        for i in range(per_hour):
            words = SHIPPING if rng.random() < mix else BILLING
            start = at_hour(h) + timedelta(seconds=i * (HOUR / per_hour))
            spans.append(
                chat_span(
                    h * 1000 + i + 1,
                    h * 1000 + i + 1,
                    question=question(rng, words),
                    start_ns=int(start.timestamp() * 1e9),
                )
            )
    result = ing.ingest(parse_export(json.dumps(export(*spans))))
    assert result.stored == len(spans)


def input_monitor(**kw: Any) -> dict[str, Any]:
    return {
        "kind": "input",
        "name": "topics",
        "model": MODEL,
        "sample_size": 30,
        "min_samples": 20,
        "baseline_windows": 12,
        "webhooks": ["oncall"],
        **kw,
    }


async def test_input_drift_is_caught_from_centroids(sessions: sessionmaker[Session]) -> None:
    ingest_questions(sessions, range(20), 0.1, seed=1)
    ingest_questions(sessions, range(20, 24), 0.9, seed=2)
    fake = FakeEmbedder(OPENAI)
    cfg = config(input_monitor())
    clock = Clock(at_hour(24) + timedelta(minutes=5))
    w = watcher(sessions, cfg, clock, providers=FakeRegistry(fake))
    assert await w.run_once() == {"topics": 12}
    rows = windows(sessions, "topics")
    assert [r.n for r in rows] == [30] * 12
    assert all(r.centroid is not None and r.dims == 64 for r in rows)
    assert [r.status for r in rows[:6]] == ["learning"] * 6
    assert all(r.status == "ok" for r in rows[6:8])
    assert rows[8].status == "alarm"  # hour 20: most questions are about shipping now
    assert rows[8].value is not None
    assert rows[7].value is not None
    assert rows[8].value > 3 * rows[7].value
    assert sum(r.cost_usd for r in rows) > 0
    (alert,) = all_alerts(sessions)
    assert alert.monitor == "topics"
    assert alert.summary.startswith("inputs moved")
    # 30 texts a window; a question asked twice is embedded once.
    assert 12 * 30 - 10 <= len(fake.texts) <= 12 * 30
    assert len(set(fake.texts)) == len(fake.texts)


async def test_input_samples_are_deterministic_and_filtered(
    sessions: sessionmaker[Session],
) -> None:
    ingest_questions(sessions, range(2), 0.5, seed=3)
    monitor = InputMonitor.model_validate(input_monitor(sample_size=10))
    with sessions() as s:
        first = sample_inputs(s, monitor, at_hour(0), at_hour(1))
        assert len(first) == 10
        assert sample_inputs(s, monitor, at_hour(0), at_hour(1)) == first
        # Another monitor name draws another sample.
        other = monitor.model_copy(update={"name": "topics_b"})
        assert sample_inputs(s, other, at_hour(0), at_hour(1)) != first
        big = monitor.model_copy(update={"sample_size": 1000})
        assert len(sample_inputs(s, big, at_hour(0), at_hour(2))) == 80
        for f, n in (
            (SpanFilter(models=["claude-sonnet-*"]), 40),
            (SpanFilter(models=["gpt-*"]), 0),
            (SpanFilter(names=["chat claude"], operations=["chat"]), 40),
            (SpanFilter(names=["chat*"], services=["support-bot"], statuses=["unset"]), 40),
            (SpanFilter(services=["billing"]), 0),
            (SpanFilter(attributes={"gen_ai.provider.name": "anthropic"}), 40),
            (SpanFilter(attributes={"gen_ai.provider.name": "openai"}), 0),
        ):
            filtered = big.model_copy(update={"filter": f})
            assert len(sample_inputs(s, filtered, at_hour(0), at_hour(1))) == n, f


async def test_embedding_failures_are_retried_later(sessions: sessionmaker[Session]) -> None:
    ingest_questions(sessions, range(4), 0.1, seed=1)
    fake = FakeEmbedder(OPENAI)
    fake.failures.append(refused())
    cfg = config(input_monitor(baseline_windows=4, min_baseline_windows=3))
    clock = Clock(at_hour(4) + timedelta(minutes=5))
    w = watcher(sessions, cfg, clock, providers=FakeRegistry(fake))
    assert await w.run_once() == {"topics": 0}
    with sessions() as s:
        row = s.get(DriftMonitor, ("default", "topics"))
        assert row is not None
        assert "bad request" in row.last_error
        assert row.owner is None
        (found,) = drift.status(s, cfg)
        assert "bad request" in found["last_error"]
    assert await w.run_once() == {"topics": 4}
    with sessions() as s:
        row = s.get(DriftMonitor, ("default", "topics"))
        assert row is not None
        assert row.last_error == ""


async def test_input_windows_without_enough_inputs_are_skipped(
    sessions: sessionmaker[Session],
) -> None:
    ingest_questions(sessions, range(2), 0.1, per_hour=5, seed=1)
    fake = FakeEmbedder(OPENAI, vectorize=lambda t: [0.0] * 8)
    cfg = config(input_monitor(baseline_windows=4, min_baseline_windows=3, min_samples=4))
    w = watcher(
        sessions, cfg, Clock(at_hour(4) + timedelta(minutes=5)), providers=FakeRegistry(fake)
    )
    await w.run_once()
    rows = windows(sessions, "topics")
    # Hours 0-1: five inputs, but all embed to zero vectors; hours 2-3: none at all.
    assert [(r.n, r.status) for r in rows] == [(0, "skipped")] * 4
    assert len(fake.texts) == 10


def test_an_input_monitor_needs_providers(sessions: sessionmaker[Session]) -> None:
    with pytest.raises(ValueError, match="needs a provider registry"):
        watcher(sessions, config(input_monitor()), Clock())
    no_key = ProviderRegistry(builtin_providers(None, None), PriceBook())
    from evalkit.errors import InvalidInputError

    with pytest.raises(InvalidInputError, match="provider openai"):
        watcher(sessions, config(input_monitor()), Clock(), providers=no_key)


def test_bag_of_words_vectors_separate_the_topics() -> None:
    """The fake embedding the input tests rely on: topics are far apart."""
    rng = random.Random(0)
    billing = centroid(
        [np.array(bag_of_words(question(rng, BILLING)), np.float32) for _ in range(50)]
    )
    shipping = centroid(
        [np.array(bag_of_words(question(rng, SHIPPING)), np.float32) for _ in range(50)]
    )
    assert billing[0] is not None
    assert shipping[0] is not None
    assert cosine_distance(billing[0], shipping[0]) > 0.5


# Configuration from the environment, the CLI and the services ------------------

ONLINE_TOML = (
    "[online]\n[[online.evaluators]]\nname = 'helpful'\nsample_rate = 0.1\n"
    "daily_budget_usd = 3\nscorer = { type = 'regex', pattern = 'ship' }\n"
)
DRIFT_TOML = """
[drift]
window_seconds = 1800
[drift.webhooks.oncall]
url = "https://hooks.example.com/evalkit"
secret_env = "ONCALL_SECRET"
headers = { X-Team = "ml" }
[drift.delivery]
max_attempts = 4
[[drift.monitors]]
kind = "score"
name = "helpful_drop"
evaluator = "helpful"
webhooks = ["oncall"]
"""


def env_files(tmp_path: Any, drift_toml: str = DRIFT_TOML) -> dict[str, str]:
    online = tmp_path / "online.toml"
    online.write_text(ONLINE_TOML)
    path = tmp_path / "drift.toml"
    path.write_text(drift_toml)
    return {
        "EVALKIT_ONLINE_FILE": str(online),
        "EVALKIT_DRIFT_FILE": str(path),
        "ONCALL_SECRET": SECRET,
    }


def test_drift_settings_from_the_environment(tmp_path: Any) -> None:
    from evalkit.config import ConfigError

    env = env_files(tmp_path)
    settings = Settings.from_env(env)
    d = settings.drift
    assert d.window_seconds == 1800
    assert d.delivery.max_attempts == 4
    assert d.webhooks["oncall"].secret.get_secret_value() == SECRET
    assert d.webhooks["oncall"].headers == {"X-Team": "ml"}
    (m,) = d.monitors
    assert isinstance(m, ScoreMonitor)
    assert m.evaluator == "helpful"
    # The secret file convention works too.
    secret_file = tmp_path / "secret"
    secret_file.write_text(SECRET + "\n")
    env_file = {**env, "ONCALL_SECRET_FILE": str(secret_file)}
    del env_file["ONCALL_SECRET"]
    assert Settings.from_env(env_file).drift.webhooks["oncall"].secret.get_secret_value() == SECRET

    without = {k: v for k, v in env.items() if k != "ONCALL_SECRET"}
    with pytest.raises(ConfigError, match="set ONCALL_SECRET or ONCALL_SECRET_FILE"):
        Settings.from_env(without)
    for bad, error in (
        (DRIFT_TOML.replace('secret_env = "ONCALL_SECRET"', 'secret = "x"'), "secret_env, the"),
        (DRIFT_TOML.replace('secret_env = "ONCALL_SECRET"\n', ""), "secret_env is required"),
        (DRIFT_TOML.replace('evaluator = "helpful"', 'evaluator = "polite"'), "not an online"),
        ("[drift]\nwebhooks = 3\n", "table of webhook tables"),
        ("[drift]\n[drift.webhooks]\noncall = 3\n", "must be a table"),
    ):
        with pytest.raises(ConfigError, match=error):
            Settings.from_env(env_files(tmp_path, bad))


def cli(sessions: sessionmaker[Session], tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Run the CLI on the test database with the drift settings of ``env_files``."""
    import io

    from evalkit.cli import main

    db = str(sessions.kw["bind"].url)
    for key, value in env_files(tmp_path).items():
        monkeypatch.setenv(key, value)

    def run(*argv: str) -> tuple[int, str]:
        out = io.StringIO()
        code = main(["--database-url", db, *argv], out=out)
        return code, out.getvalue()

    return run


def plant_half_hour_drop(sessions: sessionmaker[Session], tmp_path: Any) -> None:
    """Forty half-hour windows of scores, the last ten lower, processed."""
    rng = random.Random(1)
    with sessions() as s:
        for h in range(40):
            p = 0.8 if h < 30 else 0.55
            for i, v in enumerate(bernoulli(rng, p, 100)):
                at = at_hour(h / 2) + timedelta(seconds=10 + i * 15)
                s.add(
                    OnlineScore(
                        evaluator="helpful",
                        day=at.date(),
                        trace_id=f"{h:016x}{i:016x}",
                        span_id=f"{i:016x}",
                        state="scored",
                        enqueued_at=at,
                        fence=1,
                        attempts=1,
                        value=v,
                        detail="",
                        input_tokens=0,
                        output_tokens=0,
                        cost_usd=0.0,
                        scored_at=at,
                    )
                )
        s.commit()
    cfg = Settings.from_env(env_files(tmp_path)).drift
    clock = Clock(at_hour(20) + timedelta(minutes=5))
    asyncio.run(watcher(sessions, cfg, clock).run_once())


def test_cli_drift_status_and_alert_list(
    sessions: sessionmaker[Session], tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = cli(sessions, tmp_path, monkeypatch)
    code, text = run("drift", "status")
    assert code == 0
    assert "helpful_drop (score of helpful): new" in text
    assert run("drift", "reset", "helpful_drop")[0] == 2  # nothing processed yet
    assert run("alerts", "list") == (0, "no alerts\n")
    plant_half_hour_drop(sessions, tmp_path)
    code, text = run("drift", "status")
    assert code == 0
    assert ": alarm; alert " in text
    assert "cusum     hi 0.00" in text
    code, text = run("drift", "status", "--json")
    (record,) = json.loads(text)
    assert record["status"] == "alarm"
    code, text = run("alerts", "list")
    (alert,) = all_alerts(sessions)
    assert code == 0
    assert alert.id in text
    assert "notifications: 1 pending" in text
    code, text = run("alerts", "list", "--all", "--json")
    (listed,) = json.loads(text)
    assert listed["id"] == alert.id
    assert listed["deliveries"] == {"pending": 1}


def test_cli_silences_resolution_and_reset(
    sessions: sessionmaker[Session], tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = cli(sessions, tmp_path, monkeypatch)
    plant_half_hour_drop(sessions, tmp_path)
    (alert,) = all_alerts(sessions)
    code, text = run("alerts", "silence", "helpful*", "--for", "2h", "--reason", "deploy")
    assert code == 0
    assert text.startswith("silence ")
    silence_id = text.split()[1].rstrip(":")
    code, text = run("alerts", "silences")
    assert silence_id in text
    assert "helpful*" in text
    assert "deploy" in text
    (row,) = json.loads(run("alerts", "silences", "--json")[1])
    assert row["id"] == silence_id
    assert run("alerts", "silence", "Bad Pattern", "--for", "1h")[0] == 2
    assert run("alerts", "silence", "x", "--for", "soon")[0] == 2
    assert run("alerts", "unsilence", silence_id) == (0, f"silence {silence_id} lifted\n")
    assert run("alerts", "unsilence", silence_id)[0] == 2
    assert run("alerts", "silences") == (0, "no active silences\n")

    code, text = run("alerts", "resolve", alert.id, "--note", "rolled back")
    assert (code, text) == (0, f"alert {alert.id} resolved; monitor helpful_drop re-armed\n")
    assert run("alerts", "resolve", alert.id)[0] == 2
    code, text = run("alerts", "list", "--all")
    assert "(manual)" in text
    assert "notifications: 2 pending" in text
    assert run("drift", "reset", "helpful_drop") == (
        0,
        "monitor helpful_drop reset; it learns a new baseline from now\n",
    )


def test_cli_without_monitors(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import io

    from evalkit.cli import main

    monkeypatch.delenv("EVALKIT_DRIFT_FILE", raising=False)
    db = f"sqlite:///{tmp_path / 'cli.db'}"
    assert main(["--database-url", db, "drift", "status"], out=io.StringIO()) == 2


def test_worker_refuses_an_input_monitor_on_an_unconfigured_provider(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io

    from evalkit.cli import main

    toml = DRIFT_TOML + (
        "[[drift.monitors]]\nkind = 'input'\nname = 'topics'\nprovider = 'nowhere'\n"
        "model = 'text-embedding-3-small'\n"
    )
    for key, value in env_files(tmp_path, toml).items():
        monkeypatch.setenv(key, value)
    db = f"sqlite:///{tmp_path / 'cli.db'}"
    assert main(["--database-url", db, "worker", "--runs", "1"], out=io.StringIO()) == 2


async def test_the_service_runs_drift_monitors_and_sends_alerts(
    sessions: sessionmaker[Session], tmp_path: Any
) -> None:
    from evalkit.api import create_app
    from tests.fake_anthropic import FakeAnthropic

    env = env_files(tmp_path, DRIFT_TOML.replace("window_seconds = 1800", "window_seconds = 3600"))
    settings = Settings.from_env(
        {**env, "EVALKIT_MAX_ACTIVE_RUNS": "1", "EVALKIT_WORKER_POLL_SECONDS": "0.05"}
    )
    app = create_app(settings, sessions=sessions, claude=FakeAnthropic().client())
    worker = app.state.services.worker
    assert worker.drift is not None
    assert worker.alerts is not None
    score_traffic(sessions, range(30), 0.8, seed=1)
    score_traffic(sessions, range(30, 40), 0.55, seed=2)
    clock = Clock(at_hour(40) + timedelta(minutes=5))
    worker.drift.clock = clock
    receiver = Receiver()
    worker.alerts.clock = clock
    worker.alerts.sender = WebhookSender(
        resolver=public, transport=httpx2.MockTransport(receiver.handle), clock=clock
    )
    worker.alerts.policy = DeliveryPolicy(poll_seconds=0.05)
    async with app.router.lifespan_context(app):
        for _ in range(250):
            if receiver.requests:
                break
            await asyncio.sleep(0.02)
    (request,) = receiver.requests
    assert json.loads(request.content)["type"] == "alert.firing"
    assert request.headers["x-team"] == "ml"
