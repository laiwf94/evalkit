"""Drift monitors and alerts on PostgreSQL: SKIP LOCKED delivery claims by
concurrent dispatchers, one firing alert however many processes open it, and
several workers racing for the same monitor's windows."""

from __future__ import annotations

import asyncio
import json
import random
import threading
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx2
import pytest
from sqlalchemy import Engine, delete, func, select
from sqlalchemy.orm import Session, sessionmaker

from evalkit.alerts import (
    DeliveryPolicy,
    Dispatcher,
    WebhookSender,
    claim_deliveries,
    open_alert,
    verify_signature,
)
from evalkit.db import make_engine, make_session_factory
from evalkit.db.models import (
    Alert,
    AlertDelivery,
    DriftMonitor,
    DriftWindow,
    OnlineScore,
)
from evalkit.drift import DriftConfig, DriftWatcher

pytestmark = [pytest.mark.e2e, pytest.mark.anyio]

T0 = datetime(2026, 12, 14, tzinfo=UTC)
SECRET = "whsec-0123456789abcdef"


@pytest.fixture(scope="module")
def pg(postgres_url: str) -> Iterator[Engine]:
    engine = make_engine(postgres_url)
    yield engine
    engine.dispose()


@pytest.fixture
def sessions(pg: Engine) -> sessionmaker[Session]:
    return make_session_factory(pg)


def unique(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def forget(sessions: sessionmaker[Session], monitors: list[str], evaluator: str = "") -> None:
    with sessions() as s:
        s.execute(delete(Alert).where(Alert.monitor.in_(monitors)))
        s.execute(delete(DriftWindow).where(DriftWindow.monitor.in_(monitors)))
        s.execute(delete(DriftMonitor).where(DriftMonitor.name.in_(monitors)))
        if evaluator:
            s.execute(delete(OnlineScore).where(OnlineScore.evaluator == evaluator))
        s.commit()


def test_one_firing_alert_when_many_processes_open_it(sessions: sessionmaker[Session]) -> None:
    monitor = unique("race")
    barrier = threading.Barrier(8)
    opened: list[str] = []

    def attempt() -> None:
        with sessions() as s:
            barrier.wait()
            alert = open_alert(s, monitor, summary="drop", details={}, webhooks=("oncall",), now=T0)
            s.commit()
            if alert is not None:
                opened.append(alert.id)

    threads = [threading.Thread(target=attempt) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    try:
        assert len(opened) == 1
        with sessions() as s:
            assert s.scalar(select(func.count()).where(Alert.monitor == monitor)) == 1
            assert (
                s.scalar(
                    select(func.count())
                    .select_from(AlertDelivery)
                    .where(AlertDelivery.alert_id == opened[0])
                )
                == 1
            )
    finally:
        forget(sessions, [monitor])


def test_dispatchers_claim_disjoint_deliveries(sessions: sessionmaker[Session]) -> None:
    monitors = [unique("claims") for _ in range(60)]
    with sessions() as s:
        for m in monitors:
            open_alert(s, m, summary="x", details={}, webhooks=("a", "b"), now=T0)
        s.commit()
        ours = set(
            s.scalars(
                select(AlertDelivery.id)
                .join(Alert, Alert.id == AlertDelivery.alert_id)
                .where(Alert.monitor.in_(monitors))
            )
        )
    assert len(ours) == 120
    barrier = threading.Barrier(6)
    claimed: list[list[str]] = []

    def take(owner: str) -> None:
        got: list[str] = []
        barrier.wait()
        while True:
            with sessions() as s:
                batch = claim_deliveries(
                    s, owner, 7, ttl=timedelta(minutes=1), now=T0 + timedelta(seconds=1)
                )
                s.commit()
            if not batch:
                break
            got.extend(c.id for c in batch)
        claimed.append(got)

    threads = [threading.Thread(target=take, args=(f"w{i}",)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    try:
        everything = [d for batch in claimed for d in batch if d in ours]
        assert len(everything) == len(set(everything)) == 120
        assert sum(1 for batch in claimed if batch) > 1
    finally:
        forget(sessions, monitors)


async def test_racing_workers_process_each_window_once(sessions: sessionmaker[Session]) -> None:
    name = unique("drop")
    evaluator = unique("helpful")
    rng = random.Random(9)
    with sessions() as s:
        for h in range(40):
            p = 0.8 if h < 30 else 0.55
            for i in range(150):
                at = T0 + timedelta(hours=h, seconds=10 + i * 20)
                s.add(
                    OnlineScore(
                        evaluator=evaluator,
                        day=at.date(),
                        trace_id=f"{h:016x}{i:016x}",
                        span_id=f"{i:016x}",
                        state="scored",
                        enqueued_at=at,
                        fence=1,
                        attempts=1,
                        value=1.0 if rng.random() < p else 0.0,
                        detail="",
                        input_tokens=0,
                        output_tokens=0,
                        cost_usd=0.0,
                        scored_at=at,
                    )
                )
        s.commit()
    cfg = DriftConfig.model_validate(
        {
            "monitors": [
                {
                    "kind": "score",
                    "name": name,
                    "evaluator": evaluator,
                    # Starts 24 windows back (the default is 72): hours 16..39.
                    "baseline_windows": 24,
                    "webhooks": ["oncall"],
                }
            ],
            "webhooks": {"oncall": {"url": "https://hooks.example.com/x", "secret": SECRET}},
            "max_windows_per_check": 5,
        }
    )
    now = (T0 + timedelta(hours=40, minutes=5)).timestamp()
    workers = [
        DriftWatcher(sessions, cfg, None, owner=f"w{i}", clock=lambda: now) for i in range(4)
    ]
    try:
        # Small batches, so the lease passes between workers as they race.
        for _ in range(10):
            await asyncio.gather(*(w.run_once() for w in workers))
        with sessions() as s:
            starts = list(
                s.scalars(
                    select(DriftWindow.start)
                    .where(DriftWindow.monitor == name)
                    .order_by(DriftWindow.start)
                )
            )
            assert starts == [T0 + timedelta(hours=h) for h in range(16, 40)]
            (alert,) = s.scalars(select(Alert).where(Alert.monitor == name))
            assert alert.state == "firing"
            row = s.get(DriftMonitor, ("default", name))
            assert row is not None
            assert (row.status, row.owner) == ("alarm", None)

        requests: list[httpx2.Request] = []

        def handle(request: httpx2.Request) -> httpx2.Response:
            requests.append(request)
            return httpx2.Response(204)

        async def public(host: str, port: int) -> list[str]:
            return ["93.184.216.34"]

        dispatch = Dispatcher(
            sessions,
            cfg.webhooks,
            DeliveryPolicy(),
            owner="d1",
            sender=WebhookSender(
                resolver=public, transport=httpx2.MockTransport(handle), clock=lambda: now
            ),
            clock=lambda: now,
        )
        await dispatch.run_once()
        ours: list[Any] = [r for r in requests if json.loads(r.content)["alert"]["monitor"] == name]
        (request,) = ours
        assert verify_signature(
            SECRET, request.headers["evalkit-signature"], request.content, now=now
        )
    finally:
        forget(sessions, [name], evaluator)
