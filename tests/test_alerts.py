"""Alerts: one per incident, an outbox of signed webhook deliveries, retries,
ordering, silences and fenced claims. tests/e2e/test_drift_postgres.py runs the
claims and the unique open alert against concurrent workers on PostgreSQL."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx2
import pytest
from pydantic import ValidationError
from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from evalkit import alerts
from evalkit.alerts import (
    DeliveryPolicy,
    Dispatcher,
    Webhook,
    WebhookSender,
    add_silence,
    claim_deliveries,
    finish_delivery,
    lift_silence,
    open_alert,
    resolve_alert,
    sign,
    signature_header,
    silence_matches,
    verify_signature,
)
from evalkit.db.models import Alert, AlertDelivery

pytestmark = pytest.mark.anyio

T0 = datetime(2026, 12, 14, 9, 0, tzinfo=UTC)
SECRET = "whsec-0123456789abcdef"
PUBLIC = "93.184.216.34"


class Clock:
    def __init__(self, at: datetime = T0) -> None:
        self.t = at.timestamp()

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds

    @property
    def now(self) -> datetime:
        return datetime.fromtimestamp(self.t, UTC)


class Receiver:
    """A webhook endpoint: answers with ``statuses`` in turn (then 200) and
    records every request."""

    def __init__(self, *statuses: int | Exception, headers: dict[str, str] | None = None) -> None:
        self.statuses = list(statuses)
        self.headers = headers or {}
        self.requests: list[httpx2.Request] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if self.statuses:
            answer = self.statuses.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return httpx2.Response(answer, headers=self.headers, text="no")
        return httpx2.Response(200, text="ok")

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests]


async def public(host: str, port: int) -> list[str]:
    return [PUBLIC]


def hook(url: str = "https://hooks.example.com/evalkit", **kw: Any) -> Webhook:
    return Webhook.model_validate({"url": url, "secret": SECRET, **kw})


def dispatcher(
    sessions: sessionmaker[Session],
    receiver: Receiver,
    clock: Clock,
    *,
    webhooks: dict[str, Webhook] | None = None,
    resolver: Callable[[str, int], Any] = public,
    owner: str = "w1",
    **policy: Any,
) -> Dispatcher:
    sender = WebhookSender(
        resolver=resolver, transport=httpx2.MockTransport(receiver.handle), clock=clock
    )
    return Dispatcher(
        sessions,
        webhooks if webhooks is not None else {"oncall": hook()},
        DeliveryPolicy(**{"backoff_seconds": 10.0, **policy}),
        owner=owner,
        sender=sender,
        clock=clock,
    )


def raise_alert(
    sessions: sessionmaker[Session],
    monitor: str = "quality",
    webhooks: tuple[str, ...] = ("oncall",),
    at: datetime = T0,
) -> Alert | None:
    with sessions() as s:
        alert = open_alert(
            s,
            monitor,
            summary="helpful scores fell to a mean of 0.610",
            details={"z": -4.2},
            webhooks=webhooks,
            now=at,
        )
        s.commit()
        if alert is not None:
            s.refresh(alert)
            s.expunge(alert)
        return alert


def resolve(sessions: sessionmaker[Session], monitor: str, at: datetime) -> bool:
    with sessions() as s:
        alert = alerts.firing(s, monitor)
        assert alert is not None
        done = resolve_alert(
            s, alert, by="monitor", resolution={"z": 0.1}, webhooks=("oncall",), now=at
        )
        s.commit()
        return done


def deliveries(sessions: sessionmaker[Session]) -> list[AlertDelivery]:
    with sessions() as s:
        return list(s.scalars(select(AlertDelivery).order_by(AlertDelivery.created_at)))


# Signatures --------------------------------------------------------------------


def test_signature_is_hmac_sha256_over_timestamp_and_body() -> None:
    import hashlib
    import hmac

    body = b'{"type":"alert.firing"}'
    want = hmac.new(SECRET.encode(), b"1765800000." + body, hashlib.sha256).hexdigest()
    assert sign(SECRET, 1_765_800_000, body) == want
    assert signature_header(SECRET, 1_765_800_000, body) == f"t=1765800000,v1={want}"


def test_verify_signature() -> None:
    body = b'{"a":1}'
    header = signature_header(SECRET, 1000, body)
    assert verify_signature(SECRET, header, body, now=1000)
    assert verify_signature(SECRET, header, body, now=1300)
    # Too old, or from the future beyond the tolerance: a replay.
    assert not verify_signature(SECRET, header, body, now=1301)
    assert not verify_signature(SECRET, header, body, now=699)
    assert verify_signature(SECRET, header, body, now=2000, tolerance=1000)
    # Tampered body, wrong secret.
    assert not verify_signature(SECRET, header, b'{"a":2}', now=1000)
    assert not verify_signature("another-secret-value", header, body, now=1000)
    # Rotation: the receiver accepts either secret; the sender may send both.
    assert verify_signature(["old-secret-0123456789", SECRET], header, body, now=1000)
    both = header + ",v1=" + sign("old-secret-0123456789", 1000, body)
    assert verify_signature("old-secret-0123456789", both, body, now=1000)


@pytest.mark.parametrize(
    "header",
    ["", "t=1000", "v1=abc", "t=abc,v1=abc", "t=1000,v1", "t=-5,v1=00", "t=1" + "0" * 13 + ",v1=0"],
)
def test_verify_signature_refuses_malformed_headers(header: str) -> None:
    assert not verify_signature(SECRET, header, b"{}", now=1000)


def test_verify_signature_uses_the_clock_by_default() -> None:
    import time

    now = int(time.time())
    assert verify_signature(SECRET, signature_header(SECRET, now, b"x"), b"x")


# Configuration -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("spec", "error"),
    [
        ({"url": "ftp://x.example.com"}, "http or https"),
        ({"url": "https:///nohost"}, "must have a host"),
        ({"url": "https://u:p@x.example.com"}, "credentials"),
        ({"url": "https://x.example.com/#frag"}, "fragment"),
        ({"secret": "short"}, "at least 16"),
        ({"headers": {"Evalkit-Signature": "x"}}, "not allowed"),
        ({"headers": {"Content-Type": "text/plain"}}, "not allowed"),
        ({"headers": {"bad header": "x"}}, "not allowed"),
    ],
)
def test_webhook_validation(spec: dict[str, Any], error: str) -> None:
    raw = {"url": "https://x.example.com/hook", "secret": SECRET, **spec}
    with pytest.raises(ValidationError, match=error):
        Webhook.model_validate(raw)


def test_backoff_doubles_with_jitter_and_honours_retry_after() -> None:
    policy = DeliveryPolicy(backoff_seconds=10, max_backoff_seconds=100)
    waits = [policy.delay("d1", n) for n in range(1, 6)]
    for n, wait in enumerate(waits, start=1):
        base = min(100.0, 10 * 2 ** (n - 1))
        assert base / 2 <= wait < base or wait == 100.0
    # The same delivery and attempt always wait the same; another delivery differs.
    assert policy.delay("d1", 3) == waits[2]
    assert policy.delay("d2", 3) != waits[2]
    assert policy.delay("d1", 1, retry_after=60) == 60
    assert policy.delay("d1", 1, retry_after=600) == 100


# Raising and resolving ---------------------------------------------------------


def test_one_firing_alert_per_monitor(sessions: sessionmaker[Session]) -> None:
    first = raise_alert(sessions, webhooks=("oncall", "chat"))
    assert first is not None
    assert first.state == "firing"
    assert raise_alert(sessions) is None
    # Another monitor is independent.
    assert raise_alert(sessions, monitor="inputs") is not None
    rows = deliveries(sessions)
    assert sorted((d.webhook, d.event) for d in rows if d.alert_id == first.id) == [
        ("chat", "alert.firing"),
        ("oncall", "alert.firing"),
    ]
    body = json.loads(rows[0].body)
    assert body["type"] == "alert.firing"
    assert body["project"] == "default"
    assert body["alert"]["monitor"] == "quality"
    assert body["alert"]["details"] == {"z": -4.2}
    assert body["alert"]["opened_at"] == "2026-12-14T09:00:00Z"


def test_unique_open_key_holds_without_the_check(
    sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two openers that both saw no firing alert: the second insert fails on the
    unique key inside a savepoint, and the caller's other writes survive."""
    raise_alert(sessions)
    monkeypatch.setattr(alerts, "firing", lambda session, monitor: None)
    with sessions() as s:
        kept = add_silence(s, "other", timedelta(hours=1), "written first", T0)
        again = open_alert(s, "quality", summary="again", details={}, webhooks=("oncall",), now=T0)
        assert again is None
        s.commit()
        assert s.scalar(select(Alert).where(Alert.summary == "again")) is None
        assert [x.id for x in alerts.active_silences(s, T0)] == [kept.id]
    assert len(deliveries(sessions)) == 1


def test_resolution_queues_resolved_notifications_and_allows_a_new_alert(
    sessions: sessionmaker[Session],
) -> None:
    first = raise_alert(sessions)
    assert first is not None
    assert resolve(sessions, "quality", T0 + timedelta(hours=3))
    with sessions() as s:
        row = s.get(Alert, first.id)
        assert row is not None
        assert (row.state, row.open_key, row.resolved_by) == ("resolved", None, "monitor")
        # Resolving twice does nothing.
        assert not resolve_alert(s, row, by="manual", resolution={}, webhooks=("oncall",), now=T0)
    events = [json.loads(d.body) for d in deliveries(sessions)]
    assert [e["type"] for e in events] == ["alert.firing", "alert.resolved"]
    assert events[1]["alert"]["resolved_at"] == "2026-12-14T12:00:00Z"
    assert events[1]["alert"]["resolution"] == {"z": 0.1}
    second = raise_alert(sessions, at=T0 + timedelta(hours=5))
    assert second is not None
    assert second.id != first.id


# Delivery ----------------------------------------------------------------------


async def test_delivery_is_signed_and_carries_its_identity(
    sessions: sessionmaker[Session],
) -> None:
    clock = Clock(T0 + timedelta(seconds=5))
    receiver = Receiver()
    alert = raise_alert(sessions)
    assert alert is not None
    d = dispatcher(sessions, receiver, clock, webhooks={"oncall": hook(headers={"X-Team": "ml"})})
    assert await d.run_once() == 1
    (request,) = receiver.requests
    assert request.url == httpx2.URL(f"https://{PUBLIC}:443/evalkit")
    assert request.headers["host"] == "hooks.example.com"
    assert request.extensions["sni_hostname"] == "hooks.example.com"
    assert request.headers["content-type"] == "application/json"
    assert request.headers["user-agent"] == "evalkit-alerts/1"
    assert request.headers["x-team"] == "ml"
    assert request.headers["evalkit-event"] == "alert.firing"
    (row,) = deliveries(sessions)
    assert request.headers["evalkit-delivery"] == row.id
    assert verify_signature(
        SECRET, request.headers["evalkit-signature"], request.content, now=clock()
    )
    assert request.content.decode() == row.body
    assert (row.state, row.attempts, row.last_status) == ("delivered", 1, 200)
    assert row.finished_at is not None
    # Nothing is due any more.
    assert await d.run_once() == 0


async def test_retries_with_backoff_then_delivers(sessions: sessionmaker[Session]) -> None:
    clock = Clock()
    receiver = Receiver(503, httpx2.ConnectError("refused"), 429)
    raise_alert(sessions)
    d = dispatcher(sessions, receiver, clock)
    policy = d.policy
    for attempt in (1, 2, 3):
        assert await d.run_once() == 1
        (row,) = deliveries(sessions)
        assert (row.state, row.attempts) == ("pending", attempt)
        wait = policy.delay(row.id, attempt)
        assert row.next_at.replace(tzinfo=UTC) == clock.now + timedelta(seconds=wait)
        # Not due before its time.
        clock.advance(wait - 0.5)
        assert await d.run_once() == 0
        clock.advance(0.501)  # past the due time, whatever the float rounding
    assert await d.run_once() == 1
    (row,) = deliveries(sessions)
    assert (row.state, row.attempts, row.last_status) == ("delivered", 4, 200)
    assert len(receiver.requests) == 4
    # Every attempt sent the same body, signed afresh.
    assert len({r.content for r in receiver.requests}) == 1


async def test_retry_after_is_honoured(sessions: sessionmaker[Session]) -> None:
    clock = Clock()
    receiver = Receiver(429, headers={"Retry-After": "120"})
    raise_alert(sessions)
    d = dispatcher(sessions, receiver, clock)
    await d.run_once()
    (row,) = deliveries(sessions)
    assert row.next_at.replace(tzinfo=UTC) == clock.now + timedelta(seconds=120)
    assert row.last_error == "answered 429"


@pytest.mark.parametrize(
    ("answer", "error"),
    [(400, "answered 400"), (410, "answered 410"), (301, "redirects are not followed")],
)
async def test_permanent_answers_fail_at_once(
    sessions: sessionmaker[Session], answer: int, error: str
) -> None:
    clock = Clock()
    raise_alert(sessions)
    d = dispatcher(sessions, Receiver(answer), clock)
    await d.run_once()
    (row,) = deliveries(sessions)
    assert (row.state, row.attempts, row.last_status, row.last_error) == (
        "failed",
        1,
        answer,
        error,
    )


async def test_attempts_run_out(sessions: sessionmaker[Session]) -> None:
    clock = Clock()
    receiver = Receiver(500, 502, 504)
    raise_alert(sessions)
    d = dispatcher(sessions, receiver, clock, max_attempts=3)
    for _ in range(3):
        await d.run_once()
        clock.advance(3600)
    (row,) = deliveries(sessions)
    assert (row.state, row.attempts) == ("failed", 3)
    assert row.last_error == "answered 504; attempts used up"
    assert len(receiver.requests) == 3


async def test_timeouts_are_retried(sessions: sessionmaker[Session]) -> None:
    clock = Clock()
    raise_alert(sessions)
    d = dispatcher(sessions, Receiver(httpx2.ReadTimeout("slow")), clock)
    await d.run_once()
    (row,) = deliveries(sessions)
    assert (row.state, row.last_error) == ("pending", "timed out")


async def test_private_addresses_are_refused_unless_allowed(
    sessions: sessionmaker[Session],
) -> None:
    async def internal(host: str, port: int) -> list[str]:
        return ["10.0.0.7"]

    clock = Clock()
    receiver = Receiver()
    raise_alert(sessions)
    d = dispatcher(sessions, receiver, clock, resolver=internal)
    await d.run_once()
    (row,) = deliveries(sessions)
    assert row.state == "failed"
    assert "non-public address (10.0.0.7)" in row.last_error
    assert receiver.requests == []

    raise_alert(sessions, monitor="inside")
    allowed = dispatcher(
        sessions,
        receiver,
        clock,
        resolver=internal,
        webhooks={"oncall": hook("http://alerts.internal:8080/in?team=ml", allow_private=True)},
    )
    await allowed.run_once()
    (request,) = receiver.requests
    assert request.url == httpx2.URL("http://10.0.0.7:8080/in?team=ml")
    assert request.headers["host"] == "alerts.internal:8080"


async def test_unresolvable_hosts_are_retried(sessions: sessionmaker[Session]) -> None:
    async def nowhere(host: str, port: int) -> list[str]:
        raise OSError("no such host")

    raise_alert(sessions)
    d = dispatcher(sessions, Receiver(), Clock(), resolver=nowhere)
    await d.run_once()
    (row,) = deliveries(sessions)
    assert row.state == "pending"
    assert "cannot resolve hooks.example.com" in row.last_error


async def test_unconfigured_webhook_fails(sessions: sessionmaker[Session]) -> None:
    raise_alert(sessions, webhooks=("gone",))
    d = dispatcher(sessions, Receiver(), Clock())
    await d.run_once()
    (row,) = deliveries(sessions)
    assert (row.state, row.last_error) == ("failed", "webhook 'gone' is not configured")


async def test_resolved_waits_for_firing(sessions: sessionmaker[Session]) -> None:
    """A receiver never sees an alert resolve before it fired."""
    clock = Clock()
    receiver = Receiver(503)
    raise_alert(sessions)
    d = dispatcher(sessions, receiver, clock)
    await d.run_once()  # the firing notification fails once
    clock.advance(1)
    resolve(sessions, "quality", clock.now)
    # The resolved notification is due, but its firing one is still pending.
    assert await d.run_once() == 0
    clock.advance(3600)
    assert await d.run_once() == 1
    assert await d.run_once() == 1
    assert [b["type"] for b in receiver.bodies()] == [
        "alert.firing",
        "alert.firing",
        "alert.resolved",
    ]


async def test_silences_suppress_notifications_while_active(
    sessions: sessionmaker[Session],
) -> None:
    clock = Clock()
    receiver = Receiver()
    with sessions() as s:
        quiet = add_silence(s, "qual*", timedelta(hours=2), "deploying", clock.now)
        s.commit()
        quiet_id = quiet.id
    raise_alert(sessions)
    raise_alert(sessions, monitor="inputs")
    d = dispatcher(sessions, receiver, clock)
    assert await d.run_once() == 2
    states = {json.loads(r.body)["alert"]["monitor"]: r for r in deliveries(sessions)}
    assert states["quality"].state == "silenced"
    assert states["quality"].last_error == f"silence {quiet_id}"
    assert states["inputs"].state == "delivered"
    assert [b["alert"]["monitor"] for b in receiver.bodies()] == ["inputs"]
    # The alert itself still fires, and resolves.
    assert resolve(sessions, "quality", clock.now)
    # After the silence ends, notifications flow again.
    clock.advance(2 * 3600)
    await d.run_once()
    assert [b["type"] for b in receiver.bodies()] == ["alert.firing", "alert.resolved"]


def test_silence_patterns_and_lifting(sessions: sessionmaker[Session]) -> None:
    assert silence_matches("*", "anything")
    assert silence_matches("quality", "quality")
    assert not silence_matches("quality", "quality_eu")
    assert silence_matches("quality*", "quality_eu")
    assert not silence_matches("quality*", "inputs")
    with sessions() as s:
        for bad in ("Quality", "a b", "**", "*x", ""):
            with pytest.raises(ValueError, match="monitor name"):
                add_silence(s, bad, timedelta(hours=1), "", T0)
        with pytest.raises(ValueError, match="365 days"):
            add_silence(s, "x", timedelta(days=366), "", T0)
        with pytest.raises(ValueError, match="365 days"):
            add_silence(s, "x", timedelta(0), "", T0)
        row = add_silence(s, "x", timedelta(hours=1), "", T0)
        s.commit()
        assert [a.id for a in alerts.active_silences(s, T0)] == [row.id]
        assert lift_silence(s, row.id, T0 + timedelta(minutes=1))
        s.commit()
        assert alerts.active_silences(s, T0 + timedelta(minutes=1)) == []
        assert not lift_silence(s, row.id, T0 + timedelta(minutes=2))
        assert not lift_silence(s, "missing", T0)


# Claims ------------------------------------------------------------------------


def test_a_lost_claim_cannot_record_a_result(sessions: sessionmaker[Session]) -> None:
    raise_alert(sessions)
    ttl = timedelta(seconds=40)
    with sessions() as s:
        (mine,) = claim_deliveries(s, "w1", 10, ttl=ttl, now=T0)
        s.commit()
        # Still held: nobody else gets it.
        assert claim_deliveries(s, "w2", 10, ttl=ttl, now=T0 + timedelta(seconds=39)) == []
        (theirs,) = claim_deliveries(s, "w2", 10, ttl=ttl, now=T0 + timedelta(seconds=41))
        s.commit()
        assert (theirs.id, theirs.fence, theirs.attempts) == (mine.id, 2, 2)
        assert not finish_delivery(s, "w1", mine, state="delivered", now=T0)
        assert finish_delivery(s, "w2", theirs, state="delivered", now=T0, status=204)
        s.commit()
    (row,) = deliveries(sessions)
    assert (row.state, row.last_status) == ("delivered", 204)


async def test_a_delivery_whose_senders_keep_dying_fails(sessions: sessionmaker[Session]) -> None:
    clock = Clock()
    raise_alert(sessions)
    with sessions() as s:
        s.execute(update(AlertDelivery).values(attempts=3))
        s.commit()
    receiver = Receiver()
    d = dispatcher(sessions, receiver, clock, max_attempts=3)
    await d.run_once()
    (row,) = deliveries(sessions)
    assert (row.state, row.last_error) == ("failed", "no result after 3 claims")
    assert receiver.requests == []


async def test_serve_sends_and_stops(sessions: sessionmaker[Session]) -> None:
    clock = Clock()
    receiver = Receiver()
    raise_alert(sessions)
    d = dispatcher(sessions, receiver, clock, poll_seconds=0.05)
    stop = asyncio.Event()
    task = asyncio.create_task(d.serve(stop))
    for _ in range(100):
        if receiver.requests:
            break
        await asyncio.sleep(0.02)
    stop.set()
    await task
    assert len(receiver.requests) == 1


async def test_serve_survives_database_errors(
    sessions: sessionmaker[Session], caplog: pytest.LogCaptureFixture
) -> None:
    d = dispatcher(sessions, Receiver(), Clock(), poll_seconds=0.05)

    def broken() -> Any:
        raise RuntimeError("database down")

    d._claim = broken  # type: ignore[method-assign]
    stop = asyncio.Event()
    task = asyncio.create_task(d.serve(stop))
    await asyncio.sleep(0.12)
    stop.set()
    await task
    assert "cannot send alert notifications" in caplog.text


def test_listing_alerts_with_delivery_counts(sessions: sessionmaker[Session]) -> None:
    first = raise_alert(sessions, webhooks=("oncall", "chat"))
    assert first is not None
    resolve(sessions, "quality", T0 + timedelta(hours=1))
    second = raise_alert(sessions, monitor="inputs", at=T0 + timedelta(hours=2))
    assert second is not None
    with sessions() as s:
        assert [a.id for a in alerts.list_alerts(s, include_resolved=False)] == [second.id]
        both = alerts.list_alerts(s, include_resolved=True)
        assert [a.id for a in both] == [second.id, first.id]
        counts = alerts.delivery_counts(s, [first.id, second.id])
        assert counts == {first.id: {"pending": 3}, second.id: {"pending": 1}}
        assert alerts.delivery_counts(s, []) == {}
