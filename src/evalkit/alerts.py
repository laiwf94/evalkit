"""Alerts: raised and resolved by drift monitors, sent as signed webhooks.

An alert is a row in ``alerts``. Raising one and resolving it are writes that
the caller makes in its own transaction (the drift monitor's, so a window's
result, the monitor's new state and the alert commit together or not at all),
and each writes one ``alert_deliveries`` row per webhook in that transaction:
an outbox. Nothing is sent from inside a transaction, and nothing committed is
forgotten.

* **One alert per incident.** ``open_key`` holds the monitor's name while an
  alert fires and is cleared when it resolves; a unique constraint on it means
  a second attempt to open one, from any process, inserts nothing.
* **Delivery.** Dispatchers (in every worker) claim due deliveries with
  ``SELECT ... FOR UPDATE SKIP LOCKED`` under a fenced lease, as online scores
  are claimed, and POST the stored body. A delivery waits while an earlier
  event of the same alert to the same webhook is undelivered, so a receiver
  never sees ``resolved`` before ``firing``. 2xx is delivered; 408, 425, 429,
  5xx and network failures are retried with exponential backoff and jitter
  (``Retry-After`` honoured, up to ``max_backoff_seconds``) until
  ``max_attempts``; any other answer, a redirect included, fails at once.
* **Signatures.** Each attempt carries ``Evalkit-Signature: t=<unix
  seconds>,v1=<hex HMAC-SHA256 of "<t>." + body>`` under the webhook's secret,
  with ``Evalkit-Delivery`` (stable across retries, for deduplication) and
  ``Evalkit-Event``. ``verify_signature`` is the receiver's side: constant-time,
  with a timestamp tolerance against replays, and any of several ``v1`` values
  accepted so a secret can be rotated.
* **Silences** (``alert_silences``) match a monitor name, a ``prefix*`` or
  ``*`` for a period. They are checked when a delivery is due, not when the
  alert is raised: a silenced notification is recorded as ``silenced`` and not
  sent, and the alert itself still fires and resolves.
* **Projects.** Alerts, deliveries and silences belong to a project
  (``evalkit.db.scoped``); a silence quiets its own project's alerts alone, and
  the notification body names the project. A dispatcher in a worker claims due
  deliveries of every project and records each result in its own project.
* **Safety.** Webhook URLs come from operator configuration, and each attempt
  goes through the same checks as HTTP targets (``evalkit.targets.http``):
  public addresses only unless ``allow_private``, the checked address pinned
  for the connection, no proxies and no redirects.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import json
import logging
import re
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx2
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from sqlalchemy import and_, exists, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, aliased, sessionmaker

from evalkit import metrics
from evalkit.db.models import Alert, AlertDelivery, AlertSilence, as_utc
from evalkit.db.scoped import project_of, using
from evalkit.ratelimit import parse_retry_after
from evalkit.targets.base import TargetError
from evalkit.targets.http import HEADER_NAME, Resolver, pinned_address, system_resolver

log = logging.getLogger(__name__)

WEBHOOK_NAME = r"^[a-z0-9][a-z0-9_-]{0,63}$"
SILENCE_PATTERN = r"^(\*|[a-z][a-z0-9_]{0,47}\*?)$"
MIN_SECRET_LENGTH = 16
SIGNATURE_HEADER = "Evalkit-Signature"
SIGNATURE_TOLERANCE_SECONDS = 300
MAX_SILENCE = timedelta(days=365)
# A claim outlives the slowest webhook's timeout by this much.
LEASE_MARGIN_SECONDS = 30.0
USER_AGENT = "evalkit-alerts/1"
RETRY_STATUSES = frozenset({408, 425, 429})

Event = Literal["alert.firing", "alert.resolved"]
DeliveryState = Literal["pending", "claimed", "delivered", "failed", "silenced"]


# Configuration ---------------------------------------------------------------


class Webhook(BaseModel):
    """One ``[drift.webhooks.<name>]`` table. ``secret`` is read from the
    variable that ``secret_env`` names (or ``<secret_env>_FILE``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    url: str = Field(max_length=2048)
    secret: SecretStr
    timeout_seconds: float = Field(default=10.0, gt=0, le=120)
    headers: dict[str, str] = Field(default_factory=dict, max_length=32)
    allow_private: bool = False

    @field_validator("url")
    @classmethod
    def _valid_url(cls, value: str) -> str:
        parts = urlsplit(value)
        if parts.scheme not in ("http", "https"):
            raise ValueError("url must be http or https")
        if not parts.hostname:
            raise ValueError("url must have a host")
        if parts.username or parts.password:
            raise ValueError("url must not carry credentials; the payload is signed")
        if parts.fragment:
            raise ValueError("url must not have a fragment")
        return value

    @field_validator("secret")
    @classmethod
    def _long_secret(cls, value: SecretStr) -> SecretStr:
        if len(value.get_secret_value()) < MIN_SECRET_LENGTH:
            raise ValueError(f"the secret must be at least {MIN_SECRET_LENGTH} characters")
        return value

    @field_validator("headers")
    @classmethod
    def _valid_headers(cls, value: dict[str, str]) -> dict[str, str]:
        reserved = {"host", "content-length", "content-type", "user-agent"}
        for name in value:
            lower = name.lower()
            if (
                not re.fullmatch(HEADER_NAME, name)
                or lower in reserved
                or lower.startswith("evalkit-")
            ):
                raise ValueError(f"header {name!r} is not allowed")
        return value


class DeliveryPolicy(BaseModel):
    """The ``[drift.delivery]`` table: how webhook deliveries are retried."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_attempts: int = Field(default=8, ge=1, le=50)
    backoff_seconds: float = Field(default=10.0, ge=0.01, le=3600)
    max_backoff_seconds: float = Field(default=3600.0, ge=0.01, le=86400)
    # Deliveries a dispatcher claims at once, and sends at once.
    batch_size: int = Field(default=16, ge=1, le=500)
    concurrency: int = Field(default=4, ge=1, le=64)
    # How often an idle dispatcher looks for due deliveries.
    poll_seconds: float = Field(default=2.0, ge=0.05, le=300)

    def delay(self, delivery_id: str, attempts: int, retry_after: float | None = None) -> float:
        """Seconds before attempt ``attempts + 1``: ``backoff * 2^(attempts-1)``
        scaled by a jitter in [0.5, 1) fixed by the delivery and attempt (so
        dispatchers agree and tests can predict it), at least ``Retry-After``,
        at most ``max_backoff_seconds``."""
        base = min(self.max_backoff_seconds, self.backoff_seconds * 2.0 ** max(0, attempts - 1))
        digest = hashlib.blake2b(f"{delivery_id}:{attempts}".encode(), digest_size=8).digest()
        jitter = 0.5 + 0.5 * int.from_bytes(digest, "big") / 2**64
        wait = base * jitter
        if retry_after is not None:
            wait = max(wait, retry_after)
        return min(wait, self.max_backoff_seconds)


# Signatures ------------------------------------------------------------------


def sign(secret: str, timestamp: int, body: bytes) -> str:
    """Hex HMAC-SHA256 of ``"<timestamp>." + body``."""
    mac = hmac.new(secret.encode("utf-8"), f"{timestamp}.".encode(), hashlib.sha256)
    mac.update(body)
    return mac.hexdigest()


def signature_header(secret: str, timestamp: int, body: bytes) -> str:
    return f"t={timestamp},v1={sign(secret, timestamp, body)}"


def verify_signature(
    secrets: str | Sequence[str],
    header: str,
    body: bytes,
    *,
    now: float | None = None,
    tolerance: float = SIGNATURE_TOLERANCE_SECONDS,
) -> bool:
    """Whether ``header`` (an ``Evalkit-Signature`` value) signs ``body`` under
    one of ``secrets`` and was made within ``tolerance`` seconds of ``now``.
    For receivers; every comparison is constant-time."""
    if isinstance(secrets, str):
        secrets = [secrets]
    timestamp: int | None = None
    given: list[str] = []
    for part in header.split(","):
        key, sep, value = part.strip().partition("=")
        if not sep:
            return False
        if key == "t":
            if not value.isdigit() or len(value) > 12:
                return False
            timestamp = int(value)
        elif key == "v1":
            given.append(value)
    if timestamp is None or not given:
        return False
    current = time.time() if now is None else now
    if abs(current - timestamp) > tolerance:
        return False
    found = False
    for secret in secrets:
        expected = sign(secret, timestamp, body)
        for candidate in given:
            # No early exit: the time taken does not depend on which matched.
            found |= hmac.compare_digest(expected, candidate)
    return found


# Raising and resolving -------------------------------------------------------


def new_id() -> str:
    return uuid.uuid4().hex


def _iso(value: datetime | None) -> str | None:
    return None if value is None else as_utc(value).isoformat().replace("+00:00", "Z")


def alert_record(alert: Alert) -> dict[str, Any]:
    return {
        "id": alert.id,
        "monitor": alert.monitor,
        "state": alert.state,
        "summary": alert.summary,
        "opened_at": _iso(alert.opened_at),
        "resolved_at": _iso(alert.resolved_at),
        "resolved_by": alert.resolved_by,
        "details": alert.details,
        "resolution": alert.resolution,
    }


def _body(event: Event, alert: Alert, project: str) -> str:
    return json.dumps(
        {"type": event, "project": project, "alert": alert_record(alert)},
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    )


def _outbox(
    session: Session, alert: Alert, event: Event, webhooks: Iterable[str], now: datetime
) -> list[AlertDelivery]:
    body = _body(event, alert, project_of(session))
    rows = [
        AlertDelivery(
            id=new_id(),
            alert_id=alert.id,
            webhook=name,
            event=event,
            body=body,
            state="pending",
            attempts=0,
            next_at=now,
            fence=0,
            last_error="",
            created_at=now,
        )
        for name in sorted(set(webhooks))
    ]
    session.add_all(rows)
    return rows


def firing(session: Session, monitor: str) -> Alert | None:
    return session.scalar(select(Alert).where(Alert.open_key == monitor))


def open_alert(
    session: Session,
    monitor: str,
    *,
    summary: str,
    details: Mapping[str, Any],
    webhooks: Iterable[str],
    now: datetime,
) -> Alert | None:
    """Raise an alert for ``monitor`` and queue its notifications. Returns None
    when one is already firing. The caller commits."""
    if firing(session, monitor) is not None:
        return None
    alert = Alert(
        id=new_id(),
        monitor=monitor,
        open_key=monitor,
        state="firing",
        summary=summary[:2000],
        details=dict(details),
        opened_at=now,
    )
    # A savepoint: a concurrent opener that committed first makes this insert
    # fail on the unique key, which must not undo the caller's other writes.
    try:
        with session.begin_nested():
            session.add(alert)
            session.flush()
    except IntegrityError:
        return None
    _outbox(session, alert, "alert.firing", webhooks, now)
    metrics.ALERTS.labels(monitor, "firing").inc()
    return alert


def resolve_alert(
    session: Session,
    alert: Alert,
    *,
    by: Literal["monitor", "manual"],
    resolution: Mapping[str, Any],
    webhooks: Iterable[str],
    now: datetime,
) -> bool:
    """Resolve a firing alert and queue its notifications. Returns False when
    it was no longer firing. The caller commits."""
    done = session.execute(
        update(Alert)
        .where(Alert.id == alert.id, Alert.state == "firing")
        .values(
            state="resolved",
            open_key=None,
            resolved_at=now,
            resolved_by=by,
            resolution=dict(resolution),
        )
        .execution_options(synchronize_session=False)
    ).rowcount  # type: ignore[attr-defined]
    if not done:
        return False
    session.refresh(alert)
    _outbox(session, alert, "alert.resolved", webhooks, now)
    metrics.ALERTS.labels(alert.monitor, "resolved").inc()
    return True


# Silences --------------------------------------------------------------------


def silence_matches(pattern: str, monitor: str) -> bool:
    if pattern == "*":
        return True
    if pattern.endswith("*"):
        return monitor.startswith(pattern[:-1])
    return monitor == pattern


def add_silence(
    session: Session,
    pattern: str,
    duration: timedelta,
    reason: str,
    now: datetime,
) -> AlertSilence:
    if not re.fullmatch(SILENCE_PATTERN, pattern):
        raise ValueError(f"{pattern!r}: a monitor name, a prefix ending in '*', or '*'")
    if not timedelta(0) < duration <= MAX_SILENCE:
        raise ValueError("a silence lasts more than nothing and at most 365 days")
    row = AlertSilence(
        id=new_id(),
        pattern=pattern,
        starts_at=now,
        ends_at=now + duration,
        reason=reason[:2000],
        created_at=now,
    )
    session.add(row)
    return row


def lift_silence(session: Session, silence_id: str, now: datetime) -> bool:
    """End a silence now. Returns False when no active silence has that id."""
    done = session.execute(
        update(AlertSilence)
        .where(AlertSilence.id == silence_id, AlertSilence.ends_at > now)
        .values(ends_at=now)
        .execution_options(synchronize_session=False)
    ).rowcount  # type: ignore[attr-defined]
    return bool(done)


def active_silences(session: Session, now: datetime) -> list[AlertSilence]:
    return list(
        session.scalars(
            select(AlertSilence)
            .where(AlertSilence.starts_at <= now, AlertSilence.ends_at > now)
            .order_by(AlertSilence.ends_at)
        )
    )


# Claiming --------------------------------------------------------------------


@dataclass(frozen=True)
class Claimed:
    id: str
    alert_id: str
    monitor: str
    webhook: str
    event: str
    body: str
    attempts: int
    fence: int
    project_id: str


def claim_deliveries(
    session: Session, owner: str, limit: int, *, ttl: timedelta, now: datetime
) -> list[Claimed]:
    """Claim up to ``limit`` due deliveries, oldest first, skipping any that
    must wait for an earlier event of their alert: of the session's project, or
    of every project with a session scoped to ``ALL_PROJECTS``. The caller
    commits."""
    if limit < 1:
        return []
    earlier = aliased(AlertDelivery)
    waiting = exists().where(
        earlier.alert_id == AlertDelivery.alert_id,
        earlier.webhook == AlertDelivery.webhook,
        earlier.created_at < AlertDelivery.created_at,
        earlier.state.in_(("pending", "claimed")),
    )
    candidates = (
        select(AlertDelivery.id)
        .where(
            or_(
                and_(AlertDelivery.state == "pending", AlertDelivery.next_at <= now),
                and_(AlertDelivery.state == "claimed", AlertDelivery.expires_at < now),
            ),
            ~waiting,
        )
        .order_by(AlertDelivery.next_at, AlertDelivery.created_at)
        .limit(limit)
        .with_for_update(skip_locked=True, of=AlertDelivery)
        .cte("candidates")
        .prefix_with("MATERIALIZED", dialect="postgresql")
    )
    rows = session.execute(
        update(AlertDelivery)
        .where(AlertDelivery.id.in_(select(candidates.c.id)))
        .values(
            state="claimed",
            owner=owner,
            expires_at=now + ttl,
            fence=AlertDelivery.fence + 1,
            attempts=AlertDelivery.attempts + 1,
        )
        .returning(
            AlertDelivery.id,
            AlertDelivery.alert_id,
            AlertDelivery.webhook,
            AlertDelivery.event,
            AlertDelivery.body,
            AlertDelivery.attempts,
            AlertDelivery.fence,
            AlertDelivery.next_at,
            AlertDelivery.project_id,
        )
        .execution_options(synchronize_session=False)
    ).all()
    monitors = dict(
        session.execute(
            select(Alert.id, Alert.monitor).where(Alert.id.in_({r.alert_id for r in rows}))
        ).all()
    )
    ordered = sorted(rows, key=lambda r: (as_utc(r.next_at), r.id))
    return [
        Claimed(
            r.id,
            r.alert_id,
            monitors[r.alert_id],
            r.webhook,
            r.event,
            r.body,
            r.attempts,
            r.fence,
            r.project_id,
        )
        for r in ordered
    ]


def finish_delivery(
    session: Session,
    owner: str,
    claimed: Claimed,
    *,
    state: DeliveryState,
    now: datetime,
    status: int | None = None,
    error: str = "",
    next_at: datetime | None = None,
) -> bool:
    """Record an attempt's outcome while ``owner`` still holds the claim.
    ``state`` ``pending`` with ``next_at`` schedules a retry."""
    final = state in ("delivered", "failed", "silenced")
    done = session.execute(
        update(AlertDelivery)
        .where(
            AlertDelivery.id == claimed.id,
            AlertDelivery.owner == owner,
            AlertDelivery.fence == claimed.fence,
            AlertDelivery.state == "claimed",
        )
        .values(
            state=state,
            owner=None,
            expires_at=None,
            last_status=status,
            last_error=error[:2000],
            next_at=next_at if next_at is not None else AlertDelivery.next_at,
            finished_at=now if final else None,
        )
        .execution_options(synchronize_session=False)
    ).rowcount  # type: ignore[attr-defined]
    return bool(done)


# Sending ---------------------------------------------------------------------


@dataclass(frozen=True)
class SendResult:
    delivered: bool
    status: int | None = None
    error: str = ""
    retryable: bool = False
    retry_after: float | None = None


class WebhookSender:
    """POSTs signed bodies to configured webhooks under the SSRF checks."""

    def __init__(
        self,
        *,
        resolver: Resolver = system_resolver,
        transport: httpx2.AsyncBaseTransport | None = None,
        clock: Any = time.time,
    ) -> None:
        self._resolver = resolver
        self._clock = clock
        self._client = httpx2.AsyncClient(
            transport=transport, follow_redirects=False, trust_env=False
        )

    async def send(
        self, name: str, webhook: Webhook, *, delivery_id: str, event: str, body: str
    ) -> SendResult:
        parts = urlsplit(webhook.url)
        scheme = parts.scheme
        host = parts.hostname or ""
        port = parts.port or (443 if scheme == "https" else 80)
        path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        try:
            address = await pinned_address(
                host,
                port,
                resolver=self._resolver,
                allow_private=webhook.allow_private,
                what=f"webhook {name!r}",
            )
        except TargetError as exc:
            return SendResult(False, error=str(exc), retryable=exc.retryable)
        host_header = f"[{host}]" if ":" in host else host
        if port != (443 if scheme == "https" else 80):
            host_header = f"{host_header}:{port}"
        data = body.encode("utf-8")
        timestamp = int(self._clock())
        headers = {
            **webhook.headers,
            "Host": host_header,
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
            "Evalkit-Event": event,
            "Evalkit-Delivery": delivery_id,
            SIGNATURE_HEADER: signature_header(webhook.secret.get_secret_value(), timestamp, data),
        }
        request = self._client.build_request(
            "POST",
            f"{scheme}://{address}:{port}{path}",
            content=data,
            headers=headers,
            extensions={"sni_hostname": host} if scheme == "https" else {},
            timeout=httpx2.Timeout(
                webhook.timeout_seconds, connect=min(10.0, webhook.timeout_seconds)
            ),
        )
        try:
            # The answer's body is never read: only the status matters.
            response = await self._client.send(request, stream=True)
            await response.aclose()
        except httpx2.TimeoutException:
            return SendResult(False, error="timed out", retryable=True)
        except httpx2.TransportError as exc:
            return SendResult(False, error=f"cannot connect: {type(exc).__name__}", retryable=True)
        except httpx2.HTTPError as exc:
            return SendResult(False, error=f"request failed: {type(exc).__name__}")
        status = response.status_code
        if 200 <= status < 300:
            return SendResult(True, status=status)
        if 300 <= status < 400:
            return SendResult(False, status=status, error="redirects are not followed")
        retryable = status in RETRY_STATUSES or status >= 500
        return SendResult(
            False,
            status=status,
            error=f"answered {status}",
            retryable=retryable,
            retry_after=parse_retry_after(response.headers.get("retry-after")),
        )

    async def aclose(self) -> None:
        await self._client.aclose()


class Dispatcher:
    """Sends due deliveries; one per worker process."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        webhooks: Mapping[str, Webhook],
        policy: DeliveryPolicy,
        *,
        owner: str,
        sender: WebhookSender | None = None,
        clock: Any = time.time,
    ) -> None:
        self.sessions = sessions
        self.webhooks = dict(webhooks)
        self.policy = policy
        self.owner = owner
        self.clock = clock
        self.sender = sender or WebhookSender(clock=clock)
        slowest = max((w.timeout_seconds for w in self.webhooks.values()), default=10.0)
        self.ttl = timedelta(seconds=slowest + LEASE_MARGIN_SECONDS)

    def now(self) -> datetime:
        return datetime.fromtimestamp(self.clock(), UTC)

    async def serve(self, stop: asyncio.Event) -> None:
        try:
            while not stop.is_set():
                try:
                    done = await self.run_once()
                except Exception:
                    log.warning("cannot send alert notifications; trying again", exc_info=True)
                    done = 0
                if done < self.policy.batch_size:
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(stop.wait(), self.policy.poll_seconds)
        finally:
            await self.sender.aclose()

    async def run_once(self) -> int:
        """Claim one batch of due deliveries and attempt each. Returns how many
        were claimed."""
        claimed, silences = await asyncio.to_thread(self._claim)
        if not claimed:
            return 0
        gate = asyncio.Semaphore(self.policy.concurrency)

        async def one(c: Claimed) -> None:
            async with gate:
                await self._attempt(c, silences)

        await asyncio.gather(*(one(c) for c in claimed))
        return len(claimed)

    def _claim(self) -> tuple[list[Claimed], list[AlertSilence]]:
        now = self.now()
        with self.sessions() as session:
            claimed = claim_deliveries(
                session, self.owner, self.policy.batch_size, ttl=self.ttl, now=now
            )
            session.commit()
            silences = active_silences(session, now) if claimed else []
            for s in silences:
                session.expunge(s)
        return claimed, silences

    async def _attempt(self, c: Claimed, silences: Sequence[AlertSilence]) -> None:
        webhook = self.webhooks.get(c.webhook)
        if webhook is None:
            await self._finish(c, "failed", error=f"webhook {c.webhook!r} is not configured")
            return
        # A silence quiets its own project's alerts only.
        quiet = next(
            (
                s
                for s in silences
                if s.project_id == c.project_id and silence_matches(s.pattern, c.monitor)
            ),
            None,
        )
        if quiet is not None:
            await self._finish(c, "silenced", error=f"silence {quiet.id}")
            return
        if c.attempts > self.policy.max_attempts:
            # Claimed that often without a result: the senders died mid-attempt.
            await self._finish(
                c, "failed", error=f"no result after {self.policy.max_attempts} claims"
            )
            return
        result = await self.sender.send(
            c.webhook, webhook, delivery_id=c.id, event=c.event, body=c.body
        )
        if result.delivered:
            await self._finish(c, "delivered", status=result.status)
        elif result.retryable and c.attempts < self.policy.max_attempts:
            wait = self.policy.delay(c.id, c.attempts, result.retry_after)
            await self._finish(
                c,
                "pending",
                status=result.status,
                error=result.error,
                next_at=self.now() + timedelta(seconds=wait),
            )
        else:
            why = result.error if not result.retryable else f"{result.error}; attempts used up"
            await self._finish(c, "failed", status=result.status, error=why)

    async def _finish(
        self,
        c: Claimed,
        state: DeliveryState,
        *,
        status: int | None = None,
        error: str = "",
        next_at: datetime | None = None,
    ) -> None:
        def write() -> bool:
            with using(c.project_id), self.sessions() as session:
                kept = finish_delivery(
                    session,
                    self.owner,
                    c,
                    state=state,
                    now=self.now(),
                    status=status,
                    error=error,
                    next_at=next_at,
                )
                session.commit()
            return kept

        kept = await asyncio.shield(asyncio.to_thread(write))
        outcome = "retry" if state == "pending" else state
        metrics.ALERT_DELIVERIES.labels(c.webhook, outcome if kept else "refused").inc()
        if state in ("failed", "pending") and kept:
            log.warning(
                "alert notification not delivered",
                extra={"webhook": c.webhook, "delivery": c.id, "error": error, "state": state},
            )


# Reading ---------------------------------------------------------------------


def list_alerts(session: Session, *, include_resolved: bool, limit: int = 100) -> list[Alert]:
    query = select(Alert).order_by(Alert.opened_at.desc(), Alert.id).limit(limit)
    if not include_resolved:
        query = query.where(Alert.state == "firing")
    return list(session.scalars(query))


def delivery_counts(session: Session, alert_ids: Sequence[str]) -> dict[str, dict[str, int]]:
    """For each alert, its deliveries counted by state."""
    out: dict[str, dict[str, int]] = {a: {} for a in alert_ids}
    if not alert_ids:
        return out
    for alert_id, state, n in session.execute(
        select(AlertDelivery.alert_id, AlertDelivery.state, func.count())
        .where(AlertDelivery.alert_id.in_(alert_ids))
        .group_by(AlertDelivery.alert_id, AlertDelivery.state)
    ):
        out[alert_id][state] = int(n)
    return out


__all__ = [
    "Claimed",
    "DeliveryPolicy",
    "Dispatcher",
    "SendResult",
    "Webhook",
    "WebhookSender",
    "active_silences",
    "add_silence",
    "alert_record",
    "claim_deliveries",
    "delivery_counts",
    "finish_delivery",
    "firing",
    "lift_silence",
    "list_alerts",
    "open_alert",
    "resolve_alert",
    "sign",
    "signature_header",
    "silence_matches",
    "verify_signature",
]
