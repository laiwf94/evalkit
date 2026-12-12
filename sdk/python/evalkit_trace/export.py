"""Batching and exporting finished spans.

``BatchProcessor`` keeps finished spans in a bounded queue and hands them to
an exporter from one background thread, in batches of at most
``max_batch``, whenever a batch is full or ``delay`` seconds have passed.
When the queue is full a finished span is dropped and counted rather than
blocking the application or growing without bound: tracing must never be
the reason a service runs out of memory or slows down because a collector
is unreachable.

``OtlpHttpExporter`` sends OTLP/HTTP JSON (gzipped) with ``urllib``. It
retries what the OTLP specification says is retryable (429, 502, 503, 504
and connection failures) with capped exponential backoff and full jitter,
honours ``Retry-After``, and gives up on anything else. A shutdown cuts a
backoff short so that a process exits promptly.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import random
import threading
import time
import urllib.error
import urllib.request
import weakref
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any, Protocol

from evalkit_trace.spans import Span, encode_export

log = logging.getLogger("evalkit_trace")

RETRYABLE = frozenset({429, 502, 503, 504})

# (url, body, headers, timeout) -> (status, headers, body)
Transport = Callable[[str, bytes, Mapping[str, str], float], tuple[int, Mapping[str, str], bytes]]


class Exporter(Protocol):
    def export(self, request: dict[str, Any]) -> ExportResult: ...

    def shutdown(self) -> None: ...


@dataclass(frozen=True, slots=True)
class ExportResult:
    ok: bool
    rejected: int = 0  # spans the receiver refused (OTLP partial success)
    message: str = ""


def urllib_transport(
    url: str, body: bytes, headers: Mapping[str, str], timeout: float
) -> tuple[int, Mapping[str, str], bytes]:
    request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")  # noqa: S310 - the operator's endpoint, checked to be http(s)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            return response.status, dict(response.headers), response.read(1024 * 1024)
    except urllib.error.HTTPError as exc:
        with exc:
            return exc.code, dict(exc.headers or {}), exc.read(1024 * 1024)


class OtlpHttpExporter:
    """POSTs export requests to an OTLP/HTTP JSON traces endpoint."""

    def __init__(
        self,
        endpoint: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: float = 10.0,
        max_attempts: int = 5,
        backoff: float = 0.5,
        max_backoff: float = 30.0,
        compress: bool = True,
        transport: Transport | None = None,
    ) -> None:
        if not endpoint.startswith(("http://", "https://")):
            raise ValueError(f"OTLP endpoint must be an http(s) URL, got {endpoint!r}")
        if max_attempts < 1 or timeout <= 0 or backoff < 0 or max_backoff < 0:
            raise ValueError("max_attempts >= 1, timeout > 0 and backoffs >= 0 are required")
        self.endpoint = endpoint
        self.headers = {
            **dict(headers or {}),
            "Content-Type": "application/json",
            "User-Agent": "evalkit-trace",
        }
        if compress:
            self.headers["Content-Encoding"] = "gzip"
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.backoff = backoff
        self.max_backoff = max_backoff
        self.compress = compress
        self.transport = transport or urllib_transport
        self._stop = threading.Event()

    def export(self, request: dict[str, Any]) -> ExportResult:
        body = json.dumps(request, separators=(",", ":"), ensure_ascii=False).encode()
        if self.compress:
            body = gzip.compress(body, compresslevel=1)
        last = ""
        for attempt in range(self.max_attempts):
            retry_after: float | None = None
            try:
                status, headers, reply = self.transport(
                    self.endpoint, body, self.headers, self.timeout
                )
            except (OSError, ValueError) as exc:  # URLError, timeouts, resets
                last = f"{type(exc).__name__}: {exc}"
            else:
                if 200 <= status < 300:
                    return _success(reply)
                last = f"HTTP {status}: {reply[:200].decode(errors='replace')}"
                if status not in RETRYABLE:
                    return ExportResult(False, message=last)
                retry_after = _retry_after(headers)
            if attempt + 1 == self.max_attempts:
                break
            delay = random.uniform(0, min(self.max_backoff, self.backoff * 2**attempt))  # noqa: S311 - jitter
            if retry_after is not None:
                delay = min(max(delay, retry_after), self.max_backoff)
            if self._stop.wait(delay):
                return ExportResult(False, message=f"shut down while retrying: {last}")
        return ExportResult(False, message=f"gave up after {self.max_attempts} attempts: {last}")

    def shutdown(self) -> None:
        self._stop.set()


def _success(reply: bytes) -> ExportResult:
    """A 2xx answer, reading OTLP's ``partialSuccess`` when there is one."""
    try:
        doc = json.loads(reply) if reply else {}
    except ValueError:
        return ExportResult(True)
    partial = doc.get("partialSuccess") if isinstance(doc, dict) else None
    if not isinstance(partial, dict):
        return ExportResult(True)
    try:
        rejected = int(partial.get("rejectedSpans") or 0)
    except (TypeError, ValueError):
        rejected = 0
    return ExportResult(True, rejected, str(partial.get("errorMessage") or ""))


def _retry_after(headers: Mapping[str, str]) -> float | None:
    value = next((v for k, v in headers.items() if k.lower() == "retry-after"), None)
    if value is None:
        return None
    try:
        return max(float(value), 0.0)
    except ValueError:
        pass
    try:
        return max(parsedate_to_datetime(value).timestamp() - time.time(), 0.0)
    except (TypeError, ValueError):
        return None


class InMemoryExporter:
    """Keeps every export request; for tests and for inspecting what would be sent."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def export(self, request: dict[str, Any]) -> ExportResult:
        with self._lock:
            self.requests.append(request)
        return ExportResult(True)

    @property
    def spans(self) -> list[dict[str, Any]]:
        """Every exported span in the OTLP/JSON encoding, in export order."""
        with self._lock:
            return [
                span
                for request in self.requests
                for rs in request["resourceSpans"]
                for ss in rs["scopeSpans"]
                for span in ss["spans"]
            ]

    def clear(self) -> None:
        with self._lock:
            self.requests.clear()

    def shutdown(self) -> None:
        pass


@dataclass(slots=True)
class Stats:
    queued: int = 0  # spans waiting now
    exported: int = 0  # spans in batches the receiver accepted
    dropped: int = 0  # spans refused because the queue was full or shut down
    failed: int = 0  # spans in batches that could not be delivered
    rejected: int = 0  # spans the receiver accepted the batch of but refused


class BatchProcessor:
    """A bounded queue of finished spans drained by one background thread."""

    def __init__(
        self,
        exporter: Exporter,
        *,
        resource: Mapping[str, Any],
        scope_name: str,
        scope_version: str,
        max_queue: int = 2048,
        max_batch: int = 512,
        delay: float = 5.0,
    ) -> None:
        if max_queue < 1 or not 1 <= max_batch <= max_queue or delay <= 0:
            raise ValueError("need max_queue >= 1, 1 <= max_batch <= max_queue and delay > 0")
        self.exporter = exporter
        self.resource = dict(resource)
        self.scope_name = scope_name
        self.scope_version = scope_version
        self.max_queue = max_queue
        self.max_batch = max_batch
        self.delay = delay
        self._reset()
        ref = weakref.ref(self)

        def after_fork() -> None:  # pragma: no cover - runs in a forked child
            processor = ref()
            if processor is not None:
                processor._reset()

        os.register_at_fork(after_in_child=after_fork)

    def _reset(self) -> None:
        # Called at start and in a forked child: the parent's thread does not
        # exist there and its queued spans are the parent's to send.
        self._cond = threading.Condition(threading.Lock())
        self._queue: deque[Span] = deque()
        self._thread: threading.Thread | None = None
        self._flush = False
        self._stopping = False
        self._closed = False
        self._accepted = 0  # spans ever queued
        self._done = 0  # spans ever taken off the queue and finished with
        self._stats = Stats()

    def on_end(self, span: Span) -> None:
        with self._cond:
            if self._closed or len(self._queue) >= self.max_queue:
                self._stats.dropped += 1
                return
            self._queue.append(span)
            self._accepted += 1
            if self._thread is None:
                self._start()
            elif len(self._queue) == self.max_batch:
                self._cond.notify()

    def _start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="evalkit-trace-export", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            with self._cond:
                deadline = time.monotonic() + self.delay
                while not (self._stopping or self._flush or len(self._queue) >= self.max_batch):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._cond.wait(remaining)
                if not self._queue:
                    self._flush = False
                    self._cond.notify_all()
                    if self._stopping:
                        return
                    continue
                batch = [
                    self._queue.popleft() for _ in range(min(self.max_batch, len(self._queue)))
                ]
            self._send(batch)

    def _send(self, batch: list[Span]) -> None:
        try:
            request = encode_export(batch, self.resource, self.scope_name, self.scope_version)
            result = self.exporter.export(request)
        except Exception as exc:  # an exporter bug must not stop the thread
            result = ExportResult(False, message=f"{type(exc).__name__}: {exc}")
        # Report before counting the batch done, so that a flush() that
        # returns has also seen every warning about what it flushed.
        if not result.ok:
            log.warning("could not export %d spans: %s", len(batch), result.message)
        elif result.rejected:
            log.warning("the receiver refused %d spans: %s", result.rejected, result.message)
        with self._cond:
            if result.ok:
                self._stats.exported += len(batch) - result.rejected
                self._stats.rejected += result.rejected
            else:
                self._stats.failed += len(batch)
            self._done += len(batch)
            self._cond.notify_all()

    def force_flush(self, timeout: float = 30.0) -> bool:
        """Export every span queued so far; False if that took longer than ``timeout``."""
        deadline = time.monotonic() + timeout
        with self._cond:
            target = self._accepted
            if self._done >= target:
                return True
            self._flush = True
            self._cond.notify_all()
            while self._done < target:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(remaining)
        return True

    def shutdown(self, timeout: float = 30.0) -> bool:
        """Export what is queued, stop the thread and the exporter. Spans that end
        afterwards are dropped. False if the queue could not be drained in time."""
        with self._cond:
            if self._closed:
                return True
            self._closed = True
            self._stopping = True
            self._cond.notify_all()
            thread = self._thread
        drained = True
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)
            if thread.is_alive():
                drained = False
                self.exporter.shutdown()  # cut a retry backoff short
                thread.join(1.0)
        self.exporter.shutdown()
        return drained

    def stats(self) -> Stats:
        with self._cond:
            return Stats(
                queued=len(self._queue),
                exported=self._stats.exported,
                dropped=self._stats.dropped,
                failed=self._stats.failed,
                rejected=self._stats.rejected,
            )
