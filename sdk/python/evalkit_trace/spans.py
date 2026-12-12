"""Spans, their attribute values, and their OTLP/JSON encoding.

A span keeps plain Python values while it is open and is encoded to the
OTLP/HTTP JSON form only when a batch is exported, on the exporter's thread,
so the application's thread pays for a dictionary write per attribute and
nothing more. Values are normalised as they are set: strings are cut to the
configured length, sequences become tuples (so a list the caller changes
later does not change the span), and anything that is not a string, number,
boolean, bytes, sequence or mapping is stored as its ``str()``. Setting an
attribute never raises into the application.
"""

from __future__ import annotations

import base64
import math
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from evalkit_trace.tracer import Tracer

KINDS = {"internal": 1, "server": 2, "client": 3, "producer": 4, "consumer": 5}
STATUSES = {"unset": 0, "ok": 1, "error": 2}
TRUNCATED = "…[truncated]"
_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1
_MAX_DEPTH = 8


@dataclass(frozen=True, slots=True)
class SpanContext:
    """The identity of a span, as W3C trace context carries it between processes."""

    trace_id: str  # 32 lowercase hex digits
    span_id: str  # 16 lowercase hex digits
    sampled: bool = True
    remote: bool = False


@dataclass(frozen=True, slots=True)
class Limits:
    """Per-span bounds, matching what the evalkit receiver keeps."""

    max_attributes: int = 128
    max_events: int = 128
    max_links: int = 128
    max_string: int = 64 * 1024
    max_items: int = 1_000


def clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    keep = max(limit - len(TRUNCATED), 0)
    return text[:keep] + TRUNCATED


def normalize(value: Any, limits: Limits, depth: int = 0) -> Any:
    """A value safe to keep in a span: immutable, bounded, and encodable."""
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        return clip(value, limits.max_string)
    if isinstance(value, bytes | bytearray | memoryview):
        return bytes(value[: limits.max_string])
    if depth >= _MAX_DEPTH:
        return clip(str(value), limits.max_string)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for i, (k, v) in enumerate(value.items()):
            if i >= limits.max_items:
                break
            out[clip(str(k), 256)] = normalize(v, limits, depth + 1)
        return out
    if isinstance(value, Sequence | set | frozenset):
        items = []
        for i, v in enumerate(value):
            if i >= limits.max_items:
                break
            items.append(normalize(v, limits, depth + 1))
        return tuple(items)
    return clip(str(value), limits.max_string)


def any_value(value: Any) -> dict[str, Any]:
    """The OTLP/JSON ``AnyValue`` of a normalised value."""
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        if _INT64_MIN <= value <= _INT64_MAX:
            return {"intValue": str(value)}
        return {"stringValue": str(value)}
    if isinstance(value, float):
        if math.isfinite(value):
            return {"doubleValue": value}
        # The protobuf JSON mapping spells these as strings.
        return {
            "doubleValue": "NaN"
            if math.isnan(value)
            else ("Infinity" if value > 0 else "-Infinity")
        }
    if isinstance(value, str):
        return {"stringValue": value}
    if isinstance(value, bytes):
        return {"bytesValue": base64.b64encode(value).decode("ascii")}
    if isinstance(value, dict):
        return {"kvlistValue": {"values": key_values(value)}}
    if isinstance(value, tuple):
        return {"arrayValue": {"values": [any_value(v) for v in value if v is not None]}}
    return {"stringValue": str(value)}  # pragma: no cover - normalize() leaves nothing else


def key_values(attrs: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [{"key": k, "value": any_value(v)} for k, v in attrs.items() if v is not None]


class Span:
    """One timed operation. Create spans with ``Tracer.start_span`` or ``span()``.

    Every method is safe to call after ``end()``, when it does nothing, so
    code that holds on to a span cannot change what was already exported.
    """

    __slots__ = (
        "_dropped_attributes",
        "_dropped_events",
        "_ended",
        "_tracer",
        "attributes",
        "end_ns",
        "events",
        "kind",
        "links",
        "name",
        "parent_span_id",
        "span_id",
        "start_ns",
        "status",
        "status_message",
        "trace_id",
    )

    recording = True

    def __init__(
        self,
        tracer: Tracer,
        name: str,
        context: SpanContext,
        *,
        parent_span_id: str | None,
        kind: str,
        start_ns: int,
    ) -> None:
        self._tracer = tracer
        self.name = clip(name, 1024)
        self.trace_id = context.trace_id
        self.span_id = context.span_id
        self.parent_span_id = parent_span_id
        self.kind = kind
        self.start_ns = start_ns
        self.end_ns = 0
        self.attributes: dict[str, Any] = {}
        self.events: list[tuple[str, int, dict[str, Any]]] = []
        self.links: list[tuple[SpanContext, dict[str, Any]]] = []
        self.status = "unset"
        self.status_message = ""
        self._ended = False
        self._dropped_attributes = 0
        self._dropped_events = 0

    @property
    def context(self) -> SpanContext:
        return SpanContext(self.trace_id, self.span_id, sampled=True)

    @property
    def ended(self) -> bool:
        return self._ended

    def set_attribute(self, key: str, value: Any) -> None:
        if self._ended or value is None:
            return
        limits = self._tracer.limits
        if key not in self.attributes and len(self.attributes) >= limits.max_attributes:
            self._dropped_attributes += 1
            return
        self.attributes[str(key)] = normalize(value, limits)

    def set_attributes(self, attributes: Mapping[str, Any]) -> None:
        for key, value in attributes.items():
            self.set_attribute(key, value)

    def add_event(
        self, name: str, attributes: Mapping[str, Any] | None = None, time_ns: int | None = None
    ) -> None:
        if self._ended:
            return
        limits = self._tracer.limits
        if len(self.events) >= limits.max_events:
            self._dropped_events += 1
            return
        attrs: dict[str, Any] = {}
        for key, value in (attributes or {}).items():
            if value is not None and len(attrs) < limits.max_attributes:
                attrs[str(key)] = normalize(value, limits)
        when = self._tracer.clock() if time_ns is None else time_ns
        self.events.append((clip(name, 256), when, attrs))

    def add_link(self, context: SpanContext, attributes: Mapping[str, Any] | None = None) -> None:
        if self._ended or len(self.links) >= self._tracer.limits.max_links:
            return
        limits = self._tracer.limits
        attrs = {str(k): normalize(v, limits) for k, v in (attributes or {}).items()}
        self.links.append((context, attrs))

    def record_exception(self, exc: BaseException, *, escaped: bool = False) -> None:
        """Add the OpenTelemetry ``exception`` event for ``exc``."""
        if self._ended:
            return
        kind = type(exc)
        name = (
            kind.__qualname__
            if kind.__module__ == "builtins"
            else (f"{kind.__module__}.{kind.__qualname__}")
        )
        stack = "".join(traceback.format_exception(kind, exc, exc.__traceback__))
        self.add_event(
            "exception",
            {
                "exception.type": name,
                "exception.message": str(exc),
                "exception.stacktrace": stack,
                "exception.escaped": escaped or None,
            },
        )

    def set_status(self, status: str, message: str = "") -> None:
        """``ok``, ``error`` or ``unset``. Following OpenTelemetry, ``ok`` is final."""
        if self._ended or status not in STATUSES or self.status == "ok":
            return
        self.status = status
        self.status_message = clip(message, 1024) if status == "error" else ""

    def update_name(self, name: str) -> None:
        if not self._ended:
            self.name = clip(name, 1024)

    def end(self, end_ns: int | None = None) -> None:
        """Finish the span and hand it to the exporter. Later calls do nothing."""
        if self._ended:
            return
        self._ended = True
        self.end_ns = max(self._tracer.clock() if end_ns is None else end_ns, self.start_ns)
        self._tracer._finished(self)

    def to_otlp(self) -> dict[str, Any]:
        """This span in the OTLP/JSON encoding."""
        out: dict[str, Any] = {
            "traceId": self.trace_id,
            "spanId": self.span_id,
            "name": self.name,
            "kind": KINDS.get(self.kind, 1),
            "startTimeUnixNano": str(self.start_ns),
            "endTimeUnixNano": str(self.end_ns),
            "attributes": key_values(self.attributes),
        }
        if self.parent_span_id:
            out["parentSpanId"] = self.parent_span_id
        if self._dropped_attributes:
            out["droppedAttributesCount"] = self._dropped_attributes
        if self.events:
            out["events"] = [
                {"timeUnixNano": str(t), "name": n, "attributes": key_values(a)}
                for n, t, a in self.events
            ]
        if self._dropped_events:
            out["droppedEventsCount"] = self._dropped_events
        if self.links:
            out["links"] = [
                {"traceId": c.trace_id, "spanId": c.span_id, "attributes": key_values(a)}
                for c, a in self.links
            ]
        if self.status != "unset":
            status: dict[str, Any] = {"code": STATUSES[self.status]}
            if self.status_message:
                status["message"] = self.status_message
            out["status"] = status
        return out


class NonRecordingSpan:
    """A span that is not sampled (or a tracer that is off): it carries ids so
    that context still propagates, and every other method does nothing."""

    __slots__ = ("_context",)

    recording = False
    ended = False

    def __init__(self, context: SpanContext) -> None:
        self._context = context

    @property
    def context(self) -> SpanContext:
        return self._context

    @property
    def trace_id(self) -> str:
        return self._context.trace_id

    @property
    def span_id(self) -> str:
        return self._context.span_id

    def set_attribute(self, key: str, value: Any) -> None:
        pass

    def set_attributes(self, attributes: Mapping[str, Any]) -> None:
        pass

    def add_event(
        self, name: str, attributes: Mapping[str, Any] | None = None, time_ns: int | None = None
    ) -> None:
        pass

    def add_link(self, context: SpanContext, attributes: Mapping[str, Any] | None = None) -> None:
        pass

    def record_exception(self, exc: BaseException, *, escaped: bool = False) -> None:
        pass

    def set_status(self, status: str, message: str = "") -> None:
        pass

    def update_name(self, name: str) -> None:
        pass

    def end(self, end_ns: int | None = None) -> None:
        pass


AnySpan = Span | NonRecordingSpan


def encode_export(
    spans: Sequence[Span],
    resource: Mapping[str, Any],
    scope_name: str,
    scope_version: str,
) -> dict[str, Any]:
    """An OTLP ``ExportTraceServiceRequest`` (JSON) holding ``spans``."""
    return {
        "resourceSpans": [
            {
                "resource": {"attributes": key_values(resource)},
                "scopeSpans": [
                    {
                        "scope": {"name": scope_name, "version": scope_version},
                        "spans": [s.to_otlp() for s in spans],
                    }
                ],
            }
        ]
    }
