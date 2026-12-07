"""OTLP/HTTP JSON trace payloads, parsed without protobuf.

``parse_export`` takes the body of an ``ExportTraceServiceRequest`` in the
OTLP/JSON encoding and returns one ``Span`` per span it accepts, plus the
spans it rejected and why. A body that is not an export request at all (not
JSON, not an object, ``resourceSpans`` not a list) raises ``OtlpError``; a
problem with one span only rejects that span, which the caller reports as an
OTLP partial success.

The JSON encoding differs from protobuf's canonical JSON in a few places the
OTLP specification fixes: trace and span ids are hex strings (not base64), the
enum fields are integers, field names are lowerCamelCase, and 64-bit integers
may arrive as strings or numbers. Both forms are accepted.

On top of the generic span fields, ``Span.genai`` holds what the OpenTelemetry
GenAI semantic conventions say about a model call: the operation, provider,
models, token usage, finish reasons and the messages. Three ways of recording
messages are read, newest first:

* ``gen_ai.input.messages``, ``gen_ai.output.messages`` and
  ``gen_ai.system_instructions`` attributes (JSON strings or structured
  values of role and typed parts);
* the older per-message span events (``gen_ai.system.message``,
  ``gen_ai.user.message``, ``gen_ai.assistant.message``,
  ``gen_ai.tool.message`` and ``gen_ai.choice``);
* the indexed ``gen_ai.prompt.<i>.role/content`` and
  ``gen_ai.completion.<i>.role/content`` attributes many instrumentation
  libraries still emit.

Messages are reduced to ``{"role", "content"}`` with text parts joined, and
tool calls and tool results rendered as one line each, which is what a scorer
reads. The original attributes and events are kept as well.
"""

from __future__ import annotations

import base64
import binascii
import json
import math
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

# Bounds on one export request. A span over a bound is truncated where that is
# harmless (long strings, long lists) and rejected where it is not.
MAX_SPANS = 50_000
MAX_ATTRIBUTES = 256
MAX_EVENTS = 256
MAX_LINKS = 128
MAX_DEPTH = 8
MAX_ARRAY = 1_000
MAX_STRING = 64 * 1024
MAX_NAME = 1_024
MAX_SHORT = 256
TRUNCATED = "…[truncated]"

KINDS = ("unspecified", "internal", "server", "client", "producer", "consumer")
STATUSES = ("unset", "ok", "error")

_TRACE_ID = re.compile(r"^[0-9a-fA-F]{32}$")
_SPAN_ID = re.compile(r"^[0-9a-fA-F]{16}$")
_UINT64 = 2**64
_INDEXED = re.compile(r"^gen_ai\.(prompt|completion)\.(\d{1,4})\.(role|content)$")
_EVENT_ROLES = {
    "gen_ai.system.message": "system",
    "gen_ai.user.message": "user",
    "gen_ai.assistant.message": "assistant",
    "gen_ai.tool.message": "tool",
}


class OtlpError(ValueError):
    """The body is not an OTLP trace export request."""


class SpanError(ValueError):
    """One span is malformed; the rest of the request is still accepted."""


@dataclass(slots=True)
class GenAI:
    operation: str | None = None
    provider: str | None = None
    request_model: str | None = None
    response_model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reasons: list[str] = field(default_factory=list)
    system: list[dict[str, str]] = field(default_factory=list)
    input_messages: list[dict[str, str]] = field(default_factory=list)
    output_messages: list[dict[str, str]] = field(default_factory=list)

    @property
    def input_text(self) -> str | None:
        """The last user message: what the application was asked."""
        for message in reversed(self.input_messages):
            if message["role"] == "user":
                return message["content"]
        return None

    @property
    def output_text(self) -> str | None:
        """Every output message's text, in order: what the model answered."""
        texts = [m["content"] for m in self.output_messages if m["content"]]
        return "\n".join(texts) if texts else None


@dataclass(slots=True)
class Span:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    kind: str
    start_ns: int
    end_ns: int
    status: str
    status_message: str
    service: str
    scope: str
    attributes: dict[str, Any]
    resource: dict[str, Any]
    events: list[dict[str, Any]]
    links: list[dict[str, Any]]
    genai: GenAI | None
    index: int = 0  # position in the export request, counting from 0


@dataclass(frozen=True, slots=True)
class Rejected:
    index: int  # position of the span in the request, counting from 0
    reason: str


@dataclass(slots=True)
class Parsed:
    spans: list[Span]
    rejected: list[Rejected]


def parse_export(body: bytes | str) -> Parsed:
    try:
        doc = json.loads(body)
    except (UnicodeDecodeError, ValueError) as exc:
        raise OtlpError(f"body is not JSON: {exc}") from None
    if not isinstance(doc, dict):
        raise OtlpError("body must be a JSON object with resourceSpans")
    resource_spans = _list(doc, "resourceSpans", OtlpError)
    spans: list[Span] = []
    rejected: list[Rejected] = []
    index = 0
    for rs in resource_spans:
        if not isinstance(rs, dict):
            raise OtlpError("each resourceSpans entry must be an object")
        resource_obj = rs.get("resource")
        resource_obj = {} if resource_obj is None else resource_obj
        if not isinstance(resource_obj, dict):
            raise OtlpError("resource must be an object")
        try:
            resource = attributes(resource_obj.get("attributes"))
        except SpanError as exc:
            raise OtlpError(f"resource attributes: {exc}") from None
        service = _short(resource.get("service.name")) or "unknown_service"
        for ss in _list(rs, "scopeSpans", OtlpError):
            if not isinstance(ss, dict):
                raise OtlpError("each scopeSpans entry must be an object")
            scope_obj = ss.get("scope") or {}
            scope = _short(scope_obj.get("name")) if isinstance(scope_obj, dict) else ""
            for raw in _list(ss, "spans", OtlpError):
                if index >= MAX_SPANS:
                    raise OtlpError(f"more than {MAX_SPANS} spans in one request")
                try:
                    parsed = parse_span(raw, service=service, scope=scope, resource=resource)
                    parsed.index = index
                    spans.append(parsed)
                except SpanError as exc:
                    rejected.append(Rejected(index, str(exc)))
                index += 1
    return Parsed(spans, rejected)


def parse_span(
    raw: Any, *, service: str, scope: str = "", resource: dict[str, Any] | None = None
) -> Span:
    if not isinstance(raw, dict):
        raise SpanError("span must be an object")
    trace_id = _id(raw.get("traceId"), _TRACE_ID, "traceId")
    span_id = _id(raw.get("spanId"), _SPAN_ID, "spanId")
    parent = raw.get("parentSpanId") or None
    parent_span_id = None if parent is None else _id(parent, _SPAN_ID, "parentSpanId")
    name = raw.get("name", "")
    if not isinstance(name, str):
        raise SpanError("name must be a string")
    start = _uint64(raw.get("startTimeUnixNano"), "startTimeUnixNano")
    end = _uint64(raw.get("endTimeUnixNano"), "endTimeUnixNano")
    if start == 0:
        raise SpanError("startTimeUnixNano is missing")
    if end < start:
        raise SpanError("endTimeUnixNano is before startTimeUnixNano")
    kind = raw.get("kind", 0)
    if isinstance(kind, str) and kind.startswith("SPAN_KIND_"):
        # Some exporters write the enum's name instead of its number.
        kind = kind.removeprefix("SPAN_KIND_").lower()
        if kind not in KINDS:
            raise SpanError("kind is not a span kind")
        kind_name = kind
    elif isinstance(kind, int) and not isinstance(kind, bool) and 0 <= kind < len(KINDS):
        kind_name = KINDS[kind]
    else:
        raise SpanError("kind is not a span kind")
    status_obj = raw.get("status")
    status_obj = {} if status_obj is None else status_obj
    if not isinstance(status_obj, dict):
        raise SpanError("status must be an object")
    code = status_obj.get("code", 0)
    if isinstance(code, str) and code.startswith("STATUS_CODE_"):
        code = code.removeprefix("STATUS_CODE_").lower()
        if code not in STATUSES:
            raise SpanError("status.code is not a status code")
        status = code
    elif isinstance(code, int) and not isinstance(code, bool) and 0 <= code < len(STATUSES):
        status = STATUSES[code]
    else:
        raise SpanError("status.code is not a status code")
    message = status_obj.get("message", "")
    if not isinstance(message, str):
        raise SpanError("status.message must be a string")
    attrs = attributes(raw.get("attributes"))
    events = [_event(e) for e in _bounded(raw, "events", MAX_EVENTS)]
    links = [_link(link) for link in _bounded(raw, "links", MAX_LINKS)]
    return Span(
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=parent_span_id,
        name=_clip(name, MAX_NAME),
        kind=kind_name,
        start_ns=start,
        end_ns=end,
        status=status,
        status_message=_clip(message, MAX_STRING),
        service=service,
        scope=scope,
        attributes=attrs,
        resource=resource or {},
        events=events,
        links=links,
        genai=genai(attrs, events),
    )


def attributes(raw: Any) -> dict[str, Any]:
    """OTLP ``KeyValue`` list to a dict. A repeated key keeps its last value,
    as the OpenTelemetry SDKs do."""
    if raw is None:
        return {}
    if not isinstance(raw, list):
        raise SpanError("attributes must be a list")
    out: dict[str, Any] = {}
    for kv in raw:
        if not isinstance(kv, dict) or not isinstance(kv.get("key"), str):
            raise SpanError("each attribute must be an object with a string key")
        key = kv["key"]
        if key not in out and len(out) >= MAX_ATTRIBUTES:
            continue
        out[_clip(key, MAX_SHORT)] = any_value(kv.get("value"))
    return out


def any_value(raw: Any, depth: int = 0) -> Any:
    """OTLP ``AnyValue`` to plain JSON: strings, numbers, booleans, lists, dicts
    and None. Bytes become base64 text; non-finite doubles become strings,
    since JSON has no NaN."""
    if raw is None or raw == {}:
        return None
    if not isinstance(raw, dict) or len(raw) != 1:
        raise SpanError("attribute value must be an object with one value field")
    if depth > MAX_DEPTH:
        raise SpanError(f"attribute value is nested deeper than {MAX_DEPTH}")
    ((kind, value),) = raw.items()
    if kind == "stringValue":
        if not isinstance(value, str):
            raise SpanError("stringValue must be a string")
        return _clip(value, MAX_STRING)
    if kind == "boolValue":
        if not isinstance(value, bool):
            raise SpanError("boolValue must be a boolean")
        return value
    if kind == "intValue":
        return _int64(value)
    if kind == "doubleValue":
        return _double(value)
    if kind == "bytesValue":
        if not isinstance(value, str):
            raise SpanError("bytesValue must be base64 text")
        try:
            base64.b64decode(value, validate=True)
        except binascii.Error:
            raise SpanError("bytesValue is not base64") from None
        return _clip(value, MAX_STRING)
    if kind == "arrayValue":
        items = _values(value, "arrayValue")
        return [any_value(v, depth + 1) for v in items[:MAX_ARRAY]]
    if kind == "kvlistValue":
        items = _values(value, "kvlistValue")
        out: dict[str, Any] = {}
        for kv in items[:MAX_ARRAY]:
            if not isinstance(kv, dict) or not isinstance(kv.get("key"), str):
                raise SpanError("each kvlistValue entry must have a string key")
            out[_clip(kv["key"], MAX_SHORT)] = any_value(kv.get("value"), depth + 1)
        return out
    raise SpanError(f"unknown attribute value field {kind!r}")


def genai(attrs: Mapping[str, Any], events: list[dict[str, Any]]) -> GenAI | None:
    """The GenAI semantic conventions of one span, or None when it has none."""
    if not any(k.startswith("gen_ai.") for k in attrs) and not any(
        e["name"].startswith("gen_ai.") for e in events
    ):
        return None
    g = GenAI(
        operation=_short(attrs.get("gen_ai.operation.name")),
        # gen_ai.system was renamed gen_ai.provider.name; both are in use.
        provider=_short(attrs.get("gen_ai.provider.name") or attrs.get("gen_ai.system")),
        request_model=_short(attrs.get("gen_ai.request.model")),
        response_model=_short(attrs.get("gen_ai.response.model")),
        input_tokens=_count(
            attrs.get("gen_ai.usage.input_tokens", attrs.get("gen_ai.usage.prompt_tokens"))
        ),
        output_tokens=_count(
            attrs.get("gen_ai.usage.output_tokens", attrs.get("gen_ai.usage.completion_tokens"))
        ),
    )
    reasons = attrs.get("gen_ai.response.finish_reasons")
    if isinstance(reasons, str):
        reasons = [reasons]
    if isinstance(reasons, list):
        g.finish_reasons = [_short(r) for r in reasons if isinstance(r, str)]

    if any(
        k in attrs
        for k in ("gen_ai.input.messages", "gen_ai.output.messages", "gen_ai.system_instructions")
    ):
        g.system = [
            {"role": "system", "content": _clip(text, MAX_STRING)}
            for text in [_parts_text(_decoded(attrs.get("gen_ai.system_instructions")))]
            if text
        ]
        g.input_messages = _messages(_decoded(attrs.get("gen_ai.input.messages")))
        g.output_messages = _messages(_decoded(attrs.get("gen_ai.output.messages")))
        for message in _decoded_list(attrs.get("gen_ai.output.messages")):
            reason = message.get("finish_reason") if isinstance(message, dict) else None
            if isinstance(reason, str) and reason not in g.finish_reasons:
                g.finish_reasons.append(_short(reason))
    elif any(e["name"] in _EVENT_ROLES or e["name"] == "gen_ai.choice" for e in events):
        _from_events(g, events)
    else:
        _from_indexed(g, attrs)
    return g


def _from_events(g: GenAI, events: list[dict[str, Any]]) -> None:
    for event in events:
        attrs = event["attributes"]
        if event["name"] == "gen_ai.choice":
            message = _decoded(attrs.get("message"))
            if isinstance(message, dict):
                role = _short(message.get("role")) or "assistant"
                g.output_messages.append(
                    {"role": role, "content": _message_text(message, message.get("content"))}
                )
            else:
                g.output_messages.append(
                    {"role": "assistant", "content": _text(attrs.get("content"))}
                )
            reason = attrs.get("finish_reason")
            if isinstance(reason, str) and reason not in g.finish_reasons:
                g.finish_reasons.append(_short(reason))
        elif event["name"] in _EVENT_ROLES:
            role = _EVENT_ROLES[event["name"]]
            entry = {"role": role, "content": _message_text(attrs, attrs.get("content"))}
            (g.system if role == "system" else g.input_messages).append(entry)


def _from_indexed(g: GenAI, attrs: Mapping[str, Any]) -> None:
    found: dict[tuple[str, int], dict[str, str]] = {}
    for key, value in attrs.items():
        m = _INDEXED.match(key)
        if m is None:
            continue
        side, i, part = m.group(1), int(m.group(2)), m.group(3)
        entry = found.setdefault((side, i), {"role": "", "content": ""})
        entry[part] = _short(value) if part == "role" else _text(value)
    for (side, _), entry in sorted(found.items(), key=lambda item: item[0]):
        if side == "completion":
            entry["role"] = entry["role"] or "assistant"
            g.output_messages.append(entry)
        else:
            entry["role"] = entry["role"] or "user"
            (g.system if entry["role"] == "system" else g.input_messages).append(entry)


def _messages(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    out = []
    for message in value[:MAX_ARRAY]:
        if isinstance(message, dict):
            out.append(
                {
                    "role": _short(message.get("role")) or "user",
                    "content": _message_text(message, message.get("content")),
                }
            )
        elif isinstance(message, str):
            out.append({"role": "user", "content": _clip(message, MAX_STRING)})
    return out


def _message_text(message: Mapping[str, Any], content: Any) -> str:
    """The text of one message: its ``parts`` (current conventions), else its
    ``content``, plus any ``tool_calls`` the older conventions put beside it."""
    text = _parts_text(message["parts"] if "parts" in message else _decoded(content))
    calls = _decoded(message.get("tool_calls"))
    if isinstance(calls, list):
        rendered = [_tool_call(c) for c in calls if isinstance(c, dict)]
        text = "\n".join(t for t in [text, *rendered] if t)
    return _clip(text, MAX_STRING)


def _parts_text(parts: Any) -> str:
    if parts is None:
        return ""
    if isinstance(parts, str):
        return parts
    if isinstance(parts, dict):
        parts = [parts]
    if not isinstance(parts, list):
        return _text(parts)
    lines: list[str] = []
    for part in parts[:MAX_ARRAY]:
        if isinstance(part, str):
            lines.append(part)
        elif isinstance(part, dict):
            kind = part.get("type")
            if kind == "tool_call":
                lines.append(_tool_call(part))
            elif kind == "tool_call_response":
                lines.append(f"[tool result {_text(part.get('id'))}] {_text(part.get('response'))}")
            elif kind == "text" or "content" in part or "text" in part:
                lines.append(_text(part.get("content", part.get("text"))))
            elif kind is not None:
                lines.append(f"[{_short(kind)}]")
            else:
                lines.append(_text(part))  # structured content, not a part
    return "\n".join(line for line in lines if line)


def _tool_call(call: Mapping[str, Any]) -> str:
    fn = call.get("function")
    if isinstance(fn, dict):  # the older OpenAI-shaped {"function": {name, arguments}}
        name, args = fn.get("name"), fn.get("arguments")
    else:
        name, args = call.get("name"), call.get("arguments")
    return f"[tool call {_text(name)}] {_text(args)}".rstrip()


def _decoded(value: Any) -> Any:
    """Attributes that hold structure are often JSON strings."""
    if isinstance(value, str) and value[:1] in "[{":
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _decoded_list(value: Any) -> list[Any]:
    decoded = _decoded(value)
    return decoded if isinstance(decoded, list) else []


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return _clip(value, MAX_STRING)
    return _clip(json.dumps(value, ensure_ascii=False, sort_keys=True), MAX_STRING)


def _short(value: Any) -> str:
    if value is None:
        return ""
    return _clip(value if isinstance(value, str) else str(value), MAX_SHORT)


def _count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    n = int(value)
    return n if 0 <= n < 2**31 else None


def _event(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise SpanError("event must be an object")
    name = raw.get("name", "")
    if not isinstance(name, str):
        raise SpanError("event name must be a string")
    return {
        "name": _clip(name, MAX_SHORT),
        "time_ns": _uint64(raw.get("timeUnixNano"), "event timeUnixNano"),
        "attributes": attributes(raw.get("attributes")),
    }


def _link(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise SpanError("link must be an object")
    return {
        "trace_id": _id(raw.get("traceId"), _TRACE_ID, "link traceId"),
        "span_id": _id(raw.get("spanId"), _SPAN_ID, "link spanId"),
        "attributes": attributes(raw.get("attributes")),
    }


def _id(value: Any, pattern: re.Pattern[str], what: str) -> str:
    if not isinstance(value, str) or not pattern.match(value):
        digits = 32 if pattern is _TRACE_ID else 16
        raise SpanError(f"{what} must be {digits} hex digits")
    if not value.strip("0"):
        raise SpanError(f"{what} is all zeros")
    return value.lower()


def _uint64(value: Any, what: str) -> int:
    if value is None:
        return 0
    if isinstance(value, str) and value.isdigit():
        n = int(value)
    elif isinstance(value, int) and not isinstance(value, bool):
        n = value
    else:
        raise SpanError(f"{what} must be an unsigned integer")
    if not 0 <= n < _UINT64:
        raise SpanError(f"{what} is out of range")
    return n


def _int64(value: Any) -> int:
    if isinstance(value, str):
        try:
            n = int(value)
        except ValueError:
            raise SpanError("intValue must be an integer") from None
    elif isinstance(value, int) and not isinstance(value, bool):
        n = value
    else:
        raise SpanError("intValue must be an integer")
    if not -(2**63) <= n < 2**63:
        raise SpanError("intValue is out of range")
    return n


def _double(value: Any) -> float | str:
    if isinstance(value, str) and value in ("NaN", "Infinity", "-Infinity"):
        return value
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise SpanError("doubleValue must be a number")
    number = float(value)
    return number if math.isfinite(number) else str(value)


def _values(value: Any, what: str) -> list[Any]:
    if value is None or value == {}:
        return []
    if not isinstance(value, dict):
        raise SpanError(f"{what} must be an object")
    items = value.get("values", [])
    if not isinstance(items, list):
        raise SpanError(f"{what}.values must be a list")
    return items


def _list(doc: dict[str, Any], key: str, error: type[ValueError]) -> list[Any]:
    value = doc.get(key)
    if value is None:
        return []
    if not isinstance(value, list):
        raise error(f"{key} must be a list")
    return value


def _bounded(doc: dict[str, Any], key: str, limit: int) -> Iterator[Any]:
    items = _list(doc, key, SpanError)
    yield from items[:limit]


def _clip(value: str, limit: int) -> str:
    """Bound a string and make it storable: PostgreSQL text cannot hold NUL,
    and JSON can carry lone surrogates that UTF-8 cannot encode."""
    if len(value) > limit:
        value = value[: limit - len(TRUNCATED)] + TRUNCATED
    if not value.isascii():
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            value = value.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    return value.replace("\x00", "\ufffd") if "\x00" in value else value
