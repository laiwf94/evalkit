"""Spans for model calls made through the anthropic SDK or an OpenAI-compatible client.

``wrap_anthropic(client)`` and ``wrap_openai(client)`` replace the client's
``create`` methods (and ``messages.stream`` for anthropic) on that client
object only, and return it. Each call becomes a ``client`` span named
``chat {model}`` carrying the OpenTelemetry GenAI semantic conventions the
evalkit receiver reads: ``gen_ai.operation.name``, ``gen_ai.provider.name``,
the request parameters, ``gen_ai.response.id``/``model``/``finish_reasons``,
token usage (input tokens include cached ones, which are also given
separately), and, unless content capture is off, ``gen_ai.system_instructions``,
``gen_ai.input.messages`` and ``gen_ai.output.messages`` as JSON in the
current conventions' role-and-parts form. Images and documents are recorded
by type only, never their data. A failed call records the exception and
``error.type`` and is re-raised unchanged.

Streams are wrapped too: the span stays open while the caller reads the
stream and ends when it is exhausted, closed, or fails, with the answer
assembled from the events. Neither SDK is imported here; the wrappers only
read attributes, so any client with the same shape works.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import json
from collections.abc import Callable, Mapping
from typing import Any
from urllib.parse import urlsplit

from evalkit_trace.spans import AnySpan
from evalkit_trace.tracer import Tracer, _Current, _record_failure, get_tracer

_MARK = "__evalkit_trace_wrapped__"


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _set_many(span: AnySpan, attrs: Mapping[str, Any]) -> None:
    for key, value in attrs.items():
        if value is not None and not (isinstance(value, list | tuple) and not value):
            span.set_attribute(key, value)


def _server(client: Any) -> dict[str, Any]:
    base = _get(client, "base_url")
    if base is None:
        return {}
    try:
        parts = urlsplit(str(base))
        port = parts.port
    except ValueError:
        return {}
    return {"server.address": parts.hostname, "server.port": port}


def _patch(owner: Any, attr: str, make: Callable[[Any], Any]) -> None:
    original = getattr(owner, attr, None)
    if original is None or getattr(original, _MARK, False):
        return
    wrapped = make(original)
    setattr(wrapped, _MARK, True)
    setattr(owner, attr, wrapped)


# --- the anthropic SDK -------------------------------------------------------------


def wrap_anthropic[C](client: C, *, tracer: Tracer | None = None) -> C:
    """Trace ``client.messages.create`` and ``client.messages.stream`` (sync or async
    clients). Wrapping the same client twice changes nothing."""
    messages = client.messages  # type: ignore[attr-defined]
    server = _server(client)

    def make_create(original: Any) -> Any:
        return _wrap_call(
            original,
            tracer=tracer,
            provider="anthropic",
            server=server,
            request=_anthropic_request,
            response=_anthropic_response,
            assembler=_AnthropicStream,
        )

    _patch(messages, "create", make_create)
    _patch(messages, "stream", lambda original: _wrap_stream_manager(original, tracer, server))
    return client


def _anthropic_request(kwargs: Mapping[str, Any], content: bool) -> dict[str, Any]:
    attrs: dict[str, Any] = {
        "gen_ai.request.max_tokens": kwargs.get("max_tokens"),
        "gen_ai.request.stop_sequences": _strings(kwargs.get("stop_sequences")),
    }
    if content:
        system = kwargs.get("system")
        if system:
            parts = (
                [{"type": "text", "content": system}]
                if isinstance(system, str)
                else [_anthropic_part(block) for block in system]
            )
            attrs["gen_ai.system_instructions"] = _dumps(parts)
        messages = kwargs.get("messages") or []
        attrs["gen_ai.input.messages"] = _dumps(
            [
                {"role": _get(m, "role", "user"), "parts": _anthropic_parts(_get(m, "content"))}
                for m in messages
            ]
        )
    return attrs


def _anthropic_parts(content: Any) -> list[dict[str, Any]]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "content": content}]
    return [_anthropic_part(block) for block in content]


def _anthropic_part(block: Any) -> dict[str, Any]:
    kind = _get(block, "type")
    if kind == "text":
        return {"type": "text", "content": _get(block, "text", "")}
    if kind in ("tool_use", "server_tool_use"):
        return {
            "type": "tool_call",
            "id": _get(block, "id"),
            "name": _get(block, "name"),
            "arguments": _get(block, "input"),
        }
    if kind == "tool_result":
        result = _get(block, "content")
        if not isinstance(result, str) and result is not None:
            result = (
                "\n".join(_get(b, "text", "") for b in result if _get(b, "type") == "text")
                or f"[{len(result)} blocks]"
            )
        return {"type": "tool_call_response", "id": _get(block, "tool_use_id"), "response": result}
    if kind == "thinking":
        return {"type": "reasoning", "content": _get(block, "thinking", "")}
    return {"type": str(kind)}  # images, documents, redacted thinking: the type only


def _anthropic_response(span: AnySpan, message: Any, content: bool) -> None:
    usage = _get(message, "usage")
    cache_read = _get(usage, "cache_read_input_tokens") or 0
    cache_write = _get(usage, "cache_creation_input_tokens") or 0
    input_tokens = _get(usage, "input_tokens")
    stop = _get(message, "stop_reason")
    _set_many(
        span,
        {
            "gen_ai.response.id": _get(message, "id"),
            "gen_ai.response.model": _get(message, "model"),
            "gen_ai.response.finish_reasons": [stop] if stop else None,
            "gen_ai.usage.input_tokens": (
                None if input_tokens is None else input_tokens + cache_read + cache_write
            ),
            "gen_ai.usage.output_tokens": _get(usage, "output_tokens"),
            "gen_ai.usage.cache_read.input_tokens": cache_read or None,
            "gen_ai.usage.cache_creation.input_tokens": cache_write or None,
        },
    )
    if content:
        output: dict[str, Any] = {
            "role": _get(message, "role", "assistant"),
            "parts": _anthropic_parts(_get(message, "content") or []),
        }
        if stop:
            output["finish_reason"] = stop
        span.set_attribute("gen_ai.output.messages", _dumps([output]))


class _AnthropicStream:
    """Assembles a message from the raw events of ``create(stream=True)``."""

    def __init__(self) -> None:
        self.message: dict[str, Any] = {"content": [], "usage": {}}
        self._json: dict[int, str] = {}

    def add(self, event: Any) -> None:
        kind = _get(event, "type")
        if kind == "message_start":
            start = _get(event, "message")
            usage = _get(start, "usage")
            self.message.update(
                id=_get(start, "id"), model=_get(start, "model"), role=_get(start, "role")
            )
            for key in (
                "input_tokens",
                "cache_read_input_tokens",
                "cache_creation_input_tokens",
                "output_tokens",
            ):
                if _get(usage, key) is not None:
                    self.message["usage"][key] = _get(usage, key)
        elif kind == "content_block_start":
            block = _get(event, "content_block")
            entry = {"type": _get(block, "type")}
            for key in ("text", "id", "name", "input", "thinking"):
                if _get(block, key) is not None:
                    entry[key] = _get(block, key)
            self.message["content"].append(entry)
        elif kind == "content_block_delta":
            index = _get(event, "index", 0)
            delta = _get(event, "delta")
            if not 0 <= index < len(self.message["content"]):
                return
            block = self.message["content"][index]
            dtype = _get(delta, "type")
            if dtype == "text_delta":
                block["text"] = block.get("text", "") + _get(delta, "text", "")
            elif dtype == "thinking_delta":
                block["thinking"] = block.get("thinking", "") + _get(delta, "thinking", "")
            elif dtype == "input_json_delta":
                self._json[index] = self._json.get(index, "") + _get(delta, "partial_json", "")
        elif kind == "message_delta":
            delta = _get(event, "delta")
            if _get(delta, "stop_reason") is not None:
                self.message["stop_reason"] = _get(delta, "stop_reason")
            usage = _get(event, "usage")
            for key in (
                "output_tokens",
                "input_tokens",
                "cache_read_input_tokens",
                "cache_creation_input_tokens",
            ):
                if _get(usage, key) is not None:
                    self.message["usage"][key] = _get(usage, key)

    def result(self) -> dict[str, Any]:
        for index, text in self._json.items():
            try:
                self.message["content"][index]["input"] = json.loads(text) if text else {}
            except ValueError:
                self.message["content"][index]["input"] = text
        return self.message

    def record(self, span: AnySpan, content: bool) -> None:
        _anthropic_response(span, self.result(), content)


def _wrap_stream_manager(original: Any, tracer: Tracer | None, server: dict[str, Any]) -> Any:
    """``messages.stream(...)`` returns a manager entered with ``with`` (or
    ``async with``); the span covers the time from entering to leaving it."""

    @functools.wraps(original)
    def stream(*args: Any, **kwargs: Any) -> Any:
        return _StreamManager(original(*args, **kwargs), tracer or get_tracer(), server, kwargs)

    return stream


class _StreamManager:
    def __init__(
        self, manager: Any, tracer: Tracer, server: dict[str, Any], kwargs: Mapping[str, Any]
    ) -> None:
        self._manager = manager
        self._tracer = tracer
        self._server = server
        self._kwargs = kwargs
        self._span: AnySpan | None = None
        self._stream: Any = None

    def _start(self) -> None:
        self._span = _start(
            self._tracer, "anthropic", self._server, self._kwargs, _anthropic_request
        )

    def _finish(self, exc: BaseException | None) -> None:
        span = self._span
        if span is None:  # pragma: no cover - entered first
            return
        snapshot = None
        with contextlib.suppress(Exception):  # no event arrived yet
            snapshot = self._stream.current_message_snapshot
        if snapshot is not None:
            _anthropic_response(span, snapshot, self._tracer.capture_content)
        if exc is not None:
            _record_failure(span, exc)
        span.end()

    def __enter__(self) -> Any:
        self._start()
        try:
            self._stream = self._manager.__enter__()
        except BaseException as exc:
            self._finish(exc)
            raise
        return self._stream

    def __exit__(self, kind: Any, exc: BaseException | None, tb: Any) -> Any:
        try:
            return self._manager.__exit__(kind, exc, tb)
        finally:
            self._finish(exc)

    async def __aenter__(self) -> Any:
        self._start()
        try:
            self._stream = await self._manager.__aenter__()
        except BaseException as exc:
            self._finish(exc)
            raise
        return self._stream

    async def __aexit__(self, kind: Any, exc: BaseException | None, tb: Any) -> Any:
        try:
            return await self._manager.__aexit__(kind, exc, tb)
        finally:
            self._finish(exc)


# --- OpenAI-compatible clients ---------------------------------------------------


def wrap_openai[C](client: C, *, provider: str = "openai", tracer: Tracer | None = None) -> C:
    """Trace ``client.chat.completions.create`` (sync or async, streaming or not)
    on the openai SDK or any client with its shape. ``provider`` is the
    ``gen_ai.provider.name`` to record (a self-hosted server's own name, say)."""
    completions = client.chat.completions  # type: ignore[attr-defined]
    server = _server(client)
    _patch(
        completions,
        "create",
        lambda original: _wrap_call(
            original,
            tracer=tracer,
            provider=provider,
            server=server,
            request=_openai_request,
            response=_openai_response,
            assembler=_OpenAIStream,
        ),
    )
    return client


def _openai_request(kwargs: Mapping[str, Any], content: bool) -> dict[str, Any]:
    stop = kwargs.get("stop")
    attrs: dict[str, Any] = {
        "gen_ai.request.max_tokens": kwargs.get("max_completion_tokens", kwargs.get("max_tokens")),
        "gen_ai.request.temperature": kwargs.get("temperature"),
        "gen_ai.request.top_p": kwargs.get("top_p"),
        "gen_ai.request.frequency_penalty": kwargs.get("frequency_penalty"),
        "gen_ai.request.presence_penalty": kwargs.get("presence_penalty"),
        "gen_ai.request.seed": kwargs.get("seed"),
        "gen_ai.request.choice.count": kwargs.get("n") if kwargs.get("n", 1) != 1 else None,
        "gen_ai.request.stop_sequences": [stop] if isinstance(stop, str) else _strings(stop),
    }
    if content:
        attrs["gen_ai.input.messages"] = _dumps(
            [_openai_message(m) for m in kwargs.get("messages") or []]
        )
    return attrs


def _openai_message(message: Any) -> dict[str, Any]:
    role = _get(message, "role", "user")
    parts: list[dict[str, Any]] = []
    content = _get(message, "content")
    if role == "tool":
        parts.append(
            {
                "type": "tool_call_response",
                "id": _get(message, "tool_call_id"),
                "response": _openai_text(content),
            }
        )
    elif isinstance(content, str):
        parts.append({"type": "text", "content": content})
    elif content:
        for part in content:
            kind = _get(part, "type")
            if kind == "text":
                parts.append({"type": "text", "content": _get(part, "text", "")})
            else:
                parts.append({"type": str(kind)})
    for call in _get(message, "tool_calls") or []:
        fn = _get(call, "function")
        parts.append(
            {
                "type": "tool_call",
                "id": _get(call, "id"),
                "name": _get(fn, "name"),
                "arguments": _arguments(_get(fn, "arguments")),
            }
        )
    return {"role": role, "parts": parts}


def _openai_text(content: Any) -> str | None:
    if content is None or isinstance(content, str):
        return content
    return "\n".join(_get(p, "text", "") for p in content if _get(p, "type") == "text")


def _arguments(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except ValueError:
            return raw
    return raw


def _openai_response(span: AnySpan, response: Any, content: bool) -> None:
    usage = _get(response, "usage")
    details = _get(usage, "prompt_tokens_details")
    choices = _get(response, "choices") or []
    reasons = [r for r in (_get(c, "finish_reason") for c in choices) if r]
    _set_many(
        span,
        {
            "gen_ai.response.id": _get(response, "id"),
            "gen_ai.response.model": _get(response, "model"),
            "gen_ai.response.finish_reasons": reasons,
            "gen_ai.usage.input_tokens": _get(usage, "prompt_tokens"),
            "gen_ai.usage.output_tokens": _get(usage, "completion_tokens"),
            "gen_ai.usage.cache_read.input_tokens": _get(details, "cached_tokens") or None,
        },
    )
    if content:
        outputs = []
        for choice in choices:
            output = _openai_message(_get(choice, "message") or {"role": "assistant"})
            if _get(choice, "finish_reason"):
                output["finish_reason"] = _get(choice, "finish_reason")
            outputs.append(output)
        span.set_attribute("gen_ai.output.messages", _dumps(outputs))


class _OpenAIStream:
    """Assembles choices from ``chat.completion.chunk`` objects."""

    def __init__(self) -> None:
        self.response: dict[str, Any] = {"choices": []}
        self._choices: dict[int, dict[str, Any]] = {}

    def add(self, chunk: Any) -> None:
        for key in ("id", "model"):
            if _get(chunk, key) is not None:
                self.response[key] = _get(chunk, key)
        if _get(chunk, "usage") is not None:
            self.response["usage"] = _get(chunk, "usage")
        for choice in _get(chunk, "choices") or []:
            index = _get(choice, "index", 0)
            state = self._choices.setdefault(
                index, {"role": "assistant", "content": "", "tool_calls": {}, "finish": None}
            )
            delta = _get(choice, "delta") or {}
            if _get(delta, "role"):
                state["role"] = _get(delta, "role")
            if _get(delta, "content"):
                state["content"] += _get(delta, "content")
            for call in _get(delta, "tool_calls") or []:
                slot = state["tool_calls"].setdefault(
                    _get(call, "index", 0), {"id": None, "name": "", "arguments": ""}
                )
                if _get(call, "id"):
                    slot["id"] = _get(call, "id")
                fn = _get(call, "function") or {}
                slot["name"] += _get(fn, "name") or ""
                slot["arguments"] += _get(fn, "arguments") or ""
            if _get(choice, "finish_reason"):
                state["finish"] = _get(choice, "finish_reason")

    def result(self) -> dict[str, Any]:
        choices = []
        for index in sorted(self._choices):
            state = self._choices[index]
            message: dict[str, Any] = {"role": state["role"], "content": state["content"] or None}
            if state["tool_calls"]:
                message["tool_calls"] = [
                    {
                        "id": c["id"],
                        "type": "function",
                        "function": {"name": c["name"], "arguments": c["arguments"]},
                    }
                    for _, c in sorted(state["tool_calls"].items())
                ]
            choices.append({"index": index, "message": message, "finish_reason": state["finish"]})
        return {**self.response, "choices": choices}

    def record(self, span: AnySpan, content: bool) -> None:
        _openai_response(span, self.result(), content)


# --- shared machinery ------------------------------------------------------------


def _strings(value: Any) -> list[str] | None:
    if not value or isinstance(value, str):
        return None
    return [str(v) for v in value]


def _start(
    tracer: Tracer,
    provider: str,
    server: Mapping[str, Any],
    kwargs: Mapping[str, Any],
    request: Callable[[Mapping[str, Any], bool], dict[str, Any]],
) -> AnySpan:
    model = kwargs.get("model")
    span = tracer.start_span(f"chat {model}" if model else "chat", kind="client")
    if span.recording:
        _set_many(
            span,
            {
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": provider,
                "gen_ai.request.model": model,
                **server,
                **request(kwargs, tracer.capture_content),
            },
        )
    return span


def _wrap_call(
    original: Any,
    *,
    tracer: Tracer | None,
    provider: str,
    server: Mapping[str, Any],
    request: Callable[[Mapping[str, Any], bool], dict[str, Any]],
    response: Callable[[AnySpan, Any, bool], None],
    assembler: Callable[[], Any],
) -> Any:
    def begin(kwargs: Mapping[str, Any]) -> tuple[Tracer, AnySpan]:
        t = tracer or get_tracer()
        return t, _start(t, provider, server, kwargs, request)

    def failed(span: AnySpan, exc: BaseException) -> None:
        _record_failure(span, exc)
        span.end()

    def settle(t: Tracer, span: AnySpan, kwargs: Mapping[str, Any], result: Any) -> Any:
        if kwargs.get("stream"):
            return _TracedStream(result, span, assembler(), t.capture_content)
        if span.recording:
            response(span, result, t.capture_content)
        span.end()
        return result

    async def awaited(t: Tracer, span: AnySpan, kwargs: Mapping[str, Any], pending: Any) -> Any:
        try:
            with _Current(span):
                result = await pending
        except BaseException as exc:
            failed(span, exc)
            raise
        return settle(t, span, kwargs, result)

    if inspect.iscoroutinefunction(original):

        @functools.wraps(original)
        async def acreate(*args: Any, **kwargs: Any) -> Any:
            t, span = begin(kwargs)
            with _Current(span):
                pending = original(*args, **kwargs)
            return await awaited(t, span, kwargs, pending)

        return acreate

    @functools.wraps(original)
    def create(*args: Any, **kwargs: Any) -> Any:
        # The anthropic SDK's async create is a plain function that returns a
        # coroutine, so an awaitable result is handled here as well.
        t, span = begin(kwargs)
        try:
            with _Current(span):
                result = original(*args, **kwargs)
        except BaseException as exc:
            failed(span, exc)
            raise
        if inspect.isawaitable(result):
            return awaited(t, span, kwargs, result)
        return settle(t, span, kwargs, result)

    return create


class _TracedStream:
    """A sync or async stream of events that ends its span when it finishes.

    Iteration, ``with``/``async with`` and ``close`` behave as the wrapped
    stream's do; any other attribute is the wrapped stream's.
    """

    def __init__(self, stream: Any, span: AnySpan, assembler: Any, content: bool) -> None:
        self._stream = stream
        self._span = span
        self._assembler = assembler
        self._content = content
        self._iterator: Any = None
        self._done = False

    def _finish(self, exc: BaseException | None = None) -> None:
        if self._done:
            return
        self._done = True
        if self._span.recording:
            self._assembler.record(self._span, self._content)
        if exc is not None:
            _record_failure(self._span, exc)
        self._span.end()

    def __iter__(self) -> _TracedStream:
        self._iterator = iter(self._stream)
        return self

    def __next__(self) -> Any:
        if self._iterator is None:
            self._iterator = iter(self._stream)
        try:
            item = next(self._iterator)
        except StopIteration:
            self._finish()
            raise
        except BaseException as exc:
            self._finish(exc)
            raise
        self._assembler.add(item)
        return item

    def __aiter__(self) -> _TracedStream:
        self._iterator = self._stream.__aiter__()
        return self

    async def __anext__(self) -> Any:
        if self._iterator is None:
            self._iterator = self._stream.__aiter__()
        try:
            item = await self._iterator.__anext__()
        except StopAsyncIteration:
            self._finish()
            raise
        except BaseException as exc:
            self._finish(exc)
            raise
        self._assembler.add(item)
        return item

    def close(self) -> Any:
        try:
            closing = getattr(self._stream, "close", None)
            return closing() if closing is not None else None
        finally:
            self._finish()

    def __enter__(self) -> _TracedStream:
        return self

    def __exit__(self, kind: Any, exc: BaseException | None, tb: Any) -> None:
        try:
            closing = getattr(self._stream, "close", None)
            if closing is not None:
                closing()
        finally:
            self._finish(exc)

    async def __aenter__(self) -> _TracedStream:
        return self

    async def __aexit__(self, kind: Any, exc: BaseException | None, tb: Any) -> None:
        try:
            closing = getattr(self._stream, "close", None)
            if closing is not None:
                result = closing()
                if inspect.isawaitable(result):
                    await result
        finally:
            self._finish(exc)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)
