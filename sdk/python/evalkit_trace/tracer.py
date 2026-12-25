"""The tracer: span creation, context propagation, sampling and configuration.

The current span lives in a ``contextvars.ContextVar``, so it follows the
code that is running: each thread and each asyncio task sees its own, a task
created inside a span inherits it, and ``contextvars.copy_context()`` carries
it into a thread pool. Between processes it travels as a W3C
``traceparent`` header (``inject`` and ``extract``).

Sampling is decided once per trace, at its root, from the trace id: the low
56 bits (random under W3C trace context level 2) are compared with
``sample_rate x 2^56``. It is the rule the evalkit receiver uses, so a trace
the SDK keeps at a rate is also kept by a receiver at the same or a higher
rate. A child follows its parent, local or remote, and a span that is not
sampled is a ``NonRecordingSpan``: it costs two random numbers and carries
its ids so that downstream services make the same decision.
"""

from __future__ import annotations

import atexit
import contextvars
import functools
import inspect
import json
import logging
import os
import random
import re
import threading
import time
import urllib.parse
from collections.abc import AsyncIterator, Callable, Generator, Iterator, Mapping, MutableMapping
from dataclasses import dataclass
from types import TracebackType
from typing import Any, overload

from evalkit_trace.export import BatchProcessor, Exporter, OtlpHttpExporter, Stats
from evalkit_trace.spans import KINDS, AnySpan, Limits, NonRecordingSpan, Span, SpanContext

log = logging.getLogger("evalkit_trace")

VERSION = "0.1.0"
# The header that chooses the evalkit project spans are stored in.
PROJECT_HEADER = "Evalkit-Project"
_RANDOM_BITS = 56
_TRACEPARENT = re.compile(r"^([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})(-.*)?$")

_current: contextvars.ContextVar[AnySpan | None] = contextvars.ContextVar(
    "evalkit_trace_span", default=None
)


def current_span() -> AnySpan | None:
    """The span the running code is inside, or None."""
    return _current.get()


def sampled(trace_id: str, rate: float) -> bool:
    """Whether a trace is kept at ``rate``; the evalkit receiver's rule."""
    if rate >= 1:
        return True
    if rate <= 0:
        return False
    return int(trace_id[-14:], 16) < rate * (1 << _RANDOM_BITS)


def _new_trace_id(ids: random.Random | None = None) -> str:
    draw = random.getrandbits if ids is None else ids.getrandbits
    while True:
        n = draw(128)
        if n:
            return f"{n:032x}"


def _new_span_id(ids: random.Random | None = None) -> str:
    draw = random.getrandbits if ids is None else ids.getrandbits
    while True:
        n = draw(64)
        if n:
            return f"{n:016x}"


# What a tracer that is off returns for a span with no parent: no ids at all.
_OFF = NonRecordingSpan(SpanContext("0" * 32, "0" * 16, sampled=False))


class Tracer:
    """Creates spans and sends the sampled ones to ``exporter``.

    With no exporter the tracer is off: every span is a ``NonRecordingSpan``
    that makes no ids, carrying its parent's context (if any) through.

    ``clock`` gives span times in Unix nanoseconds, and ``ids``, a seeded
    ``random.Random``, makes trace and span ids reproducible (tests, replays
    of recorded traffic); by default they come from the ``random`` module.
    """

    def __init__(
        self,
        *,
        exporter: Exporter | None = None,
        service_name: str = "unknown_service",
        resource_attributes: Mapping[str, Any] | None = None,
        sample_rate: float = 1.0,
        capture_content: bool = True,
        max_queue: int = 2048,
        max_batch: int = 512,
        delay: float = 5.0,
        limits: Limits | None = None,
        clock: Callable[[], int] = time.time_ns,
        ids: random.Random | None = None,
    ) -> None:
        if not 0 <= sample_rate <= 1:
            raise ValueError("sample_rate must be between 0 and 1")
        self.sample_rate = sample_rate
        self.capture_content = capture_content
        self.limits = limits or Limits()
        self.clock = clock
        self.ids = ids
        self.resource = {
            "telemetry.sdk.name": "evalkit-trace",
            "telemetry.sdk.language": "python",
            "telemetry.sdk.version": VERSION,
            **dict(resource_attributes or {}),
            "service.name": service_name,
        }
        self.processor = (
            None
            if exporter is None
            else BatchProcessor(
                exporter,
                resource=self.resource,
                scope_name="evalkit_trace",
                scope_version=VERSION,
                max_queue=max_queue,
                max_batch=max_batch,
                delay=delay,
            )
        )

    @property
    def enabled(self) -> bool:
        return self.processor is not None

    # --- spans ------------------------------------------------------------

    def start_span(
        self,
        name: str,
        *,
        kind: str = "internal",
        attributes: Mapping[str, Any] | None = None,
        parent: AnySpan | SpanContext | None = None,
        root: bool = False,
        start_ns: int | None = None,
    ) -> AnySpan:
        """A started span, child of ``parent`` (by default the current span).

        It is not made current; ``span()`` does that. ``root=True`` starts a
        new trace whatever the current span is.
        """
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}")
        if parent is None and not root:
            parent = _current.get()
        if self.processor is None:
            # Off: no ids are made; a parent's context passes through unchanged,
            # so a service with tracing off still forwards its caller's trace.
            if root or parent is None:
                return _OFF
            if isinstance(parent, NonRecordingSpan):
                return parent
            return NonRecordingSpan(parent if isinstance(parent, SpanContext) else parent.context)
        if root or parent is None:
            trace_id, parent_id = _new_trace_id(self.ids), None
            keep = sampled(trace_id, self.sample_rate)
        else:
            ctx = parent if isinstance(parent, SpanContext) else parent.context
            trace_id, parent_id, keep = ctx.trace_id, ctx.span_id, ctx.sampled
        context = SpanContext(trace_id, _new_span_id(self.ids), sampled=keep)
        if not context.sampled:
            return NonRecordingSpan(context)
        span = Span(
            self,
            name,
            context,
            parent_span_id=parent_id,
            kind=kind,
            start_ns=self.clock() if start_ns is None else start_ns,
        )
        if attributes:
            span.set_attributes(attributes)
        return span

    def span(
        self,
        name: str,
        *,
        kind: str = "internal",
        attributes: Mapping[str, Any] | None = None,
        parent: AnySpan | SpanContext | None = None,
        root: bool = False,
    ) -> SpanScope:
        """A context manager (``with`` or ``async with``) that starts a span,
        makes it current, records an exception that escapes, and ends it."""
        return SpanScope(
            lambda: self, name, kind=kind, attributes=attributes, parent=parent, root=root
        )

    @overload
    def trace[**P, R](self, fn: Callable[P, R], /) -> Callable[P, R]: ...

    @overload
    def trace[**P, R](
        self,
        /,
        *,
        name: str | None = None,
        kind: str = "internal",
        attributes: Mapping[str, Any] | None = None,
        capture_args: bool = False,
        capture_result: bool = False,
    ) -> Callable[[Callable[P, R]], Callable[P, R]]: ...

    def trace(
        self,
        fn: Callable[..., Any] | None = None,
        /,
        *,
        name: str | None = None,
        kind: str = "internal",
        attributes: Mapping[str, Any] | None = None,
        capture_args: bool = False,
        capture_result: bool = False,
    ) -> Any:
        """Decorate a function, coroutine function or (async) generator function
        so that each call runs in a span; see the module-level ``trace``."""
        return _decorate(
            lambda: self, fn, _Options(name, kind, attributes, capture_args, capture_result)
        )

    def _finished(self, span: Span) -> None:
        if self.processor is not None:
            self.processor.on_end(span)

    # --- lifecycle --------------------------------------------------------

    def flush(self, timeout: float = 30.0) -> bool:
        """Send every span that has ended; False if that took longer than ``timeout``."""
        return True if self.processor is None else self.processor.force_flush(timeout)

    def shutdown(self, timeout: float = 30.0) -> bool:
        """Flush and stop. Spans that end afterwards are dropped."""
        return True if self.processor is None else self.processor.shutdown(timeout)

    def stats(self) -> Stats:
        return Stats() if self.processor is None else self.processor.stats()


class SpanScope:
    """What ``span()`` returns: usable once, with ``with`` or ``async with``.

    The tracer is looked up on entering, so a scope made before ``configure``
    uses the tracer configured by then.
    """

    __slots__ = ("_args", "_get_tracer", "_span", "_token")

    def __init__(
        self,
        get_tracer: Callable[[], Tracer],
        name: str,
        *,
        kind: str,
        attributes: Mapping[str, Any] | None,
        parent: AnySpan | SpanContext | None,
        root: bool,
    ) -> None:
        self._get_tracer = get_tracer
        self._args = (name, kind, attributes, parent, root)
        self._span: AnySpan | None = None
        self._token: contextvars.Token[AnySpan | None] | None = None

    def __enter__(self) -> AnySpan:
        if self._span is not None:
            raise RuntimeError("a span scope can only be entered once")
        name, kind, attributes, parent, root = self._args
        self._span = self._get_tracer().start_span(
            name, kind=kind, attributes=attributes, parent=parent, root=root
        )
        self._token = _current.set(self._span)
        return self._span

    def __exit__(
        self,
        kind: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        span, token = self._span, self._token
        if span is None or token is None:
            raise RuntimeError("a span scope must be entered before it is exited")
        _reset(token)
        if exc is not None:
            _record_failure(span, exc)
        span.end()

    async def __aenter__(self) -> AnySpan:
        return self.__enter__()

    async def __aexit__(
        self,
        kind: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.__exit__(kind, exc, tb)


def _record_failure(span: AnySpan, exc: BaseException) -> None:
    if isinstance(exc, GeneratorExit):
        return  # a generator closed early by its consumer is not a failure
    span.record_exception(exc, escaped=True)
    span.set_attribute("error.type", type(exc).__qualname__)
    span.set_status("error", str(exc) or type(exc).__qualname__)


@dataclass(frozen=True, slots=True)
class _Options:
    name: str | None
    kind: str
    attributes: Mapping[str, Any] | None
    capture_args: bool
    capture_result: bool


def _decorate(
    get_tracer: Callable[[], Tracer], fn: Callable[..., Any] | None, opts: _Options
) -> Any:
    if opts.kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    if fn is None:
        return lambda f: _decorate(get_tracer, f, opts)
    calls = _Calls(get_tracer, fn, opts)
    if inspect.isasyncgenfunction(fn):
        return _async_generator(calls)
    if inspect.isgeneratorfunction(fn):
        return _generator(calls)
    if inspect.iscoroutinefunction(fn):
        return _coroutine(calls)
    return _function(calls)


class _Calls:
    """What a decorated callable needs to start and finish its span."""

    def __init__(
        self, get_tracer: Callable[[], Tracer], fn: Callable[..., Any], opts: _Options
    ) -> None:
        self.get_tracer = get_tracer
        self.fn = fn
        self.opts = opts
        self.name = opts.name or getattr(fn, "__qualname__", None) or repr(fn)
        self.signature = _signature(fn) if opts.capture_args else None

    def started(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> AnySpan:
        tracer = self.get_tracer()
        span = tracer.start_span(self.name, kind=self.opts.kind, attributes=self.opts.attributes)
        if self.opts.capture_args and span.recording and tracer.capture_content:
            span.set_attribute("input.value", _arguments(self.signature, args, kwargs))
            span.set_attribute("input.mime_type", "application/json")
        return span

    def finished(self, span: AnySpan, value: Any) -> None:
        if self.opts.capture_result and span.recording and self.get_tracer().capture_content:
            span.set_attribute("output.value", _json(value))
            span.set_attribute("output.mime_type", "application/json")
        span.end()


# Each wrapper is a function of the same kind as the one it wraps, so that
# inspect.iscoroutinefunction and friends answer the same for both.


def _function(calls: _Calls) -> Callable[..., Any]:
    fn = calls.fn

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        span = calls.started(args, kwargs)
        try:
            with _Current(span):
                value = fn(*args, **kwargs)
        except BaseException as exc:
            _end(span, exc)
            raise
        calls.finished(span, value)
        return value

    return wrapper


def _coroutine(calls: _Calls) -> Callable[..., Any]:
    fn = calls.fn

    @functools.wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        span = calls.started(args, kwargs)
        try:
            with _Current(span):
                value = await fn(*args, **kwargs)
        except BaseException as exc:
            _end(span, exc)
            raise
        calls.finished(span, value)
        return value

    return wrapper


def _generator(calls: _Calls) -> Callable[..., Any]:
    """The span covers the whole iteration; it is current only while the
    generator runs, never while its consumer does."""
    fn = calls.fn

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Generator[Any, Any, Any]:
        span = calls.started(args, kwargs)
        try:
            with _Current(span):
                gen = fn(*args, **kwargs)
            value = yield from _GenProxy(gen, span)
        except BaseException as exc:
            _end(span, exc)
            raise
        calls.finished(span, value)
        return value

    return wrapper


def _async_generator(calls: _Calls) -> Callable[..., Any]:
    fn = calls.fn

    @functools.wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        span = calls.started(args, kwargs)
        try:
            with _Current(span):
                gen = fn(*args, **kwargs)
            throw: BaseException | None = None
            sent: Any = None
            while True:
                with _Current(span):
                    try:
                        item = await (gen.asend(sent) if throw is None else gen.athrow(throw))
                    except StopAsyncIteration:
                        break
                throw = sent = None
                try:
                    sent = yield item
                except GeneratorExit:
                    with _Current(span):
                        await gen.aclose()
                    raise
                except BaseException as exc:  # thrown in by the consumer
                    throw = exc
        except BaseException as exc:
            _end(span, exc)
            raise
        calls.finished(span, None)

    return wrapper


class _Current:
    """Makes a span current for a block, and restores the previous one after."""

    __slots__ = ("_span", "_token")

    def __init__(self, span: AnySpan) -> None:
        self._span = span

    def __enter__(self) -> None:
        self._token = _current.set(self._span)

    def __exit__(self, *exc: object) -> None:
        _reset(self._token)


def _end(span: AnySpan, failure: BaseException) -> None:
    _record_failure(span, failure)
    span.end()


def _reset(token: contextvars.Token[AnySpan | None]) -> None:
    try:
        _current.reset(token)
    except ValueError:
        # Left in another context than the one it was entered in (an async
        # generator finalised by the event loop): the token cannot be used.
        _current.set(None)


class _GenProxy:
    """Drives a generator with ``span`` current while it runs (and only then),
    passing ``send`` and ``throw`` through, for ``yield from``."""

    __slots__ = ("_gen", "_span")

    def __init__(self, gen: Any, span: AnySpan) -> None:
        self._gen = gen
        self._span = span

    def __iter__(self) -> _GenProxy:
        return self

    def __next__(self) -> Any:
        return self.send(None)

    def send(self, value: Any) -> Any:
        with _Current(self._span):
            return self._gen.send(value)

    def throw(self, kind: Any, value: Any = None, tb: Any = None) -> Any:
        # ``yield from`` passes (type, value, traceback); the one-argument form
        # avoids the deprecated three-argument ``generator.throw``.
        with _Current(self._span):
            return self._gen.throw(kind if value is None else value)

    def close(self) -> None:
        with _Current(self._span):
            self._gen.close()


def _signature(fn: Callable[..., Any]) -> inspect.Signature | None:
    try:
        return inspect.signature(fn)
    except (TypeError, ValueError):  # pragma: no cover - builtins without signatures
        return None


def _arguments(
    signature: inspect.Signature | None, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> str:
    if signature is None:  # pragma: no cover - see _signature
        return _json({"args": list(args), "kwargs": kwargs})
    try:
        bound = signature.bind_partial(*args, **kwargs)
    except TypeError:
        return _json({"args": list(args), "kwargs": kwargs})
    return _json({k: v for k, v in bound.arguments.items() if k not in ("self", "cls")})


def _json(value: Any) -> str:
    return json.dumps(value, default=_jsonable, ensure_ascii=False)


def _jsonable(value: Any) -> Any:
    dump = getattr(value, "model_dump", None)  # pydantic models, SDK responses
    if callable(dump):
        try:
            return dump(mode="json")
        except Exception:  # fall back to str
            return str(value)
    if isinstance(value, set | frozenset | tuple):
        return list(value)
    return str(value)


# --- W3C trace context --------------------------------------------------------


def inject(carrier: MutableMapping[str, str], span: AnySpan | None = None) -> None:
    """Set ``traceparent`` in ``carrier`` (outgoing headers) from ``span``,
    by default the current span. Does nothing outside a span."""
    span = span or _current.get()
    if span is None or span is _OFF:
        return
    ctx = span.context
    carrier["traceparent"] = f"00-{ctx.trace_id}-{ctx.span_id}-{'01' if ctx.sampled else '00'}"


def extract(carrier: Mapping[str, str]) -> SpanContext | None:
    """The remote parent in ``carrier`` (incoming headers), or None when there
    is no valid ``traceparent``. Header names are matched without case."""
    value = carrier.get("traceparent")
    if value is None:
        value = next((v for k, v in carrier.items() if k.lower() == "traceparent"), None)
    if not isinstance(value, str):
        return None
    m = _TRACEPARENT.match(value.strip().lower())
    if m is None:
        return None
    version, trace_id, span_id, flags, rest = m.groups()
    if version == "ff" or (version == "00" and rest):
        return None
    if trace_id == "0" * 32 or span_id == "0" * 16:
        return None
    return SpanContext(trace_id, span_id, sampled=bool(int(flags, 16) & 1), remote=True)


# --- the global tracer and configuration ---------------------------------------

_global: Tracer | None = None
_global_lock = threading.Lock()


def get_tracer() -> Tracer:
    """The tracer the module-level functions use: the last one ``configure``
    made, or one configured from the environment on first use."""
    tracer = _global
    if tracer is not None:
        return tracer
    with _global_lock:
        if _global is None:
            _install(from_env(os.environ))
        assert _global is not None  # noqa: S101
        return _global


def configure(
    endpoint: str | None = None,
    *,
    token: str | None = None,
    project: str | None = None,
    headers: Mapping[str, str] | None = None,
    exporter: Exporter | None = None,
    env: Mapping[str, str] | None = None,
    **options: Any,
) -> Tracer:
    """Make the global tracer and return it, shutting down the one before.

    Anything not given comes from the environment (``env``, by default
    ``os.environ``) as ``from_env`` reads it. ``endpoint`` is the full traces
    URL (``https://evalkit.example/v1/traces``), ``token`` an evalkit API
    token and ``project`` the slug of the evalkit project to store spans in;
    ``options`` are ``Tracer`` arguments (``service_name``,
    ``sample_rate``, ``capture_content``, ``max_queue``, ``max_batch``,
    ``delay``, ``resource_attributes``).
    """
    environ = os.environ if env is None else env
    if exporter is None and endpoint is not None:
        sent = _env_headers(environ)
        sent.update(headers or {})
        if token:
            sent["Authorization"] = f"Bearer {token}"
        if project:
            sent[PROJECT_HEADER] = project
        exporter = OtlpHttpExporter(endpoint, headers=sent, timeout=_timeout(environ))
    tracer = from_env(environ, exporter=exporter, **options)
    with _global_lock:
        _install(tracer)
    return tracer


def _install(tracer: Tracer) -> None:
    global _global
    old, _global = _global, tracer
    if old is not None and old is not tracer:
        old.shutdown(5.0)


def from_env(env: Mapping[str, str], *, exporter: Exporter | None = None, **options: Any) -> Tracer:
    """A tracer configured by the standard OpenTelemetry variables.

    * ``OTEL_SDK_DISABLED=true``: off.
    * ``OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`` (used as is) or
      ``OTEL_EXPORTER_OTLP_ENDPOINT`` (``/v1/traces`` appended); with
      neither, and no exporter given, the tracer is off.
    * ``OTEL_EXPORTER_OTLP_TRACES_HEADERS`` / ``OTEL_EXPORTER_OTLP_HEADERS``
      (``key=value,...``, values URL-encoded); ``EVALKIT_TRACE_TOKEN`` adds
      ``Authorization: Bearer`` and ``EVALKIT_PROJECT`` the ``Evalkit-Project``
      header, which chooses the evalkit project the spans are stored in.
    * ``OTEL_EXPORTER_OTLP_TRACES_TIMEOUT`` / ``OTEL_EXPORTER_OTLP_TIMEOUT`` (ms).
    * ``OTEL_SERVICE_NAME`` and ``OTEL_RESOURCE_ATTRIBUTES``.
    * ``OTEL_TRACES_SAMPLER`` (``always_on``, ``always_off``,
      ``traceidratio``, ``parentbased_*``; a child always follows its
      parent) with ``OTEL_TRACES_SAMPLER_ARG`` as the rate.
    * ``OTEL_BSP_MAX_QUEUE_SIZE``, ``OTEL_BSP_MAX_EXPORT_BATCH_SIZE``,
      ``OTEL_BSP_SCHEDULE_DELAY`` (ms).
    * ``EVALKIT_TRACE_CAPTURE_CONTENT=false`` leaves prompts, completions and
      captured arguments out of spans.

    Only ``http/json`` is spoken; another ``OTEL_EXPORTER_OTLP_TRACES_PROTOCOL``
    is reported and ignored. A malformed value is reported and its default used:
    configuration must not stop the application starting.
    """
    if _flag(env.get("OTEL_SDK_DISABLED"), default=False):
        return Tracer(**options)
    if exporter is None:
        endpoint = env.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
        if not endpoint and env.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
            endpoint = env["OTEL_EXPORTER_OTLP_ENDPOINT"].rstrip("/") + "/v1/traces"
        if endpoint:
            protocol = env.get("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL") or env.get(
                "OTEL_EXPORTER_OTLP_PROTOCOL"
            )
            if protocol and protocol != "http/json":
                log.warning("protocol %r is not supported; sending http/json", protocol)
            try:
                exporter = OtlpHttpExporter(
                    endpoint, headers=_env_headers(env), timeout=_timeout(env)
                )
            except ValueError as exc:
                log.warning("tracing is off: %s", exc)
    resource = dict(_parse_headers(env.get("OTEL_RESOURCE_ATTRIBUTES") or ""))
    resource.update(options.pop("resource_attributes", None) or {})
    settings: dict[str, Any] = {
        "service_name": env.get("OTEL_SERVICE_NAME")
        or resource.pop("service.name", None)
        or "unknown_service",
        "sample_rate": _sample_rate(env),
        "capture_content": _flag(env.get("EVALKIT_TRACE_CAPTURE_CONTENT"), default=True),
        "max_queue": _int(env, "OTEL_BSP_MAX_QUEUE_SIZE", 2048),
        "max_batch": _int(env, "OTEL_BSP_MAX_EXPORT_BATCH_SIZE", 512),
        "delay": _int(env, "OTEL_BSP_SCHEDULE_DELAY", 5000) / 1000,
    }
    settings.update(options)
    settings["max_batch"] = min(settings["max_batch"], settings["max_queue"])
    return Tracer(exporter=exporter, resource_attributes=resource, **settings)


def _env_headers(env: Mapping[str, str]) -> dict[str, str]:
    headers = dict(
        _parse_headers(
            env.get("OTEL_EXPORTER_OTLP_TRACES_HEADERS")
            or env.get("OTEL_EXPORTER_OTLP_HEADERS")
            or ""
        )
    )
    if env.get("EVALKIT_TRACE_TOKEN"):
        headers["Authorization"] = f"Bearer {env['EVALKIT_TRACE_TOKEN']}"
    if env.get("EVALKIT_PROJECT", "").strip():
        headers[PROJECT_HEADER] = env["EVALKIT_PROJECT"].strip()
    return headers


def _parse_headers(text: str) -> Iterator[tuple[str, str]]:
    for item in text.split(","):
        key, sep, value = item.partition("=")
        key = urllib.parse.unquote(key.strip())
        if not sep or not key:
            if item.strip():
                log.warning("ignoring malformed key=value entry %r", item.strip()[:40])
            continue
        yield key, urllib.parse.unquote(value.strip())


def _flag(value: str | None, *, default: bool) -> bool:
    if value is None or not value.strip():
        return default
    v = value.strip().lower()
    if v in ("true", "1", "yes", "on"):
        return True
    if v in ("false", "0", "no", "off"):
        return False
    log.warning("ignoring boolean setting %r", value)
    return default


def _int(env: Mapping[str, str], key: str, default: int) -> int:
    value = env.get(key)
    if value is None or not value.strip():
        return default
    try:
        n = int(value)
    except ValueError:
        n = 0
    if n <= 0:
        log.warning("ignoring %s=%r: a positive integer is required", key, value)
        return default
    return n


def _timeout(env: Mapping[str, str]) -> float:
    key = (
        "OTEL_EXPORTER_OTLP_TRACES_TIMEOUT"
        if env.get("OTEL_EXPORTER_OTLP_TRACES_TIMEOUT")
        else "OTEL_EXPORTER_OTLP_TIMEOUT"
    )
    return _int(env, key, 10_000) / 1000


def _sample_rate(env: Mapping[str, str]) -> float:
    sampler = (env.get("OTEL_TRACES_SAMPLER") or "parentbased_always_on").strip().lower()
    base = sampler.removeprefix("parentbased_")
    if base == "always_on":
        return 1.0
    if base == "always_off":
        return 0.0
    if base != "traceidratio":
        log.warning("sampler %r is not supported; sampling everything", sampler)
        return 1.0
    arg = env.get("OTEL_TRACES_SAMPLER_ARG")
    try:
        rate = float(arg) if arg is not None else 1.0
    except ValueError:
        rate = -1.0
    if not 0 <= rate <= 1:
        log.warning("ignoring OTEL_TRACES_SAMPLER_ARG=%r: a rate in [0, 1] is required", arg)
        return 1.0
    return rate


def _shutdown_global() -> None:  # pragma: no cover - runs at interpreter exit
    tracer = _global
    if tracer is not None:
        tracer.shutdown(5.0)


atexit.register(_shutdown_global)


# --- module-level shortcuts ------------------------------------------------------


def span(
    name: str,
    *,
    kind: str = "internal",
    attributes: Mapping[str, Any] | None = None,
    parent: AnySpan | SpanContext | None = None,
    root: bool = False,
) -> SpanScope:
    """``with span("retrieve") as s:`` on the global tracer."""
    return SpanScope(get_tracer, name, kind=kind, attributes=attributes, parent=parent, root=root)


@overload
def trace[**P, R](fn: Callable[P, R], /) -> Callable[P, R]: ...


@overload
def trace[**P, R](
    *,
    name: str | None = None,
    kind: str = "internal",
    attributes: Mapping[str, Any] | None = None,
    capture_args: bool = False,
    capture_result: bool = False,
) -> Callable[[Callable[P, R]], Callable[P, R]]: ...


def trace(
    fn: Callable[..., Any] | None = None,
    /,
    *,
    name: str | None = None,
    kind: str = "internal",
    attributes: Mapping[str, Any] | None = None,
    capture_args: bool = False,
    capture_result: bool = False,
) -> Any:
    """Run each call of the decorated function in a span on the global tracer.

    Works on functions, coroutine functions, generator functions and async
    generator functions; for a generator the span covers the whole iteration
    and is current only while the generator runs. ``capture_args`` and
    ``capture_result`` record the call's arguments and return value as JSON
    in ``input.value`` and ``output.value`` (unless content capture is off).
    The tracer is looked up at each call, so ``configure`` may come later.
    """
    return _decorate(get_tracer, fn, _Options(name, kind, attributes, capture_args, capture_result))


def flush(timeout: float = 30.0) -> bool:
    return get_tracer().flush(timeout)


def shutdown(timeout: float = 30.0) -> bool:
    return get_tracer().shutdown(timeout)
