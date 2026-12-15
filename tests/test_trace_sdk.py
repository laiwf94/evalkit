"""The tracing SDK (sdk/python/evalkit_trace): spans, context, sampling, export, config.

Everything the SDK sends is read back with the server's own parser
(``evalkit.otlp.parse_export``), so a field the receiver would refuse or
misread fails here. tests/test_trace_sdk_wrappers.py covers the model-client
wrappers and sends traces over HTTP to a running evalkit server.
"""

from __future__ import annotations

import asyncio
import contextvars
import gzip
import json
import logging
import math
import random
import threading
import time
from collections.abc import Generator, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import Any

import pytest
from pydantic import BaseModel

import evalkit_trace as et
from evalkit.otlp import Span as ParsedSpan
from evalkit.otlp import parse_export
from evalkit.traces import sampled as server_sampled
from evalkit_trace import tracer as tracer_module


@pytest.fixture(autouse=True)
def no_global_tracer() -> Iterator[None]:
    """Each test starts and ends without a process-wide tracer."""

    def reset() -> None:
        old, tracer_module._global = tracer_module._global, None
        if old is not None:
            old.shutdown(1.0)

    reset()
    yield
    reset()


def memory_tracer(**kw: Any) -> tuple[et.Tracer, et.InMemoryExporter]:
    exporter = et.InMemoryExporter()
    return et.Tracer(exporter=exporter, service_name="svc", **kw), exporter


def parsed(exporter: et.InMemoryExporter) -> list[ParsedSpan]:
    """Every exported span as the evalkit receiver reads it, none refused."""
    spans: list[ParsedSpan] = []
    for request in exporter.requests:
        result = parse_export(json.dumps(request))
        assert result.rejected == []
        spans.extend(result.spans)
    return spans


def by_name(spans: list[ParsedSpan]) -> dict[str, ParsedSpan]:
    return {s.name: s for s in spans}


# --- spans and their encoding ---------------------------------------------------------


def test_attribute_values_round_trip_through_the_receiver() -> None:
    t, exp = memory_tracer()

    class Opaque:
        def __str__(self) -> str:
            return "opaque!"

    with t.span("values") as s:
        s.set_attributes(
            {
                "str": "text",
                "bool": True,
                "int": -42,
                "big": 2**70,
                "float": 0.5,
                "nan": math.nan,
                "inf": -math.inf,
                "bytes": b"\x00\x01",
                "list": [1, "two", 3.0, None],
                "tuple": (True, False),
                "set": {7},
                "dict": {"a": 1, "nested": {"b": [1, 2]}},
                "wide": {str(i): i for i in range(1_500)},
                "object": Opaque(),
                "none": None,
            }
        )
    t.flush()
    attrs = parsed(exp)[0].attributes
    assert attrs["str"] == "text"
    assert attrs["bool"] is True
    assert attrs["int"] == -42
    assert attrs["big"] == str(2**70)  # beyond int64: sent as a string
    assert attrs["float"] == 0.5
    assert attrs["nan"] == "NaN"
    assert attrs["inf"] == "-Infinity"
    assert attrs["bytes"] == "AAE="
    assert attrs["list"] == [1, "two", 3.0]
    assert attrs["tuple"] == [True, False]
    assert attrs["set"] == [7]
    assert attrs["dict"] == {"a": 1, "nested": {"b": [1, 2]}}
    assert len(attrs["wide"]) == 1_000  # mappings and lists keep their first 1,000 items
    assert attrs["object"] == "opaque!"
    assert "none" not in attrs


def test_values_are_copied_and_bounded_when_set() -> None:
    limits = et.Limits(max_attributes=3, max_events=2, max_links=1, max_string=20, max_items=3)
    t, exp = memory_tracer(limits=limits)
    items = [1, 2]
    deep: Any = "bottom"
    for _ in range(12):
        deep = [deep]
    with t.span("bounded") as s:
        s.set_attribute("items", items)
        items.append(99)  # changing the list later does not change the span
        s.set_attribute("long", "x" * 50)
        s.set_attribute("many", list(range(10)))
        s.set_attribute("dropped", 1)
        s.set_attribute("long", "replaced")  # an existing key is always replaced
        s.add_event("one", {"deep": deep, "skip": None})
        s.add_event("two")
        s.add_event("three")
        s.add_link(et.SpanContext("1" * 32, "2" * 16), {"why": "batch"})
        s.add_link(et.SpanContext("3" * 32, "4" * 16))
    t.flush()
    raw = exp.spans[0]
    assert raw["droppedAttributesCount"] == 1
    assert raw["droppedEventsCount"] == 1
    span = parsed(exp)[0]
    assert span.attributes == {"items": [1, 2], "long": "replaced", "many": [0, 1, 2]}
    assert [e["name"] for e in span.events] == ["one", "two"]
    flattened = span.events[0]["attributes"]["deep"]
    for _ in range(8):
        flattened = flattened[0]
    assert isinstance(flattened, str)  # nesting past 8 levels is kept as text
    assert span.links == [
        {"trace_id": "1" * 32, "span_id": "2" * 16, "attributes": {"why": "batch"}}
    ]
    s2 = t.start_span("clip")
    s2.set_attribute("t", "y" * 21)
    assert isinstance(s2, et.Span)
    assert s2.attributes["t"] == "y" * 8 + "…[truncated]"


def test_status_kinds_names_and_ending() -> None:
    clock = iter(range(1_000, 10_000, 100))
    t, exp = memory_tracer(clock=lambda: next(clock))
    s = t.start_span("first", kind="server")
    assert isinstance(s, et.Span)
    s.update_name("renamed")
    s.set_status("error", "bad")
    s.set_status("ok")
    s.set_status("error", "ignored: ok is final")
    s.set_status("nonsense")
    s.end()
    s.end(5)  # a second end changes nothing
    s.set_attribute("late", 1)
    s.add_event("late")
    s.add_link(et.SpanContext("1" * 32, "2" * 16))
    s.record_exception(ValueError("late"))
    s.set_status("error", "late")
    s.update_name("late")
    assert s.ended
    other = t.start_span("backwards", kind="consumer", start_ns=50_000)
    other.end(10)  # an end before the start is clamped to the start
    with pytest.raises(ValueError, match="kind must be one of"):
        t.start_span("x", kind="sideways")
    t.flush()
    spans = by_name(parsed(exp))
    first = spans["renamed"]
    assert (first.kind, first.status, first.status_message) == ("server", "ok", "")
    assert first.attributes == {}
    assert first.end_ns == first.start_ns + 100
    back = spans["backwards"]
    assert (back.kind, back.start_ns, back.end_ns) == ("consumer", 50_000, 50_000)


def test_an_escaping_exception_is_recorded_and_reraised() -> None:
    t, exp = memory_tracer()

    class CustomError(Exception):
        pass

    with pytest.raises(CustomError), t.span("fails"):
        raise CustomError("broken pipe")
    with pytest.raises(KeyError), t.span("builtin"):
        raise KeyError("k")
    t.flush()
    spans = by_name(parsed(exp))
    fails = spans["fails"]
    assert (fails.status, fails.status_message) == ("error", "broken pipe")
    assert (
        fails.attributes["error.type"]
        == "test_an_escaping_exception_is_recorded_and_reraised.<locals>.CustomError"
    )
    (event,) = fails.events
    assert event["name"] == "exception"
    assert event["attributes"]["exception.type"].endswith(".CustomError")
    assert event["attributes"]["exception.type"].startswith("tests.test_trace_sdk.")
    assert event["attributes"]["exception.message"] == "broken pipe"
    assert "raise CustomError" in event["attributes"]["exception.stacktrace"]
    assert event["attributes"]["exception.escaped"] is True
    assert spans["builtin"].events[0]["attributes"]["exception.type"] == "KeyError"


def test_a_span_scope_is_used_once() -> None:
    t, _ = memory_tracer()
    scope = t.span("once")
    with pytest.raises(RuntimeError, match="entered before"):
        scope.__exit__(None, None, None)
    with scope:
        pass
    with pytest.raises(RuntimeError, match="only be entered once"), scope:
        pass


# --- context ------------------------------------------------------------------------


def test_spans_nest_through_the_current_context() -> None:
    t, exp = memory_tracer()
    assert et.current_span() is None
    with t.span("root") as root:
        assert et.current_span() is root
        with t.span("child") as child:
            assert et.current_span() is child
            grandchild = t.start_span("grandchild")  # started, not made current
            assert et.current_span() is child
            grandchild.end()
        with t.span("detached", root=True) as detached:
            assert detached.trace_id != root.trace_id
        with t.span("explicit", parent=grandchild):
            pass
        with t.span("from context", parent=child.context):
            pass
        assert et.current_span() is root
    assert et.current_span() is None
    t.flush()
    spans = by_name(parsed(exp))
    assert spans["root"].parent_span_id is None
    assert spans["child"].parent_span_id == root.span_id
    assert spans["grandchild"].parent_span_id == child.span_id
    assert spans["detached"].parent_span_id is None
    assert spans["explicit"].parent_span_id == grandchild.span_id
    assert spans["from context"].parent_span_id == child.span_id
    assert {s.trace_id for n, s in spans.items() if n != "detached"} == {root.trace_id}


def test_a_scope_left_in_another_context_still_restores_one() -> None:
    t, _ = memory_tracer()
    scope = t.span("moved")
    ctx = contextvars.copy_context()
    ctx.run(scope.__enter__)  # entered in one context ...
    scope.__exit__(None, None, None)  # ... and left in another, as event loops can do
    assert et.current_span() is None


def test_context_follows_threads_and_tasks() -> None:
    t, exp = memory_tracer()

    def work(name: str) -> str:
        with t.span(name) as s:
            return s.span_id

    async def task(name: str) -> str:
        await asyncio.sleep(0)
        with t.span(name) as s:
            await asyncio.sleep(0)
            return s.span_id

    async def gather() -> list[str]:
        async with t.span("async root"):
            return list(await asyncio.gather(task("a"), task("b")))

    with t.span("root") as root:
        plain = threading.Thread(target=work, args=("bare thread",))
        plain.start()
        plain.join()
        ctx = contextvars.copy_context()
        with ThreadPoolExecutor(2) as pool:
            copied = pool.submit(ctx.run, work, "copied context").result()
    asyncio.run(gather())
    t.flush()
    spans = by_name(parsed(exp))
    assert spans["bare thread"].parent_span_id is None  # a new thread starts empty
    assert spans["copied context"].parent_span_id == root.span_id
    assert spans["copied context"].span_id == copied
    async_root = spans["async root"]
    assert spans["a"].parent_span_id == async_root.span_id
    assert spans["b"].parent_span_id == async_root.span_id


# --- the decorator --------------------------------------------------------------------


class Order(BaseModel):
    id: int
    items: list[str]


def test_trace_decorates_functions_and_coroutines() -> None:
    t, exp = memory_tracer()

    @t.trace
    def plain(x: int) -> int:
        current = et.current_span()
        assert current is not None
        assert current.recording
        return x + 1

    @t.trace(
        name="lookup",
        kind="client",
        attributes={"db": "orders"},
        capture_args=True,
        capture_result=True,
    )
    def lookup(self: object, order: Order, *, verbose: bool = False) -> dict[str, Any]:
        return {"order": order, "tags": {"vip"}, "when": datetime(2026, 1, 2, tzinfo=UTC)}

    @t.trace(capture_args=True)
    async def coro(n: int) -> int:
        await asyncio.sleep(0)
        span = et.current_span()
        assert span is not None
        return n * 2

    @t.trace
    async def broken() -> None:
        raise RuntimeError("async failure")

    assert plain(1) == 2
    assert plain.__name__ == "plain"
    assert lookup(object(), Order(id=7, items=["tea"]), verbose=True)["tags"] == {"vip"}
    assert asyncio.run(coro(4)) == 8
    with pytest.raises(RuntimeError):
        asyncio.run(broken())
    import inspect

    assert inspect.iscoroutinefunction(coro)
    t.flush()
    spans = by_name(parsed(exp))
    assert spans["test_trace_decorates_functions_and_coroutines.<locals>.plain"].attributes == {}
    lk = spans["lookup"]
    assert lk.kind == "client"
    assert lk.attributes["db"] == "orders"
    assert json.loads(lk.attributes["input.value"]) == {
        "order": {"id": 7, "items": ["tea"]},
        "verbose": True,
    }
    assert json.loads(lk.attributes["output.value"]) == {
        "order": {"id": 7, "items": ["tea"]},
        "tags": ["vip"],
        "when": "2026-01-02 00:00:00+00:00",
    }
    assert lk.attributes["output.mime_type"] == "application/json"
    coro_span = spans["test_trace_decorates_functions_and_coroutines.<locals>.coro"]
    assert json.loads(coro_span.attributes["input.value"]) == {"n": 4}
    assert spans["test_trace_decorates_functions_and_coroutines.<locals>.broken"].status == "error"


def test_captured_arguments_fall_back_when_they_do_not_bind() -> None:
    t, exp = memory_tracer()

    class Broken(BaseModel):
        x: int

        def model_dump(self, **kw: Any) -> Any:
            raise TypeError("cannot dump")

    @t.trace(capture_args=True, capture_result=True)
    def strict(a: int) -> Broken:
        return Broken(x=a)

    with pytest.raises(TypeError):
        strict(1, 2)  # type: ignore[call-arg]
    assert strict(3).x == 3
    t.flush()
    first, second = parsed(exp)
    assert json.loads(first.attributes["input.value"]) == {"args": [1, 2], "kwargs": {}}
    assert first.status == "error"
    assert second.attributes["output.value"] == json.dumps("x=3")


def test_capture_is_off_when_content_capture_is_off() -> None:
    t, exp = memory_tracer(capture_content=False)

    @t.trace(capture_args=True, capture_result=True)
    def secret(password: str) -> str:
        return password[::-1]

    assert secret("hunter2") == "2retnuh"
    t.flush()
    assert parsed(exp)[0].attributes == {}


def test_trace_decorates_generators() -> None:
    t, exp = memory_tracer()
    seen: list[str | None] = []

    @t.trace(capture_result=True)
    def counter(n: int) -> Generator[int, int | None, int]:
        total = 0
        for i in range(n):
            span = et.current_span()
            assert isinstance(span, et.Span)
            seen.append(span.name)
            got = yield i
            total += got or 0
        return total

    @t.trace
    def echo() -> Any:
        try:
            while True:
                yield "ready"
        except ValueError:
            yield "recovered"

    def driver() -> Generator[int, int | None, int]:
        return (yield from counter(3))

    gen = driver()
    assert next(gen) == 0
    assert et.current_span() is None  # never current while the consumer runs
    assert gen.send(10) == 1
    assert gen.send(20) == 2
    with pytest.raises(StopIteration) as stop:
        gen.send(30)
    assert stop.value.value == 60
    assert seen == ["test_trace_decorates_generators.<locals>.counter"] * 3

    e = echo()
    assert next(e) == "ready"
    assert e.throw(ValueError("boom")) == "recovered"
    e.close()

    early = counter(5)
    next(early)
    early.close()  # closing early is not a failure

    failing = counter(2)
    next(failing)
    with pytest.raises(KeyError):
        failing.throw(KeyError("thrown"))
    t.flush()
    spans = parsed(exp)
    assert [s.status for s in spans] == ["unset", "unset", "unset", "error"]
    assert spans[0].attributes["output.value"] == "60"
    assert spans[3].events[0]["attributes"]["exception.type"] == "KeyError"


def test_trace_decorates_async_generators() -> None:
    t, exp = memory_tracer()

    @t.trace
    async def stream(n: int) -> Any:
        for i in range(n):
            span = et.current_span()
            assert isinstance(span, et.Span)
            got = yield (i, span.name)
            if got == "stop":
                return

    @t.trace
    async def resilient() -> Any:
        try:
            yield "first"
        except ValueError:
            yield "handled"
        raise RuntimeError("after the throw")

    async def main() -> None:
        assert [i async for i, _ in stream(3)] == [0, 1, 2]
        gen = stream(5)
        assert await gen.__anext__() == (0, "test_trace_decorates_async_generators.<locals>.stream")
        assert et.current_span() is None
        with pytest.raises(StopAsyncIteration):
            await gen.asend("stop")
        early = stream(5)
        await early.__anext__()
        await early.aclose()
        r = resilient()
        assert await r.__anext__() == "first"
        assert await r.athrow(ValueError("x")) == "handled"
        with pytest.raises(RuntimeError, match="after the throw"):
            await r.__anext__()

    asyncio.run(main())
    t.flush()
    import inspect

    assert inspect.isasyncgenfunction(stream)
    spans = parsed(exp)
    assert [s.status for s in spans] == ["unset", "unset", "unset", "error"]


def test_decorator_arguments_are_checked() -> None:
    t, _ = memory_tracer()
    with pytest.raises(ValueError, match="kind must be one of"):
        t.trace(kind="sideways")


# --- sampling -----------------------------------------------------------------------


def test_sampling_keeps_the_rate_and_agrees_with_the_receiver() -> None:
    random.seed(7)
    t, exp = memory_tracer(sample_rate=0.25, max_queue=30_000, max_batch=512)
    n = 20_000
    kept = 0
    for _ in range(n):
        with t.span("root") as root:
            with t.span("child") as child:
                assert child.recording == root.recording
            assert root.recording == server_sampled(root.trace_id, 0.25)
            kept += root.recording
    sd = math.sqrt(n * 0.25 * 0.75)
    assert abs(kept - n * 0.25) < 4 * sd
    t.flush()
    spans = parsed(exp)
    assert len(spans) == 2 * kept  # whole traces: never a child without its root
    assert all(server_sampled(s.trace_id, 0.25) for s in spans)


def test_a_seeded_id_source_makes_traces_reproducible() -> None:
    def ids(seed: int) -> list[tuple[str, str, str]]:
        t, exp = memory_tracer(ids=random.Random(seed), clock=lambda: 1_000)
        for _ in range(3):
            with t.span("root", root=True), t.span("child"):
                pass
        assert t.flush()
        return [(s.trace_id, s.span_id, s.parent_span_id or "") for s in parsed(exp)]

    first = ids(7)
    assert first == ids(7)
    assert first != ids(8)
    assert len({trace for trace, _, _ in first}) == 3
    # The ids drawn are exactly the seeded generator's, never zero.
    draw = random.Random(7)
    assert f"{draw.getrandbits(128):032x}" in {trace for trace, _, _ in first}
    # Without a source the ids differ every time.
    plain, exp = memory_tracer()
    with plain.span("a"), plain.span("b"):
        pass
    assert plain.flush()
    assert len({s.span_id for s in parsed(exp)}) == 2


def test_unsampled_spans_carry_ids_and_record_nothing() -> None:
    t, exp = memory_tracer(sample_rate=0)
    with t.span("dropped", attributes={"a": 1}) as s:
        assert isinstance(s, et.NonRecordingSpan)
        assert not s.recording
        assert not s.ended
        assert len(s.trace_id) == 32
        assert len(s.span_id) == 16
        s.set_attribute("a", 1)
        s.set_attributes({"b": 2})
        s.add_event("e")
        s.add_link(s.context)
        s.record_exception(ValueError())
        s.set_status("error")
        s.update_name("x")
        with t.span("child") as child:
            assert child.trace_id == s.trace_id
            assert not child.recording
    s.end()
    assert t.flush()
    assert exp.requests == []
    assert et.sampled("f" * 32, 1.0)
    assert not et.sampled("0" * 32, 0.0)
    with pytest.raises(ValueError, match="sample_rate"):
        et.Tracer(sample_rate=1.5)


def test_a_tracer_without_an_exporter_is_off() -> None:
    t = et.Tracer()
    assert not t.enabled
    headers: dict[str, str] = {}
    with t.span("nothing") as s:
        assert not s.recording
        with t.span("nested") as nested:
            assert nested is s
        et.inject(headers)
    assert headers == {}  # no trace of its own to send
    upstream = f"00-{'a' * 32}-{'b' * 16}-01"
    remote = et.extract({"traceparent": upstream})
    with t.span("handler", parent=remote), t.span("inner") as inner:
        et.inject(headers)
        assert not inner.recording
    assert headers == {"traceparent": upstream}  # the caller's trace passes through
    live, _ = memory_tracer()
    with live.span("other tracer") as other:
        assert t.start_span("off child", parent=other).context == other.context
    assert t.flush()
    assert t.shutdown()
    assert t.stats() == et.Stats()


# --- W3C trace context ------------------------------------------------------------------


def test_inject_and_extract_carry_a_trace_between_processes() -> None:
    upstream, _ = memory_tracer()
    downstream, down_exp = memory_tracer(sample_rate=0)
    headers: dict[str, str] = {}
    et.inject(headers)
    assert headers == {}  # outside a span there is nothing to send
    with upstream.span("client call", kind="client") as call:
        et.inject(headers)
    assert headers["traceparent"] == f"00-{call.trace_id}-{call.span_id}-01"
    incoming = {"TraceParent": headers["traceparent"].upper()}
    parent = et.extract(incoming)
    assert parent == et.SpanContext(call.trace_id, call.span_id, sampled=True, remote=True)
    # The callee follows the caller's decision even though its own rate is 0.
    with downstream.span("handle", kind="server", parent=parent) as handled:
        assert handled.recording
    upstream.flush()
    downstream.flush()
    (server_span,) = parsed(down_exp)
    assert server_span.trace_id == call.trace_id
    assert server_span.parent_span_id == call.span_id

    unsampled = et.extract({"traceparent": f"00-{'a' * 32}-{'b' * 16}-00"})
    assert unsampled is not None
    assert not unsampled.sampled
    with upstream.span("follows", parent=unsampled) as s:
        assert not s.recording
        out: dict[str, str] = {}
        et.inject(out, s)
        assert out["traceparent"].endswith("-00")


@pytest.mark.parametrize(
    "value",
    [
        "",
        "garbage",
        f"00-{'0' * 32}-{'b' * 16}-01",
        f"00-{'a' * 32}-{'0' * 16}-01",
        f"ff-{'a' * 32}-{'b' * 16}-01",
        f"00-{'a' * 32}-{'b' * 16}-01-extra",
        f"00-{'a' * 31}-{'b' * 16}-01",
        f"00-{'g' * 32}-{'b' * 16}-01",
    ],
)
def test_extract_refuses_malformed_traceparents(value: str) -> None:
    assert et.extract({"traceparent": value}) is None


def test_extract_accepts_future_versions_and_ignores_missing_headers() -> None:
    future = et.extract({"traceparent": f"01-{'a' * 32}-{'b' * 16}-03-more"})
    assert future is not None
    assert future.sampled
    assert et.extract({}) is None
    assert et.extract({"other": "x"}) is None


# --- batching ------------------------------------------------------------------------


class Gate:
    """An exporter that blocks until released, recording batch sizes."""

    def __init__(self, result: et.ExportResult | None = None) -> None:
        self.release = threading.Event()
        self.entered = threading.Event()
        self.batches: list[int] = []
        self.result = result or et.ExportResult(True)
        self.shut = False

    def export(self, request: dict[str, Any]) -> et.ExportResult:
        self.entered.set()
        self.release.wait(10)
        self.batches.append(len(request["resourceSpans"][0]["scopeSpans"][0]["spans"]))
        return self.result

    def shutdown(self) -> None:
        self.shut = True
        self.release.set()


def ended(t: et.Tracer, n: int) -> None:
    for _ in range(n):
        t.start_span("s").end()


def test_batches_are_bounded_and_full_ones_go_first() -> None:
    exp = et.InMemoryExporter()
    t = et.Tracer(exporter=exp, max_queue=100, max_batch=10, delay=60)
    ended(t, 35)
    deadline = time.monotonic() + 5
    while len(exp.spans) < 30 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert [len(r["resourceSpans"][0]["scopeSpans"][0]["spans"]) for r in exp.requests] == [10] * 3
    assert t.flush(5)
    sizes = [len(r["resourceSpans"][0]["scopeSpans"][0]["spans"]) for r in exp.requests]
    assert sizes == [10, 10, 10, 5]
    assert t.stats() == et.Stats(queued=0, exported=35)
    assert t.shutdown()
    assert t.shutdown()  # twice is harmless


def test_a_partial_batch_is_sent_after_the_delay() -> None:
    exp = et.InMemoryExporter()
    t = et.Tracer(exporter=exp, max_batch=100, delay=0.05)
    ended(t, 3)
    deadline = time.monotonic() + 5
    while not exp.requests and time.monotonic() < deadline:
        time.sleep(0.005)
    assert len(exp.spans) == 3
    t.shutdown()


def test_a_full_queue_drops_spans_instead_of_blocking() -> None:
    gate = Gate()
    t = et.Tracer(exporter=gate, max_queue=5, max_batch=5, delay=60)
    ended(t, 5)
    assert gate.entered.wait(5)  # the first five are being exported
    start = time.perf_counter()
    ended(t, 8)  # five fit in the queue again, three do not
    assert time.perf_counter() - start < 0.5
    stats = t.stats()
    assert (stats.queued, stats.dropped) == (5, 3)
    assert not t.flush(0.05)  # stuck behind the blocked export
    gate.release.set()
    assert t.flush(5)
    assert gate.batches == [5, 5]
    assert t.stats() == et.Stats(exported=10, dropped=3)
    t.shutdown()


def test_failed_and_partly_refused_exports_are_counted(caplog: pytest.LogCaptureFixture) -> None:
    class Flaky:
        def __init__(self) -> None:
            self.calls = 0

        def export(self, request: dict[str, Any]) -> et.ExportResult:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("exporter bug")
            if self.calls == 2:
                return et.ExportResult(False, message="HTTP 400")
            return et.ExportResult(True, rejected=1, message="span 0: bad")

        def shutdown(self) -> None:
            pass

    t = et.Tracer(exporter=Flaky(), max_batch=2, delay=60)
    with caplog.at_level(logging.WARNING, logger="evalkit_trace"):
        for _ in range(3):
            ended(t, 2)
            assert t.flush(5)
    assert t.stats() == et.Stats(exported=1, failed=4, rejected=1)
    messages = [r.getMessage() for r in caplog.records]
    assert "could not export 2 spans: RuntimeError: exporter bug" in messages
    assert "could not export 2 spans: HTTP 400" in messages
    assert "the receiver refused 1 spans: span 0: bad" in messages
    t.shutdown()


def test_shutdown_drains_then_drops_what_comes_after() -> None:
    exp = et.InMemoryExporter()
    t = et.Tracer(exporter=exp, max_batch=50, delay=60)
    ended(t, 7)
    assert t.shutdown(5)
    assert len(exp.spans) == 7
    ended(t, 2)
    assert t.stats().dropped == 2
    assert len(exp.spans) == 7


def test_shutdown_gives_up_on_an_export_that_hangs() -> None:
    gate = Gate()  # releases only when shut down
    t = et.Tracer(exporter=gate, max_batch=1, delay=60)
    ended(t, 1)
    assert gate.entered.wait(5)
    start = time.perf_counter()
    assert not t.shutdown(0.05)
    assert time.perf_counter() - start < 2
    assert gate.shut


def test_processor_arguments_are_checked() -> None:
    exp = et.InMemoryExporter()
    for kw in ({"max_queue": 0}, {"max_batch": 0}, {"max_batch": 10, "max_queue": 5}, {"delay": 0}):
        with pytest.raises(ValueError, match="max_queue"):
            et.BatchProcessor(exp, resource={}, scope_name="s", scope_version="1", **kw)


def test_the_resource_and_scope_describe_the_sdk() -> None:
    exp = et.InMemoryExporter()
    t = et.Tracer(exporter=exp, service_name="checkout", resource_attributes={"env": "prod"})
    ended(t, 1)
    t.flush()
    (request,) = exp.requests
    (rs,) = request["resourceSpans"]
    assert rs["scopeSpans"][0]["scope"] == {"name": "evalkit_trace", "version": et.VERSION}
    (span,) = parsed(exp)
    assert span.service == "checkout"
    assert span.scope == "evalkit_trace"
    assert span.resource == {
        "telemetry.sdk.name": "evalkit-trace",
        "telemetry.sdk.language": "python",
        "telemetry.sdk.version": et.VERSION,
        "env": "prod",
        "service.name": "checkout",
    }
    exp.clear()
    assert exp.requests == []
    t.shutdown()


# --- the OTLP/HTTP exporter -----------------------------------------------------------


class Script:
    """A transport answering each POST with the next scripted reply."""

    def __init__(self, *replies: tuple[int, dict[str, str], bytes] | Exception) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, bytes, dict[str, str], float]] = []

    def __call__(
        self, url: str, body: bytes, headers: Mapping[str, str], timeout: float
    ) -> tuple[int, Mapping[str, str], bytes]:
        self.calls.append((url, body, dict(headers), timeout))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


REQUEST: dict[str, Any] = {"resourceSpans": []}


def exporter(script: Script, **kw: Any) -> et.OtlpHttpExporter:
    kw.setdefault("backoff", 0.001)
    return et.OtlpHttpExporter("http://collector/v1/traces", transport=script, **kw)


def test_the_exporter_posts_gzipped_json() -> None:
    script = Script((200, {}, b"{}"))
    ok = exporter(script, headers={"Authorization": "Bearer t"}, timeout=3).export(REQUEST)
    assert ok == et.ExportResult(True)
    url, body, headers, timeout = script.calls[0]
    assert url == "http://collector/v1/traces"
    assert json.loads(gzip.decompress(body)) == REQUEST
    assert headers == {
        "Authorization": "Bearer t",
        "Content-Type": "application/json",
        "Content-Encoding": "gzip",
        "User-Agent": "evalkit-trace",
    }
    assert timeout == 3
    plain = Script((204, {}, b""))
    exporter(plain, compress=False).export(REQUEST)
    assert json.loads(plain.calls[0][1]) == REQUEST
    assert "Content-Encoding" not in plain.calls[0][2]


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (b'{"partialSuccess": {"rejectedSpans": "2", "errorMessage": "bad"}}', (2, "bad")),
        (b'{"partialSuccess": {"rejectedSpans": "x"}}', (0, "")),
        (b'{"partialSuccess": 1}', (0, "")),
        (b"not json", (0, "")),
        (b"[]", (0, "")),
    ],
)
def test_partial_success_is_read(reply: bytes, expected: tuple[int, str]) -> None:
    result = exporter(Script((200, {}, reply))).export(REQUEST)
    assert result.ok
    assert (result.rejected, result.message) == expected


def test_the_exporter_retries_what_is_retryable() -> None:
    script = Script(
        OSError("connection reset"),
        (503, {}, b"busy"),
        (429, {"retry-after": "0"}, b""),
        (200, {}, b"{}"),
    )
    assert exporter(script).export(REQUEST).ok
    assert len(script.calls) == 4


def test_the_exporter_stops_on_what_is_not() -> None:
    script = Script((400, {}, b"bad request"), (200, {}, b"{}"))
    result = exporter(script).export(REQUEST)
    assert result == et.ExportResult(False, message="HTTP 400: bad request")
    assert len(script.calls) == 1


def test_the_exporter_gives_up_after_its_attempts() -> None:
    script = Script(*[(502, {}, b"")] * 3)
    result = exporter(script, max_attempts=3).export(REQUEST)
    assert not result.ok
    assert result.message == "gave up after 3 attempts: HTTP 502: "


def test_retry_after_is_honoured_up_to_the_cap() -> None:
    later = format_datetime(datetime.now(UTC) + timedelta(seconds=100), usegmt=True)
    for header, low, high in (("0.2", 0.18, 1.0), (later, 0.25, 1.0), ("soon", 0.0, 0.2)):
        script = Script((503, {"Retry-After": header}, b""), (200, {}, b"{}"))
        start = time.perf_counter()
        assert exporter(script, max_backoff=0.3).export(REQUEST).ok
        assert low <= time.perf_counter() - start < high, header


def test_shutdown_cuts_a_backoff_short() -> None:
    script = Script(*[(503, {"Retry-After": "30"}, b"")] * 3)
    exp = exporter(script, max_backoff=30)
    threading.Timer(0.05, exp.shutdown).start()
    start = time.perf_counter()
    result = exp.export(REQUEST)
    assert time.perf_counter() - start < 5
    assert result.message.startswith("shut down while retrying: HTTP 503")
    assert len(script.calls) == 1
    # After shutdown a retry is not attempted at all.
    again = Script((503, {}, b""), (200, {}, b"{}"))
    exp2 = exporter(again)
    exp2.shutdown()
    assert exp2.export(REQUEST).message.startswith("shut down while retrying")
    assert len(again.calls) == 1


def test_exporter_arguments_are_checked() -> None:
    with pytest.raises(ValueError, match="http"):
        et.OtlpHttpExporter("ftp://x/v1/traces")
    with pytest.raises(ValueError, match="max_attempts"):
        et.OtlpHttpExporter("http://x/v1/traces", max_attempts=0)


# --- configuration -------------------------------------------------------------------


def test_from_env_reads_the_standard_variables(caplog: pytest.LogCaptureFixture) -> None:
    env = {
        "OTEL_EXPORTER_OTLP_ENDPOINT": "https://evalkit.example/",
        "OTEL_EXPORTER_OTLP_HEADERS": "x-team=search%20quality, =bad,broken, ",
        "EVALKIT_TRACE_TOKEN": "tok",
        "OTEL_EXPORTER_OTLP_TIMEOUT": "2500",
        "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL": "http/protobuf",
        "OTEL_SERVICE_NAME": "support-bot",
        "OTEL_RESOURCE_ATTRIBUTES": "deployment.environment=prod,service.name=ignored",
        "OTEL_TRACES_SAMPLER": "parentbased_traceidratio",
        "OTEL_TRACES_SAMPLER_ARG": "0.1",
        "OTEL_BSP_MAX_QUEUE_SIZE": "100",
        "OTEL_BSP_MAX_EXPORT_BATCH_SIZE": "500",
        "OTEL_BSP_SCHEDULE_DELAY": "250",
        "EVALKIT_TRACE_CAPTURE_CONTENT": "false",
    }
    with caplog.at_level(logging.WARNING, logger="evalkit_trace"):
        t = et.from_env(env)
    assert t.processor is not None
    exp = t.processor.exporter
    assert isinstance(exp, et.OtlpHttpExporter)
    assert exp.endpoint == "https://evalkit.example/v1/traces"
    assert exp.headers["x-team"] == "search quality"
    assert exp.headers["Authorization"] == "Bearer tok"
    assert exp.timeout == 2.5
    assert t.resource["service.name"] == "support-bot"
    assert t.resource["deployment.environment"] == "prod"
    assert t.sample_rate == 0.1
    assert (t.processor.max_queue, t.processor.max_batch, t.processor.delay) == (100, 100, 0.25)
    assert not t.capture_content
    warnings = " ".join(r.getMessage() for r in caplog.records)
    assert "'http/protobuf' is not supported" in warnings
    assert "malformed key=value entry 'broken'" in warnings
    t.shutdown()


def test_from_env_defaults_and_bad_values(caplog: pytest.LogCaptureFixture) -> None:
    assert not et.from_env({}).enabled  # no endpoint: off
    disabled = {"OTEL_SDK_DISABLED": "true", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "http://x/"}
    assert not et.from_env(disabled).enabled
    with caplog.at_level(logging.WARNING, logger="evalkit_trace"):
        t = et.from_env(
            {
                "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "http://x/custom",
                "OTEL_RESOURCE_ATTRIBUTES": "service.name=from-resource",
                "OTEL_TRACES_SAMPLER": "traceidratio",
                "OTEL_TRACES_SAMPLER_ARG": "2",
                "OTEL_BSP_MAX_QUEUE_SIZE": "-1",
                "OTEL_BSP_SCHEDULE_DELAY": "soon",
                "EVALKIT_TRACE_CAPTURE_CONTENT": "maybe",
                "OTEL_EXPORTER_OTLP_TRACES_TIMEOUT": "750",
            }
        )
        off = et.from_env({"OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "collector:4318"})
    assert t.processor is not None
    exp = t.processor.exporter
    assert isinstance(exp, et.OtlpHttpExporter)
    assert exp.endpoint == "http://x/custom"  # the signal-specific URL is used as is
    assert exp.timeout == 0.75
    assert t.resource["service.name"] == "from-resource"
    assert t.sample_rate == 1.0
    assert (t.processor.max_queue, t.processor.delay) == (2048, 5.0)
    assert t.capture_content
    assert not off.enabled
    warnings = " ".join(r.getMessage() for r in caplog.records)
    for text in (
        "OTEL_TRACES_SAMPLER_ARG='2'",
        "OTEL_BSP_MAX_QUEUE_SIZE='-1'",
        "OTEL_BSP_SCHEDULE_DELAY='soon'",
        "boolean setting 'maybe'",
        "tracing is off: OTLP endpoint must be an http(s) URL",
    ):
        assert text in warnings
    t.shutdown()


@pytest.mark.parametrize(
    ("sampler", "arg", "rate"),
    [
        ("always_on", None, 1.0),
        ("always_off", None, 0.0),
        ("parentbased_always_off", None, 0.0),
        ("traceidratio", None, 1.0),
        ("traceidratio", "x", 1.0),
        ("traceidratio", "0", 0.0),
        ("jaeger_remote", None, 1.0),
    ],
)
def test_samplers(sampler: str, arg: str | None, rate: float) -> None:
    env = {"OTEL_TRACES_SAMPLER": sampler}
    if arg is not None:
        env["OTEL_TRACES_SAMPLER_ARG"] = arg
    assert et.from_env(env).sample_rate == rate


def test_configure_installs_the_global_tracer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "x-env=1")
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    first = et.configure(
        "http://evalkit.local/v1/traces",
        token="secret",
        headers={"x-extra": "2"},
        service_name="api",
        sample_rate=0.5,
    )
    assert et.get_tracer() is first
    assert first.processor is not None
    exp = first.processor.exporter
    assert isinstance(exp, et.OtlpHttpExporter)
    assert exp.headers["Authorization"] == "Bearer secret"
    assert exp.headers["x-env"] == "1"
    assert exp.headers["x-extra"] == "2"
    assert first.resource["service.name"] == "api"
    assert first.sample_rate == 0.5

    memory = et.InMemoryExporter()
    second = et.configure(exporter=memory, env={})
    assert et.get_tracer() is second
    assert first.processor._closed  # the replaced tracer was shut down

    @et.trace
    def work() -> None:
        with et.span("inside") as s:
            s.set_attribute("k", 1)

    work()
    assert et.flush()
    assert {s["name"] for s in memory.spans} == {
        "inside",
        "test_configure_installs_the_global_tracer.<locals>.work",
    }
    assert et.shutdown()


def test_the_global_tracer_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://127.0.0.1:9/v1/traces")
    monkeypatch.setenv("OTEL_SERVICE_NAME", "from-env")
    tracer = et.get_tracer()
    assert tracer is et.get_tracer()
    assert tracer.enabled
    assert tracer.resource["service.name"] == "from-env"
    tracer.shutdown(0.1)


def test_decorating_before_configuring_uses_the_later_tracer() -> None:
    @et.trace(name="early")
    def early() -> int:
        return 1

    scope = et.span("scoped")
    memory = et.InMemoryExporter()
    et.configure(exporter=memory, env={})
    assert early() == 1

    async def run_scope() -> None:
        async with scope:
            pass

    asyncio.run(run_scope())
    et.flush()
    assert sorted(s["name"] for s in memory.spans) == ["early", "scoped"]
