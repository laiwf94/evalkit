"""The tracing SDK's model-client wrappers, and the SDK sending to a running evalkit.

The anthropic wrapper is exercised through the real anthropic SDK talking to
a fake Claude API behind httpx2.MockTransport (tests/fake_anthropic.py), for
plain calls, raw streams and ``messages.stream``, sync and async. The
OpenAI-compatible wrapper runs against a client of the openai SDK's shape
(the openai package is not a dependency). Every span is read back with the
receiver's parser, so what is checked is what evalkit would store: provider,
models, tokens, finish reasons, and the input and output text an online
evaluator scores.

The last test starts the evalkit API under uvicorn on a free port and sends
traces to ``POST /v1/traces`` over HTTP with the SDK's default urllib
transport, gzip and a bearer token, then reads the stored rows.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import anthropic
import httpx2
import pytest
import uvicorn
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

import evalkit_trace as et
from evalkit.api import BodyLimit, create_app
from evalkit.config import Settings
from evalkit.db.models import TraceSpan
from evalkit.otlp import Span as ParsedSpan
from evalkit.otlp import parse_export
from evalkit_trace import tracer as tracer_module
from tests.fake_anthropic import FakeAnthropic, error_reply, json_reply, message, sse_reply


@pytest.fixture(autouse=True)
def no_global_tracer() -> Iterator[None]:
    def reset() -> None:
        old, tracer_module._global = tracer_module._global, None
        if old is not None:
            old.shutdown(1.0)

    reset()
    yield
    reset()


def memory_tracer(**kw: Any) -> tuple[et.Tracer, et.InMemoryExporter]:
    exporter = et.InMemoryExporter()
    return et.Tracer(exporter=exporter, service_name="bot", **kw), exporter


def parsed(tracer: et.Tracer, exporter: et.InMemoryExporter) -> list[ParsedSpan]:
    assert tracer.flush(5)
    spans: list[ParsedSpan] = []
    for request in exporter.requests:
        result = parse_export(json.dumps(request))
        assert result.rejected == []
        spans.extend(result.spans)
    return spans


def claude(fake: FakeAnthropic) -> anthropic.Anthropic:
    return anthropic.Anthropic(
        api_key="sk-ant-test-0000000000",
        base_url="http://fake-anthropic:8443",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(fake.handler)),
    )


def async_claude(fake: FakeAnthropic) -> anthropic.AsyncAnthropic:
    return anthropic.AsyncAnthropic(
        api_key="sk-ant-test-0000000000",
        base_url="http://fake-anthropic",
        max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(fake.handler)),
    )


TOOL_TURNS: list[dict[str, Any]] = [
    {"role": "user", "content": "Book a table for two"},
    {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Checking."},
            {
                "type": "tool_use",
                "id": "tu_1",
                "name": "find_slots",
                "input": {"date": "2026-12-24"},
            },
        ],
    },
    {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "tu_1", "content": "19:00, 20:30"},
            {
                "type": "tool_result",
                "tool_use_id": "tu_2",
                "content": [{"type": "text", "text": "ok"}, {"type": "image", "source": {}}],
            },
            {
                "type": "tool_result",
                "tool_use_id": "tu_3",
                "content": [{"type": "image", "source": {}}],
            },
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
            },
            {"type": "text", "text": "Which is free?"},
        ],
    },
]


# --- anthropic ------------------------------------------------------------------------


def test_a_claude_call_becomes_a_genai_span() -> None:
    usage = {
        "input_tokens": 100,
        "output_tokens": 20,
        "cache_read_input_tokens": 300,
        "cache_creation_input_tokens": 50,
    }
    reply = message(
        "20:30 is free.",
        model="claude-haiku-5-5-20261001",
        usage=usage,
        extra_blocks=[{"type": "thinking", "thinking": "compare slots", "signature": "s"}],
    )
    fake = FakeAnthropic(json_reply(reply))
    t, exp = memory_tracer()
    client = et.wrap_anthropic(claude(fake), tracer=t)
    assert et.wrap_anthropic(client, tracer=t) is client  # wrapping again changes nothing
    with t.span("agent turn") as turn:
        answer = client.messages.create(
            model="claude-haiku-5-5",
            max_tokens=512,
            stop_sequences=["END"],
            system=[{"type": "text", "text": "You book tables."}],
            messages=cast(Any, TOOL_TURNS),
        )
    assert answer.content[-1].text == "20:30 is free."  # type: ignore[union-attr]
    assert len(fake.requests) == 1
    chat, root = parsed(t, exp)
    assert root.name == "agent turn"
    assert (chat.name, chat.kind, chat.parent_span_id) == (
        "chat claude-haiku-5-5",
        "client",
        turn.span_id,
    )
    g = chat.genai
    assert g is not None
    assert (g.operation, g.provider) == ("chat", "anthropic")
    assert (g.request_model, g.response_model) == ("claude-haiku-5-5", "claude-haiku-5-5-20261001")
    assert (g.input_tokens, g.output_tokens) == (450, 20)  # cached input counts as input
    assert g.finish_reasons == ["end_turn"]
    assert g.system == [{"role": "system", "content": "You book tables."}]
    assert g.input_text == (
        "[tool result tu_1] 19:00, 20:30\n[tool result tu_2] ok\n"
        "[tool result tu_3] [1 blocks]\n[image]\nWhich is free?"
    )
    assert g.input_messages[1]["content"] == (
        'Checking.\n[tool call find_slots] {"date": "2026-12-24"}'
    )
    assert g.output_text == "compare slots\n20:30 is free."
    a = chat.attributes
    assert a["gen_ai.request.max_tokens"] == 512
    assert a["gen_ai.request.stop_sequences"] == ["END"]
    assert a["gen_ai.response.id"] == "msg_01"
    assert a["gen_ai.usage.cache_read.input_tokens"] == 300
    assert a["gen_ai.usage.cache_creation.input_tokens"] == 50
    assert (a["server.address"], a["server.port"]) == ("fake-anthropic", 8443)
    assert "AAAA" not in json.dumps(a)  # image data is never recorded


def test_a_failed_claude_call_is_an_error_span() -> None:
    fake = FakeAnthropic(error_reply(529, "overloaded_error"))
    t, exp = memory_tracer()
    client = et.wrap_anthropic(claude(fake), tracer=t)
    with pytest.raises(anthropic.APIStatusError):
        client.messages.create(
            model="claude-haiku-5-5",
            max_tokens=16,
            system="Be brief.",
            messages=[{"role": "user", "content": "hi"}],
        )
    (span,) = parsed(t, exp)
    assert span.status == "error"
    assert span.attributes["error.type"] == "OverloadedError"
    assert span.genai is not None
    assert span.genai.system == [{"role": "system", "content": "Be brief."}]
    assert span.genai.input_text == "hi"
    assert span.genai.output_messages == []


def test_content_capture_off_keeps_messages_out() -> None:
    fake = FakeAnthropic(json_reply(message("secret answer")))
    t, exp = memory_tracer(capture_content=False)
    client = et.wrap_anthropic(claude(fake), tracer=t)
    client.messages.create(
        model="m",
        max_tokens=8,
        system="secret system",
        messages=[{"role": "user", "content": "secret question"}],
    )
    (span,) = parsed(t, exp)
    assert "secret" not in json.dumps(span.attributes)
    assert span.genai is not None
    assert span.genai.input_tokens == 100


def test_an_unsampled_call_still_goes_through() -> None:
    fake = FakeAnthropic(json_reply(message("fine")))
    t, exp = memory_tracer(sample_rate=0)
    client = et.wrap_anthropic(claude(fake), tracer=t)
    out = client.messages.create(model="m", max_tokens=8, messages=[])
    assert out.content[0].text == "fine"  # type: ignore[union-attr]
    assert parsed(t, exp) == []


def tool_stream() -> httpx2.Response:
    """A streamed answer with text and a tool call whose input arrives in pieces."""
    events: list[dict[str, Any]] = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_s",
                "type": "message",
                "role": "assistant",
                "model": "claude-x",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 12, "output_tokens": 1, "cache_read_input_tokens": 4},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Let me "},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "check."},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "id": "tu_9", "name": "find_slots", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '{"date": '},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '"2026-12-24"}'},
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 30},
        },
        {"type": "message_stop"},
    ]
    body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    return httpx2.Response(
        200, content=body.encode(), headers={"content-type": "text/event-stream"}
    )


def check_tool_stream_span(span: ParsedSpan) -> None:
    g = span.genai
    assert g is not None
    assert (g.response_model, g.input_tokens, g.output_tokens) == ("claude-x", 16, 30)
    assert g.finish_reasons == ["tool_use"]
    assert g.output_text == 'Let me check.\n[tool call find_slots] {"date": "2026-12-24"}'
    assert span.attributes["gen_ai.response.id"] == "msg_s"


def test_a_raw_stream_ends_its_span_when_read_to_the_end() -> None:
    fake = FakeAnthropic(tool_stream(), sse_reply(message("plain")), tool_stream())
    t, exp = memory_tracer()
    client = et.wrap_anthropic(claude(fake), tracer=t)
    stream = client.messages.create(model="claude-x", max_tokens=64, stream=True, messages=[])
    assert stream.response.status_code == 200  # other attributes are the stream's
    with t.span("not yet"):
        pass
    t.flush()
    assert [s["name"] for s in exp.spans] == ["not yet"]  # open while being read
    kinds = [event.type for event in stream]
    assert kinds[0] == "message_start"
    assert kinds[-1] == "message_stop"
    with client.messages.create(model="m", max_tokens=8, stream=True, messages=[]) as s2:
        next(iter(s2))
    s3 = client.messages.create(model="m", max_tokens=8, stream=True, messages=[])
    next(s3)
    s3.close()
    s3.close()
    spans = parsed(t, exp)
    check_tool_stream_span(spans[1])
    early = spans[2]  # left after the first event: what had arrived is recorded
    assert early.genai is not None
    assert early.genai.input_tokens == 100
    assert early.genai.output_messages == [{"role": "assistant", "content": ""}]
    assert spans[3].genai is not None
    assert spans[3].genai.response_model == "claude-x"


def test_a_stream_that_breaks_records_the_failure() -> None:
    def broken(body: dict[str, Any]) -> httpx2.Response:
        return httpx2.Response(
            200,
            content=b'event: message_start\ndata: {"type": "error", "error": {"type": "x"}}\n\n'
            b'event: error\ndata: {"type": "error", "error": '
            b'{"type": "overloaded_error", "message": "busy"}}\n\n',
            headers={"content-type": "text/event-stream"},
        )

    fake = FakeAnthropic(broken)
    t, exp = memory_tracer()
    client = et.wrap_anthropic(claude(fake), tracer=t)
    stream = client.messages.create(model="m", max_tokens=8, stream=True, messages=[])
    with pytest.raises(anthropic.APIStatusError):
        list(stream)
    (span,) = parsed(t, exp)
    assert span.status == "error"


def test_messages_stream_is_traced() -> None:
    fake = FakeAnthropic(tool_stream(), tool_stream())
    t, exp = memory_tracer()
    client = et.wrap_anthropic(claude(fake), tracer=t)
    with client.messages.stream(model="claude-x", max_tokens=64, messages=[]) as stream:
        final = stream.get_final_message()
    assert final.stop_reason == "tool_use"
    with client.messages.stream(model="claude-x", max_tokens=64, messages=[]):
        pass  # left before reading: nothing arrived yet
    spans = parsed(t, exp)
    check_tool_stream_span(spans[0])
    assert spans[1].genai is not None
    assert spans[1].genai.output_messages == []


def test_a_stream_that_cannot_open_is_an_error_span() -> None:
    fake = FakeAnthropic(error_reply(400, "invalid_request_error"))
    t, exp = memory_tracer()
    client = et.wrap_anthropic(claude(fake), tracer=t)
    with (
        pytest.raises(anthropic.BadRequestError),
        client.messages.stream(model="m", max_tokens=8, messages=[]),
    ):
        pass  # pragma: no cover - entering fails
    (span,) = parsed(t, exp)
    assert span.status == "error"


def test_async_claude_calls_and_streams_are_traced() -> None:
    fake = FakeAnthropic(
        json_reply(message("async")), tool_stream(), tool_stream(), tool_stream(), error_reply(500)
    )
    t, exp = memory_tracer()
    client = et.wrap_anthropic(async_claude(fake), tracer=t)

    async def main() -> None:
        reply = await client.messages.create(
            model="m", max_tokens=8, messages=[{"role": "user", "content": "q"}]
        )
        assert reply.content[0].text == "async"  # type: ignore[union-attr]
        raw = await client.messages.create(model="m", max_tokens=8, stream=True, messages=[])
        assert len([e async for e in raw]) == 11
        async with client.messages.stream(model="m", max_tokens=8, messages=[]) as stream:
            await stream.get_final_message()
        raw2 = await client.messages.create(model="m", max_tokens=8, stream=True, messages=[])
        async with raw2:
            await raw2.__anext__()
        with pytest.raises(anthropic.InternalServerError):
            await client.messages.create(model="m", max_tokens=8, messages=[])

    asyncio.run(main())
    plain, raw, managed, early, failed = parsed(t, exp)
    assert plain.genai is not None
    assert plain.genai.output_text == "async"
    check_tool_stream_span(raw)
    check_tool_stream_span(managed)
    assert early.genai is not None
    assert early.genai.input_tokens == 16
    assert failed.status == "error"


def test_stream_events_are_assembled_defensively() -> None:
    from evalkit_trace.wrappers import _AnthropicStream

    stream = _AnthropicStream()
    for event in [
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "x"}},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "hm"},
        },
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta"}},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "id": "t", "name": "n"},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": "{oops"},
        },
        {
            "type": "content_block_start",
            "index": 2,
            "content_block": {"type": "tool_use", "id": "u", "name": "m"},
        },
        {
            "type": "content_block_delta",
            "index": 2,
            "delta": {"type": "input_json_delta", "partial_json": ""},
        },
        {"type": "message_delta", "delta": {}, "usage": None},
    ]:
        stream.add(event)
    from evalkit_trace.wrappers import _anthropic_request

    request = _anthropic_request({"messages": [{"role": "user"}]}, True)
    assert json.loads(request["gen_ai.input.messages"]) == [{"role": "user", "parts": []}]
    assert stream.result()["content"] == [
        {"type": "thinking", "thinking": "hm"},
        {"type": "tool_use", "id": "t", "name": "n", "input": "{oops"},
        {"type": "tool_use", "id": "u", "name": "m", "input": {}},
    ]


def test_an_async_stream_that_cannot_open_is_an_error_span() -> None:
    fake = FakeAnthropic(error_reply(400, "invalid_request_error"))
    t, exp = memory_tracer()
    client = et.wrap_anthropic(async_claude(fake), tracer=t)

    async def main() -> None:
        with pytest.raises(anthropic.BadRequestError):
            async with client.messages.stream(model="m", max_tokens=8, messages=[]):
                pass  # pragma: no cover - entering fails

    asyncio.run(main())
    (span,) = parsed(t, exp)
    assert span.status == "error"
    assert span.attributes["server.address"] == "fake-anthropic"


def test_an_unparseable_base_url_is_left_out() -> None:
    client = OpenAIShaped(completion("x"), base_url="http://host:99999/v1")
    t, exp = memory_tracer()
    et.wrap_openai(client, tracer=t)
    client.chat.completions.create(model="m", messages=[])
    (span,) = parsed(t, exp)
    assert "server.address" not in span.attributes


# --- OpenAI-compatible clients -----------------------------------------------------------


def ns(**kw: Any) -> SimpleNamespace:
    return SimpleNamespace(**kw)


def completion(text: str | None, *, tool_calls: list[Any] | None = None) -> SimpleNamespace:
    return ns(
        id="chatcmpl-1",
        model="gpt-x-2026",
        choices=[
            ns(
                index=0,
                finish_reason="tool_calls" if tool_calls else "stop",
                message=ns(role="assistant", content=text, tool_calls=tool_calls),
            )
        ],
        usage=ns(prompt_tokens=40, completion_tokens=7, prompt_tokens_details=ns(cached_tokens=32)),
    )


def chunks() -> list[SimpleNamespace]:
    call = {"index": 0, "id": "call_1", "function": {"name": "lookup", "arguments": '{"q": '}}
    return [
        ns(
            id="c1",
            model="gpt-x",
            choices=[ns(index=0, delta=ns(role="assistant", content="He"), finish_reason=None)],
            usage=None,
        ),
        ns(
            id="c1",
            model="gpt-x",
            choices=[ns(index=0, delta={"content": "llo"}, finish_reason=None)],
            usage=None,
        ),
        ns(
            id="c1",
            model="gpt-x",
            choices=[ns(index=0, delta={"tool_calls": [call]}, finish_reason=None)],
            usage=None,
        ),
        ns(
            id="c1",
            model="gpt-x",
            choices=[
                ns(
                    index=0,
                    delta={"tool_calls": [{"index": 0, "function": {"arguments": '"tea"}'}}]},
                    finish_reason="tool_calls",
                )
            ],
            usage=None,
        ),
        ns(id="c1", model="gpt-x", choices=[], usage=ns(prompt_tokens=9, completion_tokens=4)),
    ]


class Stream:
    def __init__(self, items: list[Any]) -> None:
        self.items = items
        self.closed = False

    def __iter__(self) -> Iterator[Any]:
        return iter(self.items)

    def close(self) -> None:
        self.closed = True


class AsyncStream:
    def __init__(self, items: list[Any]) -> None:
        self.items = items
        self.closed = False

    async def _gen(self) -> AsyncIterator[Any]:
        for item in self.items:
            if isinstance(item, Exception):
                raise item
            yield item

    def __aiter__(self) -> AsyncIterator[Any]:
        return self._gen()

    async def close(self) -> None:
        self.closed = True


class OpenAIShaped:
    """``client.chat.completions.create`` answering from a script."""

    def __init__(self, *answers: Any, base_url: str = "http://vllm.internal:8000/v1") -> None:
        self.answers = list(answers)
        self.calls: list[dict[str, Any]] = []
        self.base_url = base_url
        self.chat = ns(completions=ns(create=self.create))

    def create(self, **kw: Any) -> Any:
        self.calls.append(kw)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


class AsyncOpenAIShaped(OpenAIShaped):
    def __init__(self, *answers: Any) -> None:
        super().__init__(*answers)
        self.chat = ns(completions=ns(create=self.acreate))

    async def acreate(self, **kw: Any) -> Any:
        return self.create(**kw)


def test_an_openai_compatible_call_becomes_a_genai_span() -> None:
    tool_call = ns(
        id="call_1", type="function", function=ns(name="lookup", arguments='{"q": "tea"}')
    )
    client = OpenAIShaped(completion(None, tool_calls=[tool_call]), completion("Done."))
    t, exp = memory_tracer()
    et.wrap_openai(client, provider="vllm", tracer=t)
    et.wrap_openai(client, tracer=t)  # already wrapped: unchanged
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "Be helpful."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Find tea"},
                {"type": "image_url", "image_url": {"url": "data:..."}},
            ],
        },
    ]
    first = client.chat.completions.create(
        model="gpt-x",
        messages=messages,
        max_completion_tokens=100,
        temperature=0,
        seed=7,
        n=1,
        stop="END",
    )
    assert first.choices[0].message.tool_calls == [tool_call]
    messages += [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "not json"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [{"type": "text", "text": "green tea"}],
        },
        {"role": "tool", "tool_call_id": "call_2", "content": "plain"},
        {
            "role": "assistant",
            "content": "Again.",
            "tool_calls": [{"id": "call_3", "function": {"name": "f", "arguments": {"a": 1}}}],
        },
    ]
    client.chat.completions.create(
        model="gpt-x", messages=messages, max_tokens=50, n=2, stop=["a", "b"]
    )
    one, two = parsed(t, exp)
    g = one.genai
    assert g is not None
    assert (g.provider, g.request_model, g.response_model) == ("vllm", "gpt-x", "gpt-x-2026")
    assert (g.input_tokens, g.output_tokens, g.finish_reasons) == (40, 7, ["tool_calls"])
    assert g.input_messages[0] == {"role": "system", "content": "Be helpful."}
    assert g.input_text == "Find tea\n[image_url]"
    assert g.output_text == '[tool call lookup] {"q": "tea"}'
    a = one.attributes
    assert (a["gen_ai.request.max_tokens"], a["gen_ai.request.seed"]) == (100, 7)
    assert a["gen_ai.request.stop_sequences"] == ["END"]
    assert "gen_ai.request.choice.count" not in a
    assert a["gen_ai.usage.cache_read.input_tokens"] == 32
    assert (a["server.address"], a["server.port"]) == ("vllm.internal", 8000)
    g2 = two.genai
    assert g2 is not None
    assert g2.input_messages[2]["content"] == "[tool call lookup] not json"
    assert g2.input_messages[3]["content"] == "[tool result call_1] green tea"
    assert g2.input_messages[4]["content"] == "[tool result call_2] plain"
    assert g2.input_messages[5]["content"] == 'Again.\n[tool call f] {"a": 1}'
    assert g2.output_text == "Done."
    assert two.attributes["gen_ai.request.choice.count"] == 2
    assert two.attributes["gen_ai.request.stop_sequences"] == ["a", "b"]


def test_openai_compatible_streams_and_failures() -> None:
    sync_stream = Stream(chunks())
    client = OpenAIShaped(
        sync_stream, Stream(chunks()), TimeoutError("read timed out"), base_url="not a url:99999"
    )
    t, exp = memory_tracer()
    et.wrap_openai(client, tracer=t)
    out = client.chat.completions.create(model="gpt-x", messages=[], stream=True)
    assert len(list(out)) == 5
    with client.chat.completions.create(model="gpt-x", messages=[], stream=True) as early:
        next(early)
    with pytest.raises(TimeoutError):
        client.chat.completions.create(model="gpt-x", messages=[])
    full, cut, failed = parsed(t, exp)
    g = full.genai
    assert g is not None
    assert (g.response_model, g.input_tokens, g.output_tokens) == ("gpt-x", 9, 4)
    assert g.finish_reasons == ["tool_calls"]
    assert g.output_text == 'Hello\n[tool call lookup] {"q": "tea"}'
    assert "server.address" not in full.attributes
    assert cut.genai is not None
    assert cut.genai.output_text == "He"
    assert failed.status == "error"
    assert failed.attributes["error.type"] == "TimeoutError"

    aclient = AsyncOpenAIShaped(
        AsyncStream(chunks()),
        completion("async"),
        AsyncStream(chunks()),
        AsyncStream([*chunks()[:2], ConnectionResetError("peer reset")]),
    )
    t2, exp2 = memory_tracer()
    et.wrap_openai(aclient, tracer=t2)

    async def main() -> None:
        stream = await aclient.chat.completions.create(model="gpt-x", messages=[], stream=True)
        assert len([c async for c in stream]) == 5
        reply = await aclient.chat.completions.create(model="gpt-x", messages=[])
        assert reply.choices[0].message.content == "async"
        closing = await aclient.chat.completions.create(model="gpt-x", messages=[], stream=True)
        async with closing:
            await closing.__anext__()
        assert closing.closed
        broken = await aclient.chat.completions.create(model="gpt-x", messages=[], stream=True)
        with pytest.raises(ConnectionResetError):
            async for _ in broken:
                pass

    asyncio.run(main())
    streamed, plain, closed, reset = parsed(t2, exp2)
    assert reset.status == "error"
    assert reset.genai is not None
    assert reset.genai.output_text == "Hello"  # what arrived before the failure
    assert streamed.genai is not None
    assert streamed.genai.output_text == 'Hello\n[tool call lookup] {"q": "tea"}'
    assert plain.genai is not None
    assert plain.genai.output_text == "async"
    assert closed.genai is not None
    assert closed.genai.output_text == "He"


def test_a_client_without_a_create_method_is_left_alone() -> None:
    client = ns(chat=ns(completions=ns()), messages=ns(create=None))
    assert et.wrap_openai(client) is client
    assert et.wrap_anthropic(client) is client


# --- to a running evalkit server -----------------------------------------------------------


TOKEN = "sdk-test-token-0123456789"


@pytest.fixture
def server(sessions: sessionmaker[Session]) -> Iterator[str]:
    settings = Settings.from_env({"EVALKIT_API_TOKENS": TOKEN, "EVALKIT_MAX_ACTIVE_RUNS": "0"})
    app = create_app(settings, sessions=sessions, claude=FakeAnthropic().client())
    config = uvicorn.Config(
        BodyLimit(app, settings.max_body_bytes),
        host="127.0.0.1",
        port=0,
        log_config=None,
        access_log=False,
        lifespan="on",
    )
    srv = uvicorn.Server(config)
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not srv.started:
        assert time.monotonic() < deadline, "server did not start"
        time.sleep(0.01)
    port = srv.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}/v1/traces"
    srv.should_exit = True
    thread.join(10)


def test_traces_reach_a_running_evalkit_over_http(
    server: str, sessions: sessionmaker[Session], tmp_path: Path
) -> None:
    fake = FakeAnthropic()
    fake.default = json_reply(message("Table booked for 19:00."))
    tracer = et.configure(server, token=TOKEN, service_name="booking-agent", env={})
    client = et.wrap_anthropic(claude(fake))

    @et.trace(kind="server")
    def handle(question: str) -> str:
        reply = client.messages.create(
            model="claude-haiku-5-5",
            max_tokens=64,
            messages=[{"role": "user", "content": question}],
        )
        return reply.content[0].text  # type: ignore[union-attr]

    for i in range(25):
        assert handle(f"Book 2 people on 2026-12-{i + 1:02d}") == "Table booked for 19:00."
    assert et.flush(10)
    assert tracer.stats() == et.Stats(exported=50)
    with sessions() as s:
        rows = s.scalars(select(TraceSpan).order_by(TraceSpan.start_ns)).all()
    assert len(rows) == 50
    chats = [r for r in rows if r.operation == "chat"]
    assert len(chats) == 25
    assert {r.service for r in rows} == {"booking-agent"}
    assert {r.provider for r in chats} == {"anthropic"}
    assert {r.output_text for r in chats} == {"Table booked for 19:00."}
    assert chats[0].input_text == "Book 2 people on 2026-12-01"
    roots = {r.span_id: r for r in rows if r.parent_span_id is None}
    assert len(roots) == 25
    assert all(roots[c.parent_span_id].trace_id == c.trace_id for c in chats)  # type: ignore[index]

    # A wrong token is refused by the server, counted, and does not raise.
    bad = et.configure(server, token="wrong-token-0123456789", env={})
    with et.span("refused"):
        pass
    assert et.flush(10)
    assert bad.stats().failed == 1
    et.shutdown()
