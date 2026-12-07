"""OTLP/HTTP JSON parsing and the GenAI semantic conventions (``evalkit.otlp``)."""

import contextlib
import json
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evalkit import otlp
from evalkit.otlp import OtlpError, SpanError, any_value, attributes, parse_export, parse_span
from tests.otlp_payloads import NOW_NS, attrs, chat_span, export, span


def one(raw: dict[str, Any], **kw: Any) -> otlp.Span:
    return parse_span(raw, service=kw.pop("service", "svc"), **kw)


def test_a_full_export_request() -> None:
    body = {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": attrs({"service.name": "support-bot", "host.name": "web-1"})
                },
                "scopeSpans": [
                    {
                        "scope": {"name": "opentelemetry.instrumentation.anthropic"},
                        "spans": [
                            chat_span(
                                "5B8EFFF798038103D269B633813FC60C",
                                "EEE19B7EC3C1B174",
                                parent="EEE19B7EC3C1B173",
                                status=2,
                                message="overloaded",
                            ),
                            span(7, 8, name="retrieve", kind=1),
                        ],
                    }
                ],
            }
        ]
    }
    parsed = parse_export(json.dumps(body).encode())
    assert parsed.rejected == []
    first, second = parsed.spans
    # Ids are stored lower case, as W3C trace context writes them.
    assert first.trace_id == "5b8efff798038103d269b633813fc60c"
    assert first.span_id == "eee19b7ec3c1b174"
    assert first.parent_span_id == "eee19b7ec3c1b173"
    assert (first.kind, first.status, first.status_message) == ("client", "error", "overloaded")
    assert first.service == "support-bot"
    assert first.scope == "opentelemetry.instrumentation.anthropic"
    assert first.resource == {"service.name": "support-bot", "host.name": "web-1"}
    assert (first.start_ns, first.end_ns) == (NOW_NS, NOW_NS + 250_000_000)
    g = first.genai
    assert g is not None
    assert (g.operation, g.provider, g.request_model, g.response_model) == (
        "chat",
        "anthropic",
        "claude-sonnet-5-5",
        "claude-sonnet-5-5",
    )
    assert (g.input_tokens, g.output_tokens, g.finish_reasons) == (20, 7, ["end_turn"])
    assert g.input_text == "Where is my order?"
    assert g.output_text == "It ships tomorrow."
    assert second.parent_span_id is None
    assert (second.kind, second.status, second.genai) == ("internal", "unset", None)


def test_every_attribute_value_kind() -> None:
    raw = [
        {"key": "s", "value": {"stringValue": "x"}},
        {"key": "b", "value": {"boolValue": False}},
        {"key": "i", "value": {"intValue": "-9223372036854775808"}},
        {"key": "j", "value": {"intValue": 42}},
        {"key": "d", "value": {"doubleValue": 0.5}},
        {"key": "d_int", "value": {"doubleValue": 2}},
        {"key": "nan", "value": {"doubleValue": "NaN"}},
        {"key": "inf", "value": {"doubleValue": "-Infinity"}},
        {"key": "bytes", "value": {"bytesValue": "AQID"}},
        {"key": "arr", "value": {"arrayValue": {"values": [{"intValue": "1"}, {}]}}},
        {"key": "empty_arr", "value": {"arrayValue": {}}},
        {
            "key": "kv",
            "value": {"kvlistValue": {"values": [{"key": "a", "value": {"stringValue": "b"}}]}},
        },
        {"key": "none", "value": {}},
        {"key": "missing"},
    ]
    assert attributes(raw) == {
        "s": "x",
        "b": False,
        "i": -(2**63),
        "j": 42,
        "d": 0.5,
        "d_int": 2.0,
        "nan": "NaN",
        "inf": "-Infinity",
        "bytes": "AQID",
        "arr": [1, None],
        "empty_arr": [],
        "kv": {"a": "b"},
        "none": None,
        "missing": None,
    }
    assert attributes(None) == {}


def test_a_repeated_key_keeps_its_last_value_and_attributes_are_bounded() -> None:
    assert attributes(attrs({"k": 1}) + attrs({"k": 2})) == {"k": 2}
    many = [{"key": f"k{i}", "value": {"intValue": str(i)}} for i in range(otlp.MAX_ATTRIBUTES + 5)]
    kept = attributes(many)
    assert len(kept) == otlp.MAX_ATTRIBUTES
    assert "k0" in kept
    assert f"k{otlp.MAX_ATTRIBUTES}" not in kept
    # A key already kept is still updated once the bound is reached.
    assert attributes([*many, {"key": "k0", "value": {"intValue": "-1"}}])["k0"] == -1


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"stringValue": 1}, "stringValue must be a string"),
        ({"boolValue": "true"}, "boolValue must be a boolean"),
        ({"intValue": "1.5"}, "intValue must be an integer"),
        ({"intValue": True}, "intValue must be an integer"),
        ({"intValue": str(2**63)}, "intValue is out of range"),
        ({"doubleValue": "1.5"}, "doubleValue must be a number"),
        ({"doubleValue": True}, "doubleValue must be a number"),
        ({"bytesValue": "not base64!"}, "bytesValue is not base64"),
        ({"bytesValue": 3}, "bytesValue must be base64 text"),
        ({"arrayValue": []}, "arrayValue must be an object"),
        ({"arrayValue": {"values": {}}}, "arrayValue.values must be a list"),
        ({"kvlistValue": {"values": [{"value": {}}]}}, "must have a string key"),
        ({"stringValue": "a", "intValue": "1"}, "one value field"),
        ("text", "one value field"),
        ({"fooValue": 1}, "unknown attribute value field 'fooValue'"),
    ],
)
def test_malformed_attribute_values(raw: Any, message: str) -> None:
    with pytest.raises(SpanError, match=message):
        any_value(raw)


def test_values_nested_too_deep_are_refused() -> None:
    nested: dict[str, Any] = {"stringValue": "leaf"}
    for _ in range(otlp.MAX_DEPTH):
        nested = {"arrayValue": {"values": [nested]}}
    assert any_value(nested) is not None
    with pytest.raises(SpanError, match="nested deeper"):
        any_value({"arrayValue": {"values": [nested]}})


def test_long_lists_and_strings_are_cut_not_refused() -> None:
    long = "x" * (otlp.MAX_STRING + 10)
    got = any_value({"stringValue": long})
    assert len(got) == otlp.MAX_STRING
    assert got.endswith(otlp.TRUNCATED)
    items = {"arrayValue": {"values": [{"intValue": "1"}] * (otlp.MAX_ARRAY + 1)}}
    assert len(any_value(items)) == otlp.MAX_ARRAY
    named = one(span(1, 2, name="n" * 5000))
    assert len(named.name) == otlp.MAX_NAME


def test_strings_are_made_storable() -> None:
    # PostgreSQL text cannot hold NUL, and a lone surrogate cannot be UTF-8.
    body = json.dumps(export(span(1, 2, name="a\u0000b", attributes={"k": "x\ud800y"})))
    (s,) = parse_export(body).spans
    assert s.name == "a�b"
    assert s.attributes["k"] == "x�y"
    s.attributes["k"].encode("utf-8")
    # A valid surrogate pair (an emoji written as two escapes) is left alone.
    (pair,) = parse_export(
        r'{"resourceSpans":[{"scopeSpans":[{"spans":['
        + json.dumps(span(1, 2, name="ok")).replace('"ok"', r'"😀"')
        + "]}]}]}"
    ).spans
    assert pair.name == "\U0001f600"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"traceId": "abc"}, "traceId must be 32 hex digits"),
        ({"traceId": "0" * 32}, "traceId is all zeros"),
        ({"traceId": None}, "traceId must be 32 hex digits"),
        ({"spanId": "g" * 16}, "spanId must be 16 hex digits"),
        ({"spanId": "0" * 16}, "spanId is all zeros"),
        ({"parentSpanId": "123"}, "parentSpanId must be 16 hex digits"),
        ({"name": 5}, "name must be a string"),
        ({"startTimeUnixNano": "0"}, "startTimeUnixNano is missing"),
        ({"startTimeUnixNano": None}, "startTimeUnixNano is missing"),
        ({"startTimeUnixNano": "-5"}, "startTimeUnixNano must be an unsigned integer"),
        ({"startTimeUnixNano": 1.5}, "startTimeUnixNano must be an unsigned integer"),
        ({"startTimeUnixNano": str(2**64)}, "startTimeUnixNano is out of range"),
        ({"endTimeUnixNano": str(NOW_NS - 1)}, "endTimeUnixNano is before startTimeUnixNano"),
        ({"kind": 9}, "kind is not a span kind"),
        ({"kind": True}, "kind is not a span kind"),
        ({"kind": "SPAN_KIND_SIDEWAYS"}, "kind is not a span kind"),
        ({"status": []}, "status must be an object"),
        ({"status": {"code": 3}}, "status.code is not a status code"),
        ({"status": {"code": "STATUS_CODE_BAD"}}, "status.code is not a status code"),
        ({"status": {"code": 0, "message": 1}}, "status.message must be a string"),
        ({"attributes": {}}, "attributes must be a list"),
        ({"attributes": [{"value": {}}]}, "string key"),
        ({"events": [1]}, "event must be an object"),
        ({"events": [{"name": 1}]}, "event name must be a string"),
        ({"events": {}}, "events must be a list"),
        ({"links": ["x"]}, "link must be an object"),
        ({"links": [{"traceId": "1" * 32, "spanId": "z"}]}, "link spanId"),
    ],
)
def test_malformed_spans_are_rejected(change: dict[str, Any], message: str) -> None:
    raw = {**span(1, 2), **change}
    with pytest.raises(SpanError, match=message):
        one(raw)
    with pytest.raises(SpanError, match="span must be an object"):
        one([])  # type: ignore[arg-type]


def test_enum_names_numbers_and_numeric_times() -> None:
    raw = {
        **span(1, 2),
        "kind": "SPAN_KIND_CONSUMER",
        "status": {"code": "STATUS_CODE_OK"},
        "startTimeUnixNano": NOW_NS,
        "endTimeUnixNano": NOW_NS,
    }
    s = one(raw)
    assert (s.kind, s.status, s.start_ns, s.end_ns) == ("consumer", "ok", NOW_NS, NOW_NS)
    for number, name in enumerate(otlp.KINDS):
        assert one({**span(1, 2), "kind": number}).kind == name
    assert one({**span(1, 2), "status": {}}).status == "unset"
    assert one({k: v for k, v in span(1, 2).items() if k != "kind"}).kind == "unspecified"


def test_events_and_links() -> None:
    raw = span(1, 2, events=[{"name": "exception", "attributes": {"exception.type": "Timeout"}}])
    raw["links"] = [{"traceId": "A" * 32, "spanId": "b" * 16, "attributes": attrs({"n": 1})}]
    s = one(raw)
    assert s.events == [
        {"name": "exception", "time_ns": NOW_NS, "attributes": {"exception.type": "Timeout"}}
    ]
    assert s.links == [{"trace_id": "a" * 32, "span_id": "b" * 16, "attributes": {"n": 1}}]
    raw["events"] = [{"name": "e"}] * (otlp.MAX_EVENTS + 3)
    raw["links"] = [{"traceId": "a" * 32, "spanId": "b" * 16}] * (otlp.MAX_LINKS + 3)
    s = one(raw)
    assert (len(s.events), len(s.links)) == (otlp.MAX_EVENTS, otlp.MAX_LINKS)
    assert s.events[0] == {"name": "e", "time_ns": 0, "attributes": {}}


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (b"\xff", "not JSON"),
        (b"{", "not JSON"),
        (b"[]", "JSON object"),
        (b'{"resourceSpans": {}}', "resourceSpans must be a list"),
        (b'{"resourceSpans": [1]}', "resourceSpans entry"),
        (b'{"resourceSpans": [{"resource": []}]}', "resource must be an object"),
        (
            b'{"resourceSpans": [{"resource": {"attributes": [{"key": "k", "value": 1}]}}]}',
            "resource attributes",
        ),
        (b'{"resourceSpans": [{"scopeSpans": 1}]}', "scopeSpans must be a list"),
        (b'{"resourceSpans": [{"scopeSpans": [1]}]}', "scopeSpans entry"),
        (b'{"resourceSpans": [{"scopeSpans": [{"spans": {}}]}]}', "spans must be a list"),
    ],
)
def test_bodies_that_are_not_export_requests(body: bytes, message: str) -> None:
    with pytest.raises(OtlpError, match=message):
        parse_export(body)


def test_an_empty_request_is_valid() -> None:
    for body in ("{}", '{"resourceSpans": []}', '{"resourceSpans": [{}]}'):
        parsed = parse_export(body)
        assert (parsed.spans, parsed.rejected) == ([], [])


def test_rejections_count_spans_across_resources_and_scopes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad = {**span(1, 3), "traceId": "nope"}
    body = {
        "resourceSpans": [
            {"scopeSpans": [{"spans": [span(1, 1), bad]}, {"spans": [span(1, 2)]}]},
            {
                "resource": {"attributes": attrs({"service.name": 5})},
                "scopeSpans": [{"scope": "x", "spans": [bad, span(2, 1)]}],
            },
        ]
    }
    parsed = parse_export(json.dumps(body))
    assert [r.index for r in parsed.rejected] == [1, 3]
    assert [s.index for s in parsed.spans] == [0, 2, 4]
    assert parsed.rejected[0].reason == "traceId must be 32 hex digits"
    assert [s.service for s in parsed.spans] == ["unknown_service", "unknown_service", "5"]
    assert parsed.spans[2].scope == ""
    monkeypatch.setattr(otlp, "MAX_SPANS", 4)
    with pytest.raises(OtlpError, match="more than 4 spans"):
        parse_export(json.dumps(body))


# --- GenAI semantic conventions ----------------------------------------------


def genai_of(attributes: dict[str, Any], events: list[dict[str, Any]] | None = None) -> otlp.GenAI:
    g = one(span(1, 2, attributes=attributes, events=events)).genai
    assert g is not None
    return g


def test_current_conventions_with_parts_tools_and_system_instructions() -> None:
    g = genai_of(
        {
            "gen_ai.operation.name": "chat",
            "gen_ai.system": "openai",  # the old name of gen_ai.provider.name
            "gen_ai.system_instructions": [{"type": "text", "content": "Be brief."}],
            "gen_ai.input.messages": json.dumps(
                [
                    {"role": "user", "parts": [{"type": "text", "content": "Weather in Paris?"}]},
                    {
                        "role": "assistant",
                        "parts": [
                            {
                                "type": "tool_call",
                                "id": "c1",
                                "name": "weather",
                                "arguments": {"city": "Paris"},
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "parts": [{"type": "tool_call_response", "id": "c1", "response": "18C"}],
                    },
                    {"role": "user", "parts": [{"type": "text", "content": "And Rome?"}, "!"]},
                ]
            ),
            "gen_ai.output.messages": json.dumps(
                [
                    {
                        "role": "assistant",
                        "parts": [
                            {"type": "image", "uri": "x"},
                            {"type": "text", "content": "21C"},
                        ],
                        "finish_reason": "stop",
                    },
                    "not a message",
                ]
            ),
        }
    )
    assert g.provider == "openai"
    assert g.system == [{"role": "system", "content": "Be brief."}]
    assert g.input_messages == [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": '[tool call weather] {"city": "Paris"}'},
        {"role": "tool", "content": "[tool result c1] 18C"},
        {"role": "user", "content": "And Rome?\n!"},
    ]
    assert g.output_messages == [
        {"role": "assistant", "content": "[image]\n21C"},
        {"role": "user", "content": "not a message"},
    ]
    assert g.input_text == "And Rome?\n!"
    assert g.output_text == "[image]\n21C\nnot a message"
    assert g.finish_reasons == ["stop"]


def test_messages_as_structured_values_and_odd_shapes() -> None:
    g = genai_of(
        {
            "gen_ai.input.messages": [{"role": "user", "content": "plain content"}],
            "gen_ai.output.messages": "not json [",
            "gen_ai.system_instructions": "{broken",
            "gen_ai.provider.name": "aws.bedrock",
        }
    )
    assert g.input_messages == [{"role": "user", "content": "plain content"}]
    assert g.output_messages == []
    assert g.output_text is None
    assert g.system == [{"role": "system", "content": "{broken"}]
    g = genai_of({"gen_ai.input.messages": json.dumps([{"parts": {"content": "one part"}}])})
    assert g.input_messages == [{"role": "user", "content": "one part"}]
    g = genai_of({"gen_ai.input.messages": json.dumps([{"role": "user", "parts": 7}])})
    assert g.input_messages == [{"role": "user", "content": "7"}]
    g = genai_of({"gen_ai.input.messages": json.dumps([{"role": "system", "parts": []}])})
    assert g.input_text is None
    assert g.system == []


def test_per_message_events_from_older_instrumentation() -> None:
    g = genai_of(
        {"gen_ai.system": "anthropic", "gen_ai.usage.prompt_tokens": 11},
        events=[
            {"name": "gen_ai.system.message", "attributes": {"content": "Be kind."}},
            {"name": "gen_ai.user.message", "attributes": {"content": "Hi"}},
            {
                "name": "gen_ai.assistant.message",
                "attributes": {
                    "content": "",
                    "tool_calls": json.dumps(
                        [{"id": "t", "function": {"name": "lookup", "arguments": '{"q":1}'}}]
                    ),
                },
            },
            {"name": "gen_ai.tool.message", "attributes": {"content": {"rows": 1}, "id": "t"}},
            {
                "name": "gen_ai.choice",
                "attributes": {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": json.dumps({"role": "assistant", "content": "Hello!"}),
                },
            },
            {"name": "gen_ai.choice", "attributes": {"content": "Second", "finish_reason": "stop"}},
            {"name": "unrelated"},
        ],
    )
    assert g.provider == "anthropic"
    assert g.input_tokens == 11
    assert g.output_tokens is None
    assert g.system == [{"role": "system", "content": "Be kind."}]
    assert g.input_messages == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": '[tool call lookup] {"q":1}'},
        {"role": "tool", "content": '{"rows": 1}'},
    ]
    assert g.output_messages == [
        {"role": "assistant", "content": "Hello!"},
        {"role": "assistant", "content": "Second"},
    ]
    assert g.finish_reasons == ["stop"]


def test_indexed_prompt_and_completion_attributes() -> None:
    g = genai_of(
        {
            "gen_ai.request.model": "gpt-5",
            "gen_ai.usage.completion_tokens": 3,
            "gen_ai.prompt.1.role": "user",
            "gen_ai.prompt.1.content": "What is 2+2?",
            "gen_ai.prompt.0.role": "system",
            "gen_ai.prompt.0.content": "You are a calculator.",
            "gen_ai.prompt.2.content": "No role given",
            "gen_ai.completion.0.content": "4",
            "gen_ai.completion.0.finish_reason": "stop",
            "gen_ai.prompt.x.content": "not indexed",
        }
    )
    assert g.system == [{"role": "system", "content": "You are a calculator."}]
    assert g.input_messages == [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "user", "content": "No role given"},
    ]
    assert g.output_messages == [{"role": "assistant", "content": "4"}]
    assert (g.request_model, g.output_tokens) == ("gpt-5", 3)


def test_token_counts_and_finish_reasons_are_checked() -> None:
    def tokens(v: Any) -> int | None:
        return genai_of({"gen_ai.usage.input_tokens": v}).input_tokens

    assert tokens(5) == 5
    assert tokens(5.0) == 5
    assert tokens(5.5) is None
    assert tokens(-1) is None
    assert tokens(2**40) is None
    assert tokens("5") is None
    assert tokens(True) is None
    assert genai_of({"gen_ai.response.finish_reasons": "length"}).finish_reasons == ["length"]
    assert genai_of({"gen_ai.response.finish_reasons": ["a", 1]}).finish_reasons == ["a"]
    assert genai_of({"gen_ai.response.finish_reasons": 3}).finish_reasons == []


def test_spans_without_genai_conventions() -> None:
    assert one(span(1, 2, attributes={"http.method": "GET"})).genai is None
    # One gen_ai event is enough to mark a span as a model call.
    g = one(span(1, 2, events=[{"name": "gen_ai.user.message", "attributes": {}}])).genai
    assert g is not None
    assert g.input_messages == [{"role": "user", "content": ""}]


# --- Robustness ---------------------------------------------------------------

json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=20),
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(st.text(max_size=8), inner),
    max_leaves=25,
)
span_fields = st.sampled_from(
    [
        "traceId",
        "spanId",
        "parentSpanId",
        "name",
        "kind",
        "startTimeUnixNano",
        "endTimeUnixNano",
        "attributes",
        "events",
        "links",
        "status",
    ]
)


@settings(max_examples=300, deadline=None)
@given(st.one_of(json_values, st.binary(max_size=64).map(lambda b: b.decode("latin-1"))))
def test_arbitrary_bodies_raise_only_otlp_errors(body: Any) -> None:
    with contextlib.suppress(OtlpError):
        parse_export(json.dumps(body) if not isinstance(body, str) else body)


@settings(max_examples=300, deadline=None)
@given(st.dictionaries(span_fields, json_values, max_size=4))
def test_a_corrupted_span_is_rejected_alone(corruption: dict[str, Any]) -> None:
    bad = {**chat_span(9, 9), **corruption}
    parsed = parse_export(json.dumps(export(span(1, 1), bad, span(2, 2))))
    # The good spans always survive, and the corrupted one is either accepted
    # (the change happened to be valid) or reported, never both, never lost.
    good = [s.span_id for s in parsed.spans if s.span_id != f"{9:016x}"]
    assert good == [f"{1:016x}", f"{2:016x}"]
    assert len(parsed.spans) + len(parsed.rejected) == 3
    assert all(r.index == 1 for r in parsed.rejected)
    for s in parsed.spans:
        json.dumps(s.attributes, allow_nan=False)
        json.dumps(s.events, allow_nan=False)
