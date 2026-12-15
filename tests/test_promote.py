"""Promoting traces into dataset drafts: the filter language, selection,
redaction at promotion, dedupe, storage and review, the CLI and the API."""

from __future__ import annotations

import io
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx2
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from evalkit import promote as promote_mod
from evalkit.api import create_app
from evalkit.cli import main
from evalkit.config import Settings
from evalkit.datasets import Case, Conversation, get_dataset, import_dataset, load_cases
from evalkit.db import make_engine, make_session_factory, upgrade
from evalkit.db.models import CaseDraft, Generation, OnlineScore, TraceSpan
from evalkit.generate import approve, list_drafts, reject
from evalkit.otlp import parse_export
from evalkit.promote import (
    And,
    Compare,
    Expr,
    FieldRef,
    FilterError,
    Has,
    In,
    Literal_,
    Not,
    Op,
    Or,
    PromoteSpec,
    draft_text,
    evaluate,
    parse_filter,
    preview,
    promote,
    pushdown,
    score_names,
    span_record,
    tokenize,
)
from evalkit.redaction import PatternSpec, RedactionConfig, Redactor
from evalkit.traces import Ingestor, day_of
from tests.fake_anthropic import FakeAnthropic
from tests.otlp_payloads import NOW, NOW_NS, chat_span, export, span

TOKEN = "test-token-0123456789"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
ORDERS = Redactor(RedactionConfig(patterns=(PatternSpec(name="ORDER_ID", pattern=r"ORD-\d{5}"),)))


def ingest(sessions: sessionmaker[Session], *spans: dict[str, Any], **kw: Any) -> None:
    ing = Ingestor(sessions, clock=lambda: NOW + 3600)
    result = ing.ingest(parse_export(json.dumps(export(*spans, **kw))))
    assert not result.rejected


def score(
    sessions: sessionmaker[Session], trace: int, span_id: int, value: float, **kw: Any
) -> None:
    with sessions() as s:
        row = s.scalars(
            select(TraceSpan).where(
                TraceSpan.trace_id == f"{trace:032x}", TraceSpan.span_id == f"{span_id:016x}"
            )
        ).one()
        s.add(
            OnlineScore(
                evaluator=kw.get("evaluator", "helpful"),
                day=row.day,
                trace_id=row.trace_id,
                span_id=row.span_id,
                state=kw.get("state", "scored"),
                enqueued_at=datetime.now(UTC),
                value=value,
            )
        )
        s.commit()


def spec(**kw: Any) -> PromoteSpec:
    return PromoteSpec.model_validate({"dataset": "regressions", "filter": "has input", **kw})


def generations(sessions: sessionmaker[Session]) -> int:
    with sessions() as s:
        return int(s.scalar(select(func.count()).select_from(Generation)) or 0)


# --- The filter language ------------------------------------------------------


def ref(key: str, namespace: str | None = None) -> FieldRef:
    return FieldRef(namespace, key)


def test_precedence_is_not_then_and_then_or() -> None:
    expr = parse_filter('status = "error" or service = "bot" and not score.helpful >= 0.5')
    assert expr == Or(
        (
            Compare(ref("status"), "=", "error"),
            And(
                (
                    Compare(ref("service"), "=", "bot"),
                    Not(Compare(ref("helpful", "score"), ">=", 0.5)),
                )
            ),
        )
    )
    grouped = parse_filter('(status = "error" or service = "bot") and has output')
    assert isinstance(grouped, And)
    assert isinstance(grouped.items[0], Or)


def test_fields_literals_and_operators() -> None:
    expr = parse_filter(
        "attr.gen_ai.request.temperature > 0.5 and attr[\"http route\"] == '/chat' "
        "and resource.deployment-env != \"prod\" and finish_reasons in ['max_tokens', 'length'] "
        'and model not in ["a", 1, -2.5e3, true, null] and input ~ \'refund\' and name ^= "chat" '
        'and output !~ "sorry" and input_tokens <= 100 and duration_ms < 1e4'
    )
    assert isinstance(expr, And)
    assert expr.items[0] == Compare(ref("gen_ai.request.temperature", "attr"), ">", 0.5)
    assert expr.items[1] == Compare(ref("http route", "attr"), "=", "/chat")
    assert expr.items[2] == Compare(ref("deployment-env", "resource"), "!=", "prod")
    assert expr.items[3] == In(ref("finish_reasons"), ("max_tokens", "length"))
    assert expr.items[4] == In(ref("model"), ("a", 1, -2500.0, True, None), negated=True)
    assert [type(i).__name__ for i in expr.items[5:]] == ["Compare"] * 5
    assert score_names(parse_filter("score.a < 1 or not has score.b or score.c in [1]")) == {
        "a",
        "b",
        "c",
    }


def test_the_canonical_form_parses_back() -> None:
    text = (
        'not (service = \'a\' or status = "error") and attr["x y"] in [1, 2.5] '
        'or has score.helpful and not not output ~ "a\\"b\\\\c\\n"'
    )
    expr = parse_filter(text)
    assert str(expr) == (
        'not (service = "a" or status = "error") and attr["x y"] in [1, 2.5] '
        'or has score.helpful and not not output ~ "a\\"b\\\\c\\n"'
    )
    assert parse_filter(str(expr)) == expr


@pytest.mark.parametrize(
    ("text", "message", "position"),
    [
        ("", "empty filter", 1),
        ("   ", "empty filter", 1),
        ("colour = 'red'", "unknown field 'colour'", 1),
        ("service", "expected an operator after service, found the end", 8),
        ("service = ", "expected a value, found the end", 11),
        ("service = 'bot", "string is not closed", 11),
        ("service = 'b\\x'", "unknown escape in string", 13),
        ("service = $", "unexpected character '$'", 11),
        ("service = 'a' service", "unexpected 'service'", 15),
        ("(service = 'a'", "expected ')', found the end", 15),
        ("score < 1", 'score needs a key: score.KEY or score["KEY"]', 1),
        ("attr[''] = 1", "attr[...] takes a non-empty string", 6),
        ("attr[1] = 1", "attr[...] takes a non-empty string", 6),
        ("attr. = 1", "expected a key after '.'", 7),
        ("status < true", "< compares numbers or strings", 8),
        ("output ~ 3", "~ takes a string", 8),
        ("model not 'a'", "expected 'in' after 'not'", 11),
        ("model in []", "expected a value, found ']'", 11),
        ("and = 1", "expected a field, found 'and'", 1),
        ("has 'x'", "expected a field, found \"'x'\"", 5),
    ],
)
def test_errors_say_what_and_where(text: str, message: str, position: int) -> None:
    with pytest.raises(FilterError) as caught:
        parse_filter(text)
    assert caught.value.message == f"filter: {message} at position {position}"
    assert caught.value.position == position - 1


def test_filters_are_bounded() -> None:
    with pytest.raises(FilterError, match="longer than 4096"):
        tokenize("a" * 4097)
    with pytest.raises(FilterError, match="nested deeper than 32"):
        parse_filter("(" * 33 + "has input" + ")" * 33)
    with pytest.raises(FilterError, match="nested deeper than 32"):
        parse_filter("not " * 40 + "has input")
    parse_filter("(" * 31 + "has input" + ")" * 31)
    many = ", ".join(str(i) for i in range(257))
    with pytest.raises(FilterError, match="more than 256 values"):
        parse_filter(f"input_tokens in [{many}]")
    with pytest.raises(FilterError, match="number out of range"):
        parse_filter("input_tokens < 1e999")
    # A long chain of "and" is a loop, not recursion.
    parse_filter(" and ".join(["has input"] * 250))


RECORD: dict[str, Any] = {
    "service": "support-bot",
    "status": "error",
    "input": "Where is my REFUND?",
    "output": None,
    "input_tokens": 120,
    "duration_ms": 250.0,
    "finish_reasons": ["max_tokens", "end_turn"],
    "attr": {"flag": True, "count": 1, "tags": ["a", "b"]},
    "resource": {},
    "score": {"helpful": 0.25},
}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('service = "support-bot"', True),
        ('service != "support-bot"', False),
        ('service ^= "support"', True),
        ('service ^= "Support"', False),
        ('input ~ "refund"', True),
        ('input !~ "refund"', False),
        ("score.helpful < 0.5", True),
        ("score.helpful >= 0.25", True),
        ("score.correct < 0.5", False),  # a missing value fails every comparison
        ("score.correct >= 0.5", False),
        ("not score.correct >= 0.5", True),
        ("score.correct = null", True),
        ("score.helpful = null", False),
        ("score.helpful != null", True),
        ("has score.correct", False),
        ("has output", False),
        ("output = null", True),
        ('output != "x"', True),  # != is not =, so a missing value passes
        ('output ~ "x"', False),
        ("input_tokens > 100 and duration_ms <= 250", True),
        ("input_tokens = 120.0", True),
        ('input_tokens = "120"', False),  # no coercion between strings and numbers
        ('input_tokens < "200"', False),
        ('service < "t"', True),  # strings compare with strings
        ("attr.flag = true", True),
        ("attr.flag = 1", False),  # true is not 1
        ("attr.count = true", False),
        ("attr.count = 1", True),
        ('attr.tags = "b"', True),  # any element of a list
        ('attr.tags != "b"', False),
        ('attr.tags in ["c", "a"]', True),
        ('attr.tags not in ["c"]', True),
        ('finish_reasons = "max_tokens"', True),
        ('finish_reasons ~ "TOKENS"', True),
        ('finish_reasons ^= "end"', True),
        ('finish_reasons < "a"', False),
        ("finish_reasons = null", False),
        ('status in ["ok", "error"] and not status in ["ok"]', True),
        ('resource.region = "eu"', False),
        ("status = 'ok' or score.helpful < 0.3", True),
    ],
)
def test_evaluation(text: str, expected: bool) -> None:
    assert evaluate(parse_filter(text), RECORD) is expected


def test_pushdown_takes_only_top_level_string_equalities() -> None:
    assert pushdown(parse_filter('service = "a" and score.x < 1')) == {"service": ("a",)}
    assert pushdown(
        parse_filter('service in ["a", "b"] and service in ["b", "c"] and status = "error"')
    ) == {"service": ("b",), "status": ("error",)}
    assert pushdown(parse_filter('service = "a" and service = "b"')) == {"service": ()}
    for text in (
        'service = "a" or status = "error"',
        'service != "a"',
        'service not in ["a"]',
        "not service = 'a'",
        "input = 'x'",  # not an indexed column
        'attr.service = "a"',
        "service in ['a', 1]",
        'service ~ "a"',
    ):
        assert pushdown(parse_filter(text)) == {}, text


# Hypothesis: any text either parses or raises FilterError, and every tree
# prints to a filter that parses back to it.

keys = st.from_regex(
    r"[A-Za-z_][A-Za-z0-9_-]{0,8}(\.[A-Za-z_][A-Za-z0-9_]{0,5}){0,2}", fullmatch=True
)
odd_keys = st.text(min_size=1, max_size=12)
fields = st.one_of(
    st.sampled_from(sorted(promote_mod.FIELDS)).map(lambda k: FieldRef(None, k)),
    st.tuples(st.sampled_from(promote_mod.NAMESPACES), st.one_of(keys, odd_keys)).map(
        lambda t: FieldRef(*t)
    ),
)
numbers = st.one_of(
    st.integers(min_value=-(10**12), max_value=10**12),
    st.floats(allow_nan=False, allow_infinity=False, width=64),
)
literals = st.one_of(st.none(), st.booleans(), numbers, st.text(max_size=12))


def ops(*names: Op) -> st.SearchStrategy[Op]:
    return st.sampled_from(names)


def compare(t: tuple[FieldRef, Op, Literal_]) -> Compare:
    return Compare(*t)


comparisons = st.one_of(
    st.tuples(fields, ops("=", "!="), literals).map(compare),
    st.tuples(fields, ops("<", "<=", ">", ">="), st.one_of(numbers, st.text())).map(compare),
    st.tuples(fields, ops("~", "!~", "^="), st.text(max_size=12)).map(compare),
    st.tuples(fields, st.lists(literals, min_size=1, max_size=4), st.booleans()).map(
        lambda t: In(t[0], tuple(t[1]), t[2])
    ),
    fields.map(Has),
)


def _trees(children: st.SearchStrategy[Expr]) -> st.SearchStrategy[Expr]:
    # Parsing flattens "a and (b and c)" into one And, so generate it flat.
    return st.one_of(
        children.map(Not),
        st.lists(children.filter(lambda e: not isinstance(e, And)), min_size=2, max_size=3).map(
            lambda items: And(tuple(items))
        ),
        st.lists(children.filter(lambda e: not isinstance(e, Or)), min_size=2, max_size=3).map(
            lambda items: Or(tuple(items))
        ),
    )


trees = st.recursive(comparisons, _trees, max_leaves=12)


@settings(max_examples=400, deadline=None)
@given(trees)
def test_every_tree_round_trips(expr: Expr) -> None:
    assert parse_filter(str(expr)) == expr


ALPHABET = st.sampled_from(
    [
        *"abcdefghis_.[]()\"'\\=!<>~^-0123456789 ,\n",
        *("and", "or", "not", "in", "has", "null", "true", "score", "attr", "service", "input"),
    ]
)


@settings(max_examples=600, deadline=None)
@given(st.one_of(st.text(max_size=60), st.lists(ALPHABET, max_size=30).map(" ".join)))
def test_any_text_parses_or_fails_cleanly(text: str) -> None:
    position: int | None = None
    try:
        expr = parse_filter(text)
    except FilterError as exc:
        position = exc.position
    if position is not None:
        assert 0 <= position <= len(text)
        return
    assert parse_filter(str(expr)) == expr
    evaluate(expr, RECORD)


# --- Selection, redaction and dedupe -------------------------------------------


def test_spec_is_validated() -> None:
    with pytest.raises(ValidationError, match="unknown field 'colour'"):
        spec(filter="colour = 1")
    with pytest.raises(ValidationError, match="until must be after since"):
        spec(since="2025-12-15T12:00:00Z", until="2025-12-15T11:00:00Z")
    with pytest.raises(ValidationError, match="tags must be unique"):
        spec(tags=["a", "a"])
    naive = spec(since="2025-12-15T12:00:00")
    assert naive.since == datetime(2025, 12, 15, 12, tzinfo=UTC)


def seed(sessions: sessionmaker[Session]) -> None:
    """Five model calls of the support bot (two asking the same thing), one of
    another service, and an agent root span with no input."""
    ingest(
        sessions,
        span(1, 1, name="invoke_agent", kind=2, start_ns=NOW_NS),
        chat_span(1, 2, parent=1, start_ns=NOW_NS + 1, question="Refund ORD-12345 please"),
        chat_span(
            2,
            3,
            start_ns=NOW_NS + 2,
            question="Mail me at jo@example.com about ORD-55555",
            answer="Sorry, I cannot help with ORD-55555.",
            status=2,
        ),
        chat_span(3, 4, start_ns=NOW_NS + 3, question="Where is my parcel?"),
        chat_span(4, 5, start_ns=NOW_NS + 4, question="Where is my parcel?", answer="No idea."),
        chat_span(5, 6, start_ns=NOW_NS + 5, question="How do I reset my password?"),
    )
    ingest(sessions, chat_span(6, 7, start_ns=NOW_NS + 6, question="Hi there"), service="billing")
    for trace, span_id, value in ((1, 2, 0.2), (2, 3, 0.0), (3, 4, 0.9), (4, 5, 0.1), (5, 6, 0.3)):
        score(sessions, trace, span_id, value)
    # Scores that are not final are never read.
    score(sessions, 3, 4, 0.0, evaluator="correct", state="failed")


def test_preview_selects_newest_first_redacts_and_writes_nothing(
    sessions: sessionmaker[Session],
) -> None:
    seed(sessions)
    with sessions() as s:
        plan = preview(s, spec(filter='service = "support-bot" and score.helpful < 0.5'), ORDERS)
    assert generations(sessions) == 0
    assert (plan.scanned, plan.matched, plan.invalid, plan.already_promoted) == (6, 4, 0, 0)
    assert plan.filter == 'service = "support-bot" and score.helpful < 0.5'
    assert [d.source for d in plan.drafts] == [
        f"trace:{5:032x}/{6:016x}",
        f"trace:{4:032x}/{5:016x}",
        f"trace:{2:032x}/{3:016x}",
        f"trace:{1:032x}/{2:016x}",
    ]
    inputs = [d.case["input"] for d in plan.drafts]
    # The email was redacted when the span was stored; the order ids only now.
    assert inputs[2:] == ["Mail me at [EMAIL] about [ORDER_ID]", "Refund [ORDER_ID] please"]
    sorry = plan.drafts[2]
    assert sorry.case["metadata"]["output"] == "Sorry, I cannot help with [ORDER_ID]."
    assert sorry.redactions == {"ORDER_ID": 2}
    assert plan.redactions == {"ORDER_ID": 3}
    meta = sorry.case["metadata"]
    assert meta["scores"] == {"helpful": 0.0}
    assert (meta["service"], meta["status"], meta["model"]) == (
        "support-bot",
        "error",
        "claude-sonnet-5-5",
    )
    assert meta["started_at"] == datetime.fromtimestamp((NOW_NS + 2) / 1e9, UTC).isoformat()
    assert sorry.case["tags"] == ["production"]
    assert sorry.case["expected"] is None
    assert sorry.id.startswith("trace-")
    assert all(d.status == "pending" for d in plan.drafts)


def test_the_same_question_is_one_draft(sessions: sessionmaker[Session]) -> None:
    seed(sessions)
    with sessions() as s:
        plan = preview(s, spec(filter="input ~ 'parcel'", input_key="question"), Redactor())
    first, second = plan.drafts
    assert first.case["input"] == {"question": "Where is my parcel?"}
    assert (first.status, second.status) == ("pending", "duplicate")
    assert second.id == f"{first.id}~2"
    assert (second.duplicate_of, second.similarity) == (first.id, 1.0)
    assert (plan.pending, plan.duplicates) == (1, 1)


def test_near_duplicates_of_the_dataset_are_marked(sessions: sessionmaker[Session]) -> None:
    seed(sessions)
    with sessions() as s:
        import_dataset(
            s,
            "regressions",
            [Case(id="known", input="How do I reset my password?!")],
        )
        plan = preview(s, spec(filter="score.helpful = 0.3"), Redactor())
    (draft,) = plan.drafts
    assert draft.status == "duplicate"
    assert draft.duplicate_of == "known"
    assert draft.similarity is not None
    assert draft.similarity > 0.8


def test_limits_windows_and_unusable_spans(sessions: sessionmaker[Session]) -> None:
    seed(sessions)
    with sessions() as s:
        plan = preview(s, spec(filter="kind = 'server' or has input"), Redactor())
        assert (plan.scanned, plan.matched, plan.invalid) == (7, 7, 1)
        assert plan.errors == [
            {
                "source": f"trace:{1:032x}/{1:016x}",
                "error": "the span has no input text or input messages",
            }
        ]
        limited = preview(s, spec(limit=2), Redactor())
        assert (limited.scanned, limited.matched, limited.scan_limited) == (2, 2, False)
        scanned = preview(s, spec(scan_limit=3), Redactor())
        assert (scanned.scanned, scanned.matched, scanned.scan_limited) == (3, 3, True)
        exact = preview(s, spec(scan_limit=7), Redactor())
        assert (exact.scanned, exact.scan_limited) == (7, False)
        start = datetime.fromtimestamp(NOW, UTC)
        # The spans start at NOW_NS + 0..6 ns.
        window = preview(s, spec(since=start, until=start + timedelta(microseconds=1)), Redactor())
        assert window.scanned == 7
        before = preview(s, spec(until=start), Redactor())  # until is exclusive
        assert before.scanned == 0
        later = preview(s, spec(since=start + timedelta(microseconds=1)), Redactor())
        assert later.scanned == 0


def test_long_outputs_are_cut_and_oversized_cases_are_unusable(
    sessions: sessionmaker[Session],
) -> None:
    huge = [
        {"name": "gen_ai.assistant.message", "attributes": {"content": f"{i} " + "x" * 60_000}}
        for i in range(20)
    ]
    ingest(
        sessions,
        chat_span(1, 1, question="Tell me everything", answer="y" * 30_000),
        span(2, 2, start_ns=NOW_NS + 1, attributes={"gen_ai.operation.name": "chat"}, events=huge),
    )
    with sessions() as s:
        plan = preview(s, spec(filter="operation = 'chat'"), Redactor())
    (draft,) = plan.drafts
    output = draft.case["metadata"]["output"]
    assert output == "y" * promote_mod.OUTPUT_CHARS + "…[truncated]"
    assert plan.invalid == 1
    assert plan.errors[0]["error"] == "longer than 1048576 bytes as JSON"


def test_pages_with_equal_start_times_are_read_once(
    sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    spans = [
        chat_span(t, s, start_ns=NOW_NS, question=f"question {t}.{s}")
        for t in (1, 2, 3)
        for s in (1, 2, 3, 4)
    ]
    ingest(sessions, *spans)
    monkeypatch.setattr(promote_mod, "PAGE", 5)
    with sessions() as s:
        plan = preview(s, spec(limit=100), Redactor())
    assert plan.scanned == 12
    assert len({d.source for d in plan.drafts}) == 12
    assert [d.source for d in plan.drafts][:2] == [
        f"trace:{3:032x}/{4:016x}",
        f"trace:{3:032x}/{3:016x}",
    ]


def test_input_messages_are_used_when_there_is_no_user_text(
    sessions: sessionmaker[Session],
) -> None:
    events = [{"name": "gen_ai.assistant.message", "attributes": {"content": "Earlier ORD-11111"}}]
    ingest(
        sessions,
        span(9, 9, attributes={"gen_ai.operation.name": "chat"}, events=events),
        span(9, 8, attributes={"gen_ai.operation.name": "chat"}),
    )
    with sessions() as s:
        plan = preview(s, spec(filter="operation = 'chat'"), ORDERS)
    (draft,) = plan.drafts
    assert draft.case["input"] == [{"role": "assistant", "content": "Earlier [ORDER_ID]"}]
    assert "output" not in draft.case["metadata"]
    assert plan.invalid == 1


def agent_span(trace: int, span_id: int, *turns: str, answer: str = "Sorry.") -> dict[str, Any]:
    """An agent invocation whose input messages hold a whole dialogue."""
    messages = []
    for i, turn in enumerate(turns):
        if i:
            messages.append({"role": "assistant", "parts": [{"type": "text", "content": "Which?"}]})
        messages.append({"role": "user", "parts": [{"type": "text", "content": turn}]})
    return chat_span(
        trace,
        span_id,
        start_ns=NOW_NS + trace,
        answer=answer,
        attributes={
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.input.messages": json.dumps(messages),
        },
    )


BOOKING = {
    "goal": "Get a table booked.",
    "max_turns": 6,
    "success": ["confirmation BK-"],
}


def test_agent_traces_become_conversation_cases(sessions: sessionmaker[Session]) -> None:
    ingest(
        sessions,
        agent_span(1, 1, "Book a table for 2", "On 2027-01-09 for ORD-12345"),
        agent_span(2, 2, "Book a table for 2", "On 2027-01-09 for ORD-12345"),
        agent_span(3, 3, "Book a table for 2", "On 2027-01-10 please"),
        agent_span(4, 4, "Is anything free on 2027-01-11?"),
    )
    with sessions() as s:
        plan = preview(s, spec(filter="operation = 'invoke_agent'", conversation=BOOKING), ORDERS)
    by_source = {d.source: d for d in plan.drafts}
    first = by_source[f"trace:{2:032x}/{2:016x}"]
    # The user's messages in order, redacted again; the assistant's are left to the agent.
    assert first.case["input"] == {
        "goal": "Get a table booked.",
        "max_turns": 6,
        "user_turns": ["Book a table for 2", "On 2027-01-09 for [ORDER_ID]"],
        "success": ["confirmation BK-"],
    }
    assert first.redactions == {"ORDER_ID": 1}
    # The same dialogue is one draft; one that differs in a turn is its own case,
    # although its JSON is mostly the same template.
    statuses = sorted(d.status for d in plan.drafts)
    assert statuses == ["duplicate", "pending", "pending", "pending"]
    assert by_source[f"trace:{1:032x}/{1:016x}"].duplicate_of == first.id
    single = by_source[f"trace:{4:032x}/{4:016x}"].case["input"]
    assert single["user_turns"] == ["Is anything free on 2027-01-11?"]
    # Every draft is a valid conversation case.
    for d in plan.drafts:
        Conversation.model_validate(d.case["input"])


def test_conversation_drafts_dedupe_on_turns_against_the_dataset(
    sessions: sessionmaker[Session],
) -> None:
    ingest(sessions, agent_span(1, 1, "Book a table on 2027-01-09 at 21:45!"))
    known = {**BOOKING, "user_turns": ["Book a table on 2027-01-09 at 21:45"]}
    with sessions() as s:
        import_dataset(s, "regressions", [Case(id="known", input=known)])
        plan = preview(s, spec(filter="has input", conversation=BOOKING), Redactor())
    (draft,) = plan.drafts
    assert (draft.status, draft.duplicate_of) == ("duplicate", "known")
    assert draft_text(draft.case["input"], spec(conversation=BOOKING)) == (
        "Book a table on 2027-01-09 at 21:45!"
    )
    # Without a conversation template the text is the input itself.
    assert draft_text("plain", spec()) == "plain"
    assert draft_text({"q": "x"}, spec(input_key="q")) == "x"


def test_conversation_cases_need_user_turns_that_fit(sessions: sessionmaker[Session]) -> None:
    events = [{"name": "gen_ai.assistant.message", "attributes": {"content": "Hello"}}]
    ingest(
        sessions,
        span(9, 9, attributes={"gen_ai.operation.name": "chat"}, events=events),
        agent_span(8, 8, *[f"turn {i}" for i in range(60)]),
        agent_span(7, 7, "Fine"),
    )
    with sessions() as s:
        plan = preview(s, spec(filter="has name", conversation=BOOKING), Redactor())
    assert [d.case["input"]["user_turns"] for d in plan.drafts] == [["Fine"]]
    assert plan.invalid == 2
    errors = sorted(e["error"] for e in plan.errors)
    assert errors[0].startswith("not a conversation case: user_turns:")
    assert errors[1] == "the span has no user messages to replay"


def test_conversation_and_input_key_are_exclusive() -> None:
    with pytest.raises(ValidationError, match="cannot be used together"):
        spec(conversation=BOOKING, input_key="q")
    with pytest.raises(ValidationError):
        spec(conversation={"goal": ""})
    with pytest.raises(ValidationError):
        spec(conversation={"goal": "x", "max_turns": 0})


def test_pushdown_gives_the_same_answer_as_the_full_filter(
    sessions: sessionmaker[Session],
) -> None:
    seed(sessions)
    text = 'service in ["support-bot", "billing"] and status = "unset"'
    with sessions() as s:
        narrowed = preview(s, spec(filter=text, keep_output=False), Redactor())
        rows = list(s.scalars(select(TraceSpan)))
        expected = [r for r in rows if evaluate(parse_filter(text), span_record(r))]
    assert narrowed.scanned == len(expected) == 6  # the agent root span too
    assert {d.source for d in narrowed.drafts} == {
        f"trace:{r.trace_id}/{r.span_id}" for r in expected if r.input_text
    }
    assert all("output" not in d.case["metadata"] for d in narrowed.drafts)


def test_promote_review_and_approve(sessions: sessionmaker[Session]) -> None:
    seed(sessions)
    failing = spec(filter="score.helpful < 0.5", tags=["production", "failing"], split="test")
    with sessions() as s:
        report = promote(s, failing, ORDERS, new_id=lambda: "p" * 32)
    assert report.generation == "p" * 32
    with sessions() as s:
        g = s.get(Generation, report.generation)
        assert g is not None
        assert g.spec["kind"] == g.generator["kind"] == "promotion"
        assert g.generator["filter"] == "score.helpful < 0.5"
        assert g.generator["redaction"] == ORDERS.config.fingerprint()
        assert (g.requested, g.generated, g.duplicates, g.calls) == (4, 4, 0, 0)
        drafts = list_drafts(s, report.generation)
        assert [d.status for d in drafts] == ["pending"] * 4
        reject(s, report.generation, [drafts[0].id], note="not a failure")
        result = approve(s, report.generation)
        assert result.created
        assert result.version == 1
        cases = load_cases(s, get_dataset(s, "regressions"))
    assert len(cases) == 3
    assert {c.split for c in cases} == {"test"}
    assert all(c.tags == ("production", "failing") for c in cases)
    assert {c.metadata["source"] for c in cases} == {d.source for d in drafts[1:]}

    # Running it again adds nothing but the rejected span, which may come back.
    with sessions() as s:
        again = promote(s, failing, ORDERS, new_id=lambda: "q" * 32)
    assert again.plan.already_promoted == 3
    assert [d.source for d in again.plan.drafts] == [drafts[0].source]
    with sessions() as s:
        third = promote(s, failing, ORDERS)
    assert third.generation is None
    assert third.plan.already_promoted == 4
    assert generations(sessions) == 2


def test_approving_everything_rechecks_promotions_against_the_dataset(
    sessions: sessionmaker[Session],
) -> None:
    seed(sessions)
    with sessions() as s:
        report = promote(s, spec(filter="input ~ 'password'"), Redactor())
        assert report.generation is not None
        import_dataset(s, "regressions", [Case(id="known", input="How do I reset my password?")])
        result = approve(s, report.generation)
    assert result.approved == []
    assert list(result.now_duplicates.values()) == ["known"]


def test_nothing_matched_stores_nothing(sessions: sessionmaker[Session]) -> None:
    seed(sessions)
    with sessions() as s:
        report = promote(s, spec(filter="score.helpful > 2"), Redactor())
    assert report.generation is None
    assert (report.plan.matched, report.plan.drafts) == (0, [])
    with sessions() as s:
        assert s.scalar(select(func.count()).select_from(CaseDraft)) == 0


def test_day_bounds_match_the_partitions() -> None:
    moment = datetime(2025, 12, 15, 23, 59, 59, 999_999, tzinfo=UTC)
    assert promote_mod._ns(moment) == 1_765_843_199_999_999_000
    assert day_of(promote_mod._ns(moment)).isoformat() == "2025-12-15"


# --- CLI and API ----------------------------------------------------------------


def test_promote_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    db = f"sqlite:///{tmp_path / 'cli.db'}"
    for var in ("ANTHROPIC_API_KEY", "EVALKIT_DATABASE_URL", "EVALKIT_REDACTION_FILE"):
        monkeypatch.delenv(var, raising=False)
    engine = make_engine(db)
    upgrade(engine)
    seed(make_session_factory(engine))
    engine.dispose()
    redaction = tmp_path / "redaction.toml"
    redaction.write_text(
        "[redaction]\npatterns = [{ name = 'ORDER_ID', pattern = 'ORD-\\d{5}' }]\n"
    )
    monkeypatch.setenv("EVALKIT_REDACTION_FILE", str(redaction))

    def run(*args: str) -> tuple[int, str]:
        out = io.StringIO()
        return main(["--database-url", db, *args], out=out), out.getvalue()

    code, text = run("promote", "regressions", "--filter", "score.helpful <", "--dry-run")
    assert code == 2
    code, text = run(
        "promote", "regressions", "--filter", "score.helpful < 0.5", "--since", "never"
    )
    assert code == 2
    code, text = run("promote", "regressions", "--filter", "score.helpful > 5")
    assert code == 3
    assert "nothing stored" in text

    code, text = run(
        "promote", "regressions", "--filter", "status = 'error'", "--dry-run", "--tag", "sev1"
    )
    assert code == 0
    assert text.splitlines() == [
        'filter: status = "error"',
        "scanned 1 spans; 1 matched, 0 already promoted, 0 unusable",
        "1 drafts for regressions: 1 pending, 0 duplicate",
        "redacted at promotion: 2 ORDER_ID",
        f"[pending] {text.split('[pending] ')[1].split(' ')[0]} from trace:{2:032x}/{3:016x}",
        '    input:    "Mail me at [EMAIL] about [ORDER_ID]"',
        '    output:   "Sorry, I cannot help with [ORDER_ID]."',
        "    scores:   helpful 0",
        "dry run: nothing stored",
    ]

    code, text = run(
        "promote",
        "regressions",
        "--filter",
        "has score.helpful and not service = 'billing'",
        "--since",
        "2025-12-15T00:00:00",
        "--until",
        "1h",
        "--json",
    )
    assert code == 0
    report = json.loads(text)
    generation = report["generation"]
    assert report["plan"]["matched"] == 5
    # The two parcel questions are one case.
    statuses = [d["status"] for d in report["plan"]["drafts"]]
    assert sorted(statuses) == ["duplicate"] + ["pending"] * 4
    code, text = run("drafts", "show", generation)
    assert code == 0
    assert "4 pending, 1 duplicate" in text
    code, text = run("drafts", "approve", generation, "--all")
    assert code == 0
    assert "approved 4 drafts" in text

    code, text = run("promote", "regressions", "--filter", "has input", "--no-output", "--json")
    plan = json.loads(text)["plan"]
    assert (plan["matched"], plan["already_promoted"], plan["invalid"]) == (6, 5, 0)
    (billing,) = plan["drafts"]
    assert billing["case"]["metadata"]["service"] == "billing"
    assert "output" not in billing["case"]["metadata"]

    code, text = run("promote", "agents", "--filter", "has input", "--success", "BK-")
    assert code == 2
    assert "need --goal" in capsys.readouterr().err
    code, text = run(
        "promote",
        "agents",
        "--filter",
        "status = 'error'",
        "--goal",
        "Get help",
        "--persona",
        "Terse",
        "--max-turns",
        "3",
        "--success",
        "refund",
        "--dry-run",
    )
    assert code == 0
    assert '    turns:    ["Mail me at [EMAIL] about [ORDER_ID]"]' in text.splitlines()
    code, text = run(
        "promote", "agents", "--filter", "status = 'error'", "--goal", "Get help", "--json"
    )
    (draft,) = json.loads(text)["plan"]["drafts"]
    assert draft["case"]["input"] == {
        "goal": "Get help",
        "user_turns": ["Mail me at [EMAIL] about [ORDER_ID]"],
    }


@pytest.fixture
async def client(sessions: sessionmaker[Session]) -> AsyncIterator[httpx2.AsyncClient]:
    settings_ = Settings.from_env({"EVALKIT_API_TOKENS": TOKEN, "EVALKIT_MAX_ACTIVE_RUNS": "0"})
    app = create_app(settings_, sessions=sessions, claude=FakeAnthropic().client())
    transport = httpx2.ASGITransport(app=app, raise_app_exceptions=False)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://test") as c,
    ):
        yield c


@pytest.mark.anyio
async def test_promotions_endpoint(
    client: httpx2.AsyncClient, sessions: sessionmaker[Session]
) -> None:
    seed(sessions)
    body = {"dataset": "regressions", "filter": "score.helpful < 0.5"}
    r = await client.post("/v1/promotions", json={**body, "dry_run": True}, headers=AUTH)
    assert r.status_code == 200
    assert r.json()["generation"] is None
    assert r.json()["plan"]["pending"] == 4
    assert generations(sessions) == 0

    r = await client.post("/v1/promotions", json=body, headers=AUTH)
    assert r.status_code == 200
    generation = r.json()["generation"]
    assert r.json()["plan"]["duplicates"] == 0
    r = await client.get(f"/v1/generations/{generation}/drafts", headers=AUTH)
    assert len(r.json()["drafts"]) == 4

    r = await client.post(
        "/v1/promotions", json={**body, "filter": "score.helpful <<"}, headers=AUTH
    )
    assert r.status_code == 400
    assert "position 16" in r.text
    r = await client.post("/v1/promotions", json={**body, "colour": 1}, headers=AUTH)
    assert r.status_code == 400
    r = await client.post("/v1/promotions", json=body)
    assert r.status_code == 401


# --- Fuzzing the filter's semantics ---------------------------------------------
#
# Beyond parsing: random filters are evaluated against random records to check
# the algebra the documentation promises, that SQL narrowing (pushdown) can
# never drop a span the filter selects, and, on a stored database of a few
# thousand spans across several pages, that preview reads exactly the rows
# pushdown allows and selects exactly the rows the filter does.

POOL = {
    "service": ["support-bot", "billing", "search"],
    "status": ["unset", "ok", "error"],
    "name": ["chat", "invoke_agent", "embeddings"],
    "kind": ["client", "internal", "server"],
    "operation": ["chat", "embeddings", "invoke_agent"],
    "provider": ["anthropic", "openai"],
}
pool_fields = st.sampled_from(sorted(POOL))
pool_values = pool_fields.flatmap(lambda k: st.sampled_from(POOL[k]))
json_leaf = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-(2**63), 2**63 - 1),
    st.floats(allow_nan=True, allow_infinity=True),
    st.text(max_size=8),
    st.sampled_from([v for vs in POOL.values() for v in vs]),
)
json_any = st.recursive(
    json_leaf,
    lambda inner: st.one_of(
        st.lists(inner, max_size=3), st.dictionaries(st.text(max_size=4), inner, max_size=3)
    ),
    max_leaves=6,
)


@st.composite
def records(draw: st.DrawFn) -> dict[str, Any]:
    """A span record with column values often from the pool and anything otherwise."""
    record: dict[str, Any] = {}
    for name in promote_mod.FIELDS:
        if name in POOL:
            record[name] = draw(st.one_of(st.sampled_from(POOL[name]), json_any))
        else:
            record[name] = draw(json_any)
    for space in promote_mod.NAMESPACES:
        record[space] = draw(st.one_of(st.none(), st.dictionaries(keys, json_any, max_size=4)))
    return record


pool_comparisons = st.one_of(
    st.tuples(pool_fields.map(lambda k: FieldRef(None, k)), ops("=", "!="), pool_values).map(
        compare
    ),
    st.tuples(
        pool_fields.map(lambda k: FieldRef(None, k)),
        st.lists(pool_values, min_size=1, max_size=3),
        st.booleans(),
    ).map(lambda t: In(t[0], tuple(t[1]), t[2])),
)
mixed_trees = st.recursive(st.one_of(pool_comparisons, comparisons), _trees, max_leaves=10)


@settings(max_examples=500, deadline=None)
@given(mixed_trees, records())
def test_evaluation_is_total_and_pushdown_never_drops_a_match(
    expr: Expr, record: dict[str, Any]
) -> None:
    selected = evaluate(expr, record)
    assert isinstance(selected, bool)
    if selected:
        for column, allowed in pushdown(expr).items():
            assert record[column] in allowed, (str(expr), column, record[column])


@settings(max_examples=300, deadline=None)
@given(fields, literals, st.text(max_size=8), records())
def test_negated_operators_are_exactly_not_of_their_positive_forms(
    field_ref: FieldRef, value: Literal_, text: str, record: dict[str, Any]
) -> None:
    def holds(e: Expr) -> bool:
        return evaluate(e, record)

    assert holds(Compare(field_ref, "!=", value)) == (not holds(Compare(field_ref, "=", value)))
    assert holds(Compare(field_ref, "!~", text)) == (not holds(Compare(field_ref, "~", text)))
    listed = (value, text)
    assert holds(In(field_ref, listed, True)) == (not holds(In(field_ref, listed, False)))
    # "in" is "=" with any listed value, and "= null" is "not has".
    assert holds(In(field_ref, listed, False)) == any(
        holds(Compare(field_ref, "=", v)) for v in listed
    )
    assert holds(Compare(field_ref, "=", None)) == (not holds(Has(field_ref)))


@settings(max_examples=300, deadline=None)
@given(mixed_trees, mixed_trees, records())
def test_boolean_laws_hold_through_the_parser(a: Expr, b: Expr, record: dict[str, Any]) -> None:
    def holds(text: str) -> bool:
        return evaluate(parse_filter(text), record)

    x, y = f"({a})", f"({b})"
    assert holds(f"not ({x} and {y})") == holds(f"not {x} or not {y}")
    assert holds(f"not ({x} or {y})") == holds(f"not {x} and not {y}")
    assert holds(f"not not {x}") == holds(x) == evaluate(a, record)
    assert holds(f"{x} and {y}") == holds(f"{y} and {x}")


_fuzz: dict[str, Any] = {}


def fuzz_database() -> tuple[sessionmaker[Session], list[dict[str, Any]]]:
    """2,400 stored spans over three pages, three to a start time (so pages
    split ties), with online scores on some; built once for every example."""
    if not _fuzz:
        import atexit
        import shutil
        import tempfile

        directory = Path(tempfile.mkdtemp(prefix="evalkit-promote-"))
        engine = make_engine(f"sqlite:///{directory / 'fuzz.db'}")
        upgrade(engine)

        def remove() -> None:
            engine.dispose()
            shutil.rmtree(directory, ignore_errors=True)

        atexit.register(remove)
        sessions = make_session_factory(engine)
        by_service: dict[str, list[dict[str, Any]]] = {s: [] for s in POOL["service"]}
        for i in range(2400):
            service = POOL["service"][i % 3]
            attributes = {
                "gen_ai.operation.name": POOL["operation"][(i // 3) % 3],
                "gen_ai.provider.name": POOL["provider"][(i // 7) % 2],
                "tier": ["gold", "free"][(i // 5) % 2],
            }
            by_service[service].append(
                chat_span(
                    i // 3 + 1,
                    i + 1,
                    name=POOL["name"][(i // 11) % 3],
                    kind=[3, 1, 2][(i // 13) % 3],
                    status=(i // 17) % 3,
                    start_ns=NOW_NS + i // 3,
                    question=f"question {i % 50}",
                    attributes=attributes,
                )
            )
        for service, spans in by_service.items():
            ingest(sessions, *spans, service=service)
        with sessions() as s:
            rows = list(s.scalars(select(TraceSpan)))
            for n, row in enumerate(rows):
                if n % 4 == 0:
                    s.add(
                        OnlineScore(
                            evaluator="helpful",
                            day=row.day,
                            trace_id=row.trace_id,
                            span_id=row.span_id,
                            state="scored" if n % 8 else "failed",
                            enqueued_at=datetime.now(UTC),
                            value=(n % 10) / 10,
                        )
                    )
            s.commit()
            scores = {
                (r.trace_id, r.span_id): {r.evaluator: float(r.value)}
                for r in s.scalars(select(OnlineScore).where(OnlineScore.state == "scored"))
                if r.value is not None
            }
            records_ = [span_record(r, scores.get((r.trace_id, r.span_id))) for r in rows]
        _fuzz["db"] = (sessions, records_)
    db: tuple[sessionmaker[Session], list[dict[str, Any]]] = _fuzz["db"]
    return db


stored_leaves = st.one_of(
    pool_comparisons,
    st.tuples(st.sampled_from(["gold", "free", "platinum"]), ops("=", "!=")).map(
        lambda t: Compare(FieldRef("attr", "tier"), t[1], t[0])
    ),
    st.tuples(ops("<", ">=", "<="), st.sampled_from([0.0, 0.3, 0.5, 0.9])).map(
        lambda t: Compare(FieldRef("score", "helpful"), t[0], t[1])
    ),
    st.just(Has(FieldRef("score", "helpful"))),
    st.tuples(ops("~", "^=", "!~"), st.sampled_from(["question 1", "QUESTION 4", "x"])).map(
        lambda t: Compare(FieldRef(None, "input"), t[0], t[1])
    ),
)
stored_trees = st.recursive(stored_leaves, _trees, max_leaves=6)


@settings(max_examples=40, deadline=None)
@given(
    st.one_of(
        stored_trees,
        st.lists(pool_comparisons, min_size=1, max_size=3).map(
            lambda items: items[0] if len(items) == 1 else And(tuple(items))
        ),
    )
)
def test_preview_reads_what_pushdown_allows_and_selects_what_the_filter_does(
    expr: Expr,
) -> None:
    sessions, all_records = fuzz_database()
    narrowed = pushdown(expr)
    readable = [r for r in all_records if all(r[c] in v for c, v in narrowed.items())]
    selected = [r for r in all_records if evaluate(expr, r)]
    with sessions() as s:
        plan = preview(
            s,
            spec(filter=str(expr), limit=promote_mod.MAX_LIMIT, keep_output=False),
            Redactor(),
        )
    assert (plan.scanned, plan.matched) == (len(readable), len(selected))
    assert not plan.scan_limited
