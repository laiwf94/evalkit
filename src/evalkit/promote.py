"""Promoting production traces into dataset drafts.

A promotion reads stored spans (``evalkit.traces``), keeps the ones a filter
selects, and turns each into a draft case for a dataset, where it waits for
review exactly like a generated case (``evalkit.generate``): ``evalkit drafts
approve`` adds it to a new dataset version and ``reject`` drops it. That is
how a failure seen in production becomes a regression case.

**The filter language** is small and parsed by hand, by recursive descent,
so a filter typed on the command line or sent to the API can never run code
or reach SQL as text::

    service = "support-bot" and score.helpful < 0.5
    status = "error" or output ~ "sorry" and not model ^= "claude-haiku"
    attr["http.route"] in ["/chat", "/ask"] and has score.correct

Grammar (``not`` binds tighter than ``and``, which binds tighter than ``or``)::

    expr       := and_expr ("or" and_expr)*
    and_expr   := unary ("and" unary)*
    unary      := "not" unary | "(" expr ")" | "has" field | comparison
    comparison := field OP literal | field ["not"] "in" "[" literal ("," literal)* "]"
    field      := NAME ("." NAME)* | NAME "[" STRING "]"
    OP         := "=" | "!=" | "<" | "<=" | ">" | ">=" | "~" | "!~" | "^="
    literal    := STRING | NUMBER | "true" | "false" | "null"

Fields are the span's columns (``FIELDS``), ``attr.KEY`` and ``resource.KEY``
(or ``attr["KEY"]`` for keys that are not names), and ``score.EVALUATOR``,
the value an online evaluator (``evalkit.online``) gave the span. ``~`` is a
case-insensitive substring match and ``^=`` a prefix match. A comparison of
a missing value is false, ``= null`` tests that a value is missing, and the
negated operators (``!=``, ``!~``, ``not in``) are exactly ``not`` of their
positive forms. On a list (``finish_reasons``, an array attribute) a positive
operator holds when any element satisfies it. Numbers compare with numbers
and strings with strings; ``true`` never equals ``1``.

**Selection** walks spans newest first, inside ``since``/``until`` (which
prune day partitions on PostgreSQL), in pages: equality tests on columns that
sit at the top level of the filter (``service = "x" and ...``) become SQL
conditions, and the full filter then runs on each row of the page with its
online scores attached. ``scan_limit`` bounds the spans read and ``limit``
the drafts made, so a broad filter is cheap to try.

**Redaction runs again.** Spans were redacted when they were stored, but
datasets live longer and travel further than traces, and the operator's
patterns may have grown since: every string a draft carries goes through the
current ``Redactor``, and the preview shows the text exactly as it would be
stored, with counts of what was replaced.

**Dedupe.** A draft's id comes from a hash of its input, so the same question
asked in a thousand traces is one draft (the rest are marked duplicates of
it), and near-duplicates of cases already in the target dataset are marked
with MinHash like generated drafts. A span that is already a pending or
approved draft of an earlier promotion into the same dataset is skipped, so
running the same promotion twice adds nothing.

**Agent conversations.** With ``conversation`` set, a draft's input is a
conversation case (``evalkit.datasets.Conversation``) instead of text: the
user's messages in the span's input become ``user_turns`` for the scripted
simulator, and the goal, persona, turn limit and success phrases come from
the spec. A failing agent trace then replays against an agent target with
nothing to rewrite by hand. Dedupe compares the user turns, not the JSON
around them, which is the same for every draft.

``preview`` writes nothing; ``promote`` stores the plan as a generation of
kind ``promotion``.
"""

from __future__ import annotations

import math
import re
import uuid
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from sqlalchemy import ColumnElement, and_, or_, select, tuple_
from sqlalchemy.orm import Session

from evalkit.datasets import (
    MAX_LINE_BYTES,
    MAX_TAGS,
    MAX_TURNS,
    NAME_PATTERN,
    Case,
    Conversation,
    Label,
    canonical_json,
    get_dataset,
    load_cases,
    sha256_hex,
)
from evalkit.db.models import CaseDraft, Generation, OnlineScore, TraceSpan
from evalkit.dedupe import Deduper
from evalkit.errors import InvalidInputError, NotFoundError
from evalkit.generate import MAX_ERRORS_KEPT, DedupeSpec, DraftCase, unique_ids
from evalkit.generate import input_text as case_text
from evalkit.redaction import Redactor
from evalkit.traces import day_of

MAX_FILTER_CHARS = 4096
MAX_DEPTH = 32  # nested parentheses and "not"
MAX_LIST = 256
MAX_LIMIT = 10_000
MAX_SCAN = 1_000_000
PAGE = 1_000
OUTPUT_CHARS = 20_000  # the observed output kept in a draft's metadata

# Span columns a filter can name, and the row attribute each reads.
FIELDS: dict[str, str] = {
    "trace_id": "trace_id",
    "span_id": "span_id",
    "parent_span_id": "parent_span_id",
    "service": "service",
    "name": "name",
    "kind": "kind",
    "status": "status",
    "status_message": "status_message",
    "operation": "operation",
    "provider": "provider",
    "request_model": "request_model",
    "response_model": "response_model",
    "model": "",  # the response model, else the request model
    "input": "input_text",
    "output": "output_text",
    "input_tokens": "input_tokens",
    "output_tokens": "output_tokens",
    "duration_ms": "",  # (end - start) in milliseconds
    "finish_reasons": "finish_reasons",
}
NAMESPACES = ("attr", "resource", "score")
# Columns an equality at the top level of a filter can narrow in SQL.
_PUSHDOWN = ("trace_id", "service", "name", "kind", "status", "operation", "provider")

Op = Literal["=", "!=", "<", "<=", ">", ">=", "~", "!~", "^="]
Literal_ = str | int | float | bool | None
_NEGATED: dict[str, str] = {"!=": "=", "!~": "~"}


class FilterError(InvalidInputError):
    """A filter that does not parse. ``position`` counts characters from 0."""

    def __init__(self, what: str, position: int) -> None:
        super().__init__(f"filter: {what} at position {position + 1}")
        self.position = position


# Syntax tree -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FieldRef:
    namespace: str | None  # None for a span column, else one of NAMESPACES
    key: str

    def __str__(self) -> str:
        if self.namespace is None:
            return self.key
        if _DOTTED.match(self.key):
            return f"{self.namespace}.{self.key}"
        return f"{self.namespace}[{_quote(self.key)}]"


@dataclass(frozen=True, slots=True)
class Compare:
    field: FieldRef
    op: Op
    value: Literal_

    def __str__(self) -> str:
        return f"{self.field} {self.op} {_literal(self.value)}"


@dataclass(frozen=True, slots=True)
class In:
    field: FieldRef
    values: tuple[Literal_, ...]
    negated: bool = False

    def __str__(self) -> str:
        values = ", ".join(_literal(v) for v in self.values)
        return f"{self.field} {'not in' if self.negated else 'in'} [{values}]"


@dataclass(frozen=True, slots=True)
class Has:
    field: FieldRef

    def __str__(self) -> str:
        return f"has {self.field}"


@dataclass(frozen=True, slots=True)
class Not:
    item: Expr

    def __str__(self) -> str:
        return f"not {_wrapped(self.item, (Or, And))}"


@dataclass(frozen=True, slots=True)
class And:
    items: tuple[Expr, ...]

    def __str__(self) -> str:
        return " and ".join(_wrapped(i, (Or,)) for i in self.items)


@dataclass(frozen=True, slots=True)
class Or:
    items: tuple[Expr, ...]

    def __str__(self) -> str:
        return " or ".join(str(i) for i in self.items)


Expr = Compare | In | Has | Not | And | Or


def _wrapped(expr: Expr, kinds: tuple[type, ...]) -> str:
    return f"({expr})" if isinstance(expr, kinds) else str(expr)


_DOTTED = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*(?:\.[A-Za-z_][A-Za-z0-9_-]*)*$")


def _quote(text: str) -> str:
    body = text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t")
    return f'"{body}"'


def _literal(value: Literal_) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return _quote(value)
    return repr(value)


# Tokens ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Token:
    kind: Literal["name", "string", "number", "op", "punct", "end"]
    text: str
    value: Any
    position: int


_KEYWORDS = frozenset(("and", "or", "not", "in", "has", "true", "false", "null"))
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")
_NUMBER = re.compile(r"-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_OPS = ("<=", ">=", "!=", "!~", "^=", "==", "=", "<", ">", "~")
_ESCAPES = {"\\": "\\", '"': '"', "'": "'", "n": "\n", "t": "\t"}


def tokenize(text: str) -> list[Token]:
    if len(text) > MAX_FILTER_CHARS:
        raise FilterError(f"longer than {MAX_FILTER_CHARS} characters", MAX_FILTER_CHARS)
    tokens: list[Token] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if ch in "([]),.":
            tokens.append(Token("punct", ch, ch, i))
            i += 1
            continue
        if ch in "\"'":
            value, end = _string(text, i)
            tokens.append(Token("string", text[i:end], value, i))
            i = end
            continue
        number = _NUMBER.match(text, i)
        if number and (ch.isdigit() or ch == "-"):
            raw = number.group(0)
            parsed: int | float = float(raw) if any(c in raw for c in ".eE") else int(raw)
            if isinstance(parsed, float) and not math.isfinite(parsed):
                raise FilterError("number out of range", i)
            tokens.append(Token("number", raw, parsed, i))
            i = number.end()
            continue
        name = _NAME.match(text, i)
        if name:
            tokens.append(Token("name", name.group(0), name.group(0), i))
            i = name.end()
            continue
        op = next((o for o in _OPS if text.startswith(o, i)), None)
        if op is not None:
            tokens.append(Token("op", op, "=" if op == "==" else op, i))
            i += len(op)
            continue
        raise FilterError(f"unexpected character {ch!r}", i)
    tokens.append(Token("end", "", None, len(text)))
    return tokens


def _string(text: str, start: int) -> tuple[str, int]:
    quote = text[start]
    out: list[str] = []
    i = start + 1
    while i < len(text):
        ch = text[i]
        if ch == quote:
            return "".join(out), i + 1
        if ch == "\\":
            if i + 1 >= len(text) or text[i + 1] not in _ESCAPES:
                raise FilterError("unknown escape in string", i)
            out.append(_ESCAPES[text[i + 1]])
            i += 2
            continue
        out.append(ch)
        i += 1
    raise FilterError("string is not closed", start)


# Parser ----------------------------------------------------------------------


class _Parser:
    def __init__(self, text: str) -> None:
        self.tokens = tokenize(text)
        self.i = 0
        self.depth = 0

    @property
    def tok(self) -> Token:
        return self.tokens[self.i]

    def _at_end(self) -> bool:
        return self.tokens[self.i].kind == "end"

    def _take(self) -> Token:
        tok = self.tokens[self.i]
        self.i += 1
        return tok

    def _keyword(self, word: str) -> bool:
        if self.tok.kind == "name" and self.tok.text == word:
            self.i += 1
            return True
        return False

    def _punct(self, ch: str) -> bool:
        if self.tok.kind == "punct" and self.tok.text == ch:
            self.i += 1
            return True
        return False

    def _expect(self, ch: str) -> None:
        if not self._punct(ch):
            raise FilterError(f"expected {ch!r}, found {self._shown()}", self.tok.position)

    def _shown(self) -> str:
        return "the end" if self.tok.kind == "end" else repr(self.tok.text)

    def parse(self) -> Expr:
        if self._at_end():
            raise FilterError("empty filter", 0)
        expr = self.expr()
        if not self._at_end():
            raise FilterError(f"unexpected {self._shown()}", self.tok.position)
        return expr

    def expr(self) -> Expr:
        items = [self.and_expr()]
        while self._keyword("or"):
            items.append(self.and_expr())
        return items[0] if len(items) == 1 else Or(tuple(items))

    def and_expr(self) -> Expr:
        items = [self.unary()]
        while self._keyword("and"):
            items.append(self.unary())
        return items[0] if len(items) == 1 else And(tuple(items))

    def unary(self) -> Expr:
        start = self.tok.position
        if self.depth >= MAX_DEPTH:
            raise FilterError(f"nested deeper than {MAX_DEPTH}", start)
        if self._keyword("not"):
            self.depth += 1
            item = self.unary()
            self.depth -= 1
            return Not(item)
        if self._punct("("):
            self.depth += 1
            inner = self.expr()
            self.depth -= 1
            self._expect(")")
            return inner
        if self._keyword("has"):
            return Has(self.field())
        return self.comparison()

    def field(self) -> FieldRef:
        tok = self.tok
        if tok.kind != "name" or tok.text in _KEYWORDS:
            raise FilterError(f"expected a field, found {self._shown()}", tok.position)
        self.i += 1
        head = tok.text
        if head in NAMESPACES:
            if self._punct("["):
                key_tok = self._take()
                if key_tok.kind != "string" or not key_tok.value:
                    raise FilterError(f"{head}[...] takes a non-empty string", key_tok.position)
                self._expect("]")
                return FieldRef(head, str(key_tok.value))
            if not self._punct("."):
                raise FilterError(f'{head} needs a key: {head}.KEY or {head}["KEY"]', tok.position)
            parts = [self._name_part()]
            while self._punct("."):
                parts.append(self._name_part())
            return FieldRef(head, ".".join(parts))
        if head not in FIELDS:
            raise FilterError(f"unknown field {head!r}", tok.position)
        return FieldRef(None, head)

    def _name_part(self) -> str:
        tok = self._take()
        if tok.kind != "name":
            raise FilterError("expected a key after '.'", tok.position)
        return tok.text

    def comparison(self) -> Expr:
        ref = self.field()
        tok = self.tok
        if self._keyword("not"):
            if not self._keyword("in"):
                raise FilterError("expected 'in' after 'not'", self.tok.position)
            return In(ref, self._list(), negated=True)
        if self._keyword("in"):
            return In(ref, self._list())
        if tok.kind != "op":
            raise FilterError(
                f"expected an operator after {ref}, found {self._shown()}", tok.position
            )
        self.i += 1
        op: Op = tok.value
        value = self.literal()
        if op in ("<", "<=", ">", ">=") and (value is None or isinstance(value, bool)):
            raise FilterError(f"{op} compares numbers or strings", tok.position)
        if op in ("~", "!~", "^=") and not isinstance(value, str):
            raise FilterError(f"{op} takes a string", tok.position)
        return Compare(ref, op, value)

    def _list(self) -> tuple[Literal_, ...]:
        start = self.tok.position
        self._expect("[")
        values = [self.literal()]
        while self._punct(","):
            values.append(self.literal())
            if len(values) > MAX_LIST:
                raise FilterError(f"more than {MAX_LIST} values in a list", start)
        self._expect("]")
        return tuple(values)

    def literal(self) -> Literal_:
        tok = self._take()
        if tok.kind in ("string", "number"):
            value: Literal_ = tok.value
            return value
        if tok.kind == "name" and tok.text in ("true", "false", "null"):
            return {"true": True, "false": False, "null": None}[tok.text]
        self.i -= 1
        raise FilterError(f"expected a value, found {self._shown()}", tok.position)


def parse_filter(text: str) -> Expr:
    """The syntax tree of a filter, or ``FilterError`` saying where it went wrong.
    ``str()`` of the tree is the filter in canonical form, which parses back to
    the same tree."""
    return _Parser(text).parse()


# Evaluation ------------------------------------------------------------------

_MISSING = object()


def lookup(record: Mapping[str, Any], ref: FieldRef) -> Any:
    """A field's value in a span record (``span_record``); None when missing."""
    if ref.namespace is None:
        return record.get(ref.key)
    space = record.get(ref.namespace) or {}
    return space.get(ref.key)


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _equal(have: Any, want: Literal_) -> bool:
    if want is None:
        return have is None
    if isinstance(want, bool) or isinstance(have, bool):
        return type(have) is type(want) and have == want
    if _number(want):
        return _number(have) and have == want
    return isinstance(have, str) and have == want


def _holds(op: str, have: Any, want: Literal_) -> bool:
    """A positive operator on one (non-list) value."""
    if op == "=":
        return _equal(have, want)
    if have is None:
        return False
    if op == "~":
        return isinstance(have, str) and str(want).casefold() in have.casefold()
    if op == "^=":
        return isinstance(have, str) and have.startswith(str(want))
    if _number(want) and _number(have):
        pass
    elif not (isinstance(want, str) and isinstance(have, str)):
        return False
    if op == "<":
        return bool(have < want)
    if op == "<=":
        return bool(have <= want)
    if op == ">":
        return bool(have > want)
    return bool(have >= want)


def _any(op: str, have: Any, want: Literal_) -> bool:
    if isinstance(have, list) and want is not None:
        return any(_holds(op, item, want) for item in have)
    return _holds(op, have, want)


def evaluate(expr: Expr, record: Mapping[str, Any]) -> bool:
    """Whether a span record satisfies the filter."""
    if isinstance(expr, Compare):
        have = lookup(record, expr.field)
        if expr.op in _NEGATED:
            return not _any(_NEGATED[expr.op], have, expr.value)
        return _any(expr.op, have, expr.value)
    if isinstance(expr, In):
        have = lookup(record, expr.field)
        found = any(_any("=", have, v) for v in expr.values)
        return found != expr.negated
    if isinstance(expr, Has):
        return lookup(record, expr.field) is not None
    if isinstance(expr, Not):
        return not evaluate(expr.item, record)
    if isinstance(expr, And):
        return all(evaluate(i, record) for i in expr.items)
    return any(evaluate(i, record) for i in expr.items)


def walk(expr: Expr) -> Iterator[Expr]:
    yield expr
    if isinstance(expr, Not):
        yield from walk(expr.item)
    elif isinstance(expr, And | Or):
        for item in expr.items:
            yield from walk(item)


def score_names(expr: Expr) -> set[str]:
    """The online evaluators whose scores the filter reads."""
    return {
        node.field.key
        for node in walk(expr)
        if isinstance(node, Compare | In | Has) and node.field.namespace == "score"
    }


def pushdown(expr: Expr) -> dict[str, tuple[str, ...]]:
    """Column values every selected span must have: the string equalities and
    ``in`` lists at the top level of the filter, for SQL to narrow on. The
    filter itself still runs on every row, so this only saves reading."""
    conjuncts = expr.items if isinstance(expr, And) else (expr,)
    out: dict[str, tuple[str, ...]] = {}
    for node in conjuncts:
        if not (
            isinstance(node, Compare | In)
            and node.field.namespace is None
            and node.field.key in _PUSHDOWN
        ):
            continue
        if isinstance(node, Compare) and node.op == "=" and isinstance(node.value, str):
            values: tuple[str, ...] = (node.value,)
        elif (
            isinstance(node, In)
            and not node.negated
            and all(isinstance(v, str) for v in node.values)
        ):
            values = tuple(str(v) for v in node.values)
        else:
            continue
        column = FIELDS[node.field.key]
        kept = set(out.get(column, values)) & set(values)
        out[column] = tuple(sorted(kept))
    return out


def span_record(span: TraceSpan, scores: Mapping[str, float] | None = None) -> dict[str, Any]:
    """What a filter sees of one stored span."""
    record: dict[str, Any] = {name: getattr(span, col) for name, col in FIELDS.items() if col}
    record["model"] = span.response_model or span.request_model
    record["duration_ms"] = (span.end_ns - span.start_ns) / 1e6
    record["attr"] = span.attributes or {}
    record["resource"] = span.resource or {}
    record["score"] = dict(scores or {})
    return record


# Promotion -------------------------------------------------------------------


_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


class ConversationTemplate(BaseModel):
    """What a promoted agent trace needs besides the user's messages to be a
    conversation case: the simulated user's goal and persona, the turn limit
    and the phrases that mean the goal is met."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    goal: str = Field(min_length=1, max_length=10_000)
    persona: str = Field(default="", max_length=10_000)
    max_turns: int = Field(default=10, ge=1, le=MAX_TURNS)
    success: tuple[Annotated[str, Field(min_length=1, max_length=1000)], ...] = Field(
        default=(), max_length=32
    )


class PromoteSpec(BaseModel):
    """What to promote and where: the body of ``POST /v1/promotions`` and the
    options of ``evalkit promote``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset: str = Field(pattern=NAME_PATTERN.pattern)
    filter: str = Field(min_length=1, max_length=MAX_FILTER_CHARS)
    since: datetime | None = None
    until: datetime | None = None
    limit: int = Field(default=200, ge=1, le=MAX_LIMIT)  # drafts made at most
    scan_limit: int = Field(default=100_000, ge=1, le=MAX_SCAN)  # spans read at most
    tags: tuple[Label, ...] = Field(default=("production",), max_length=MAX_TAGS)
    split: Label | None = None
    id_prefix: str = Field(default="trace", pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")
    # The input text becomes {input_key: text} instead of a bare string.
    input_key: str | None = Field(default=None, min_length=1, max_length=64)
    # Make each input a conversation case from the span's user messages.
    conversation: ConversationTemplate | None = None
    # Keep the output the span produced in the draft's metadata, for the reviewer.
    keep_output: bool = True
    dedupe: DedupeSpec = DedupeSpec()

    @field_validator("filter")
    @classmethod
    def _parses(cls, value: str) -> str:
        try:
            parse_filter(value)
        except FilterError as exc:
            raise ValueError(exc.message) from None
        return value

    @field_validator("since", "until")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value

    @field_validator("tags")
    @classmethod
    def _unique(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            raise ValueError("tags must be unique")
        return value

    @model_validator(mode="after")
    def _window(self) -> PromoteSpec:
        if self.since is not None and self.until is not None and self.until <= self.since:
            raise ValueError("until must be after since")
        if self.conversation is not None and self.input_key is not None:
            raise ValueError("input_key and conversation cannot be used together")
        return self

    def expr(self) -> Expr:
        return parse_filter(self.filter)


@dataclass
class PreviewDraft:
    """One draft as it would be stored, after redaction."""

    id: str
    source: str
    status: str
    case: dict[str, Any]
    duplicate_of: str | None = None
    similarity: float | None = None
    redactions: dict[str, int] = field(default_factory=dict)


@dataclass
class PromotionPlan:
    dataset: str
    filter: str  # canonical form
    scanned: int  # spans read
    matched: int  # spans the filter selected
    already_promoted: int  # selected, but already a draft of an earlier promotion
    scan_limited: bool  # stopped at scan_limit with spans left unread
    drafts: list[PreviewDraft]
    invalid: int
    errors: list[dict[str, str]]
    redactions: dict[str, int]  # replaced at promotion, over every draft

    @property
    def pending(self) -> int:
        return sum(d.status == "pending" for d in self.drafts)

    @property
    def duplicates(self) -> int:
        return sum(d.status == "duplicate" for d in self.drafts)


@dataclass
class PromotionReport:
    generation: str | None  # None when nothing was stored
    plan: PromotionPlan


def _ns(moment: datetime) -> int:
    return (moment - _EPOCH) // timedelta(microseconds=1) * 1000


def _window(since: datetime | None, until: datetime | None) -> list[ColumnElement[bool]]:
    where: list[ColumnElement[bool]] = []
    if since is not None:
        start = _ns(since)
        where += [TraceSpan.day >= day_of(start), TraceSpan.start_ns >= start]
    if until is not None:
        end = _ns(until)
        where += [TraceSpan.day <= day_of(end), TraceSpan.start_ns < end]
    return where


def scan(
    session: Session, spec: PromoteSpec, expr: Expr
) -> Generator[tuple[TraceSpan, dict[str, float]]]:
    """Stored spans, newest first, with the online scores the filter reads,
    narrowed in SQL by the window and the filter's top-level equalities."""
    return scan_spans(session, expr, since=spec.since, until=spec.until)


def scan_spans(
    session: Session,
    expr: Expr,
    *,
    since: datetime | None = None,
    until: datetime | None = None,
) -> Generator[tuple[TraceSpan, dict[str, float]]]:
    """:func:`scan` for a window given directly: what the console's span
    search reads, without a promotion spec."""
    where = _window(since, until)
    for column, values in pushdown(expr).items():
        where.append(getattr(TraceSpan, column).in_(values))
    names = sorted(score_names(expr))
    order = (TraceSpan.start_ns.desc(), TraceSpan.trace_id.desc(), TraceSpan.span_id.desc())
    after: tuple[int, str, str] | None = None
    while True:
        query = select(TraceSpan).where(*where)
        if after is not None:
            start, trace, span = after
            query = query.where(
                or_(
                    TraceSpan.start_ns < start,
                    and_(
                        TraceSpan.start_ns == start,
                        tuple_(TraceSpan.trace_id, TraceSpan.span_id) < tuple_(trace, span),
                    ),
                )
            )
        page = list(session.scalars(query.order_by(*order).limit(PAGE)))
        if not page:
            return
        scores = span_scores(session, names, page) if names else {}
        for row in page:
            yield row, scores.get((row.trace_id, row.span_id), {})
        last = page[-1]
        after = (last.start_ns, last.trace_id, last.span_id)
        if len(page) < PAGE:
            return


def span_scores(
    session: Session, names: Sequence[str] | None, page: Sequence[TraceSpan]
) -> dict[tuple[str, str], dict[str, float]]:
    """Final online scores of the spans in ``page``: of the evaluators in
    ``names``, or of every evaluator when ``names`` is None."""
    out: dict[tuple[str, str], dict[str, float]] = {}
    traces = sorted({row.trace_id for row in page})
    for i in range(0, len(traces), PAGE):
        query = select(
            OnlineScore.trace_id, OnlineScore.span_id, OnlineScore.evaluator, OnlineScore.value
        ).where(OnlineScore.trace_id.in_(traces[i : i + PAGE]), OnlineScore.state == "scored")
        if names is not None:
            query = query.where(OnlineScore.evaluator.in_(names))
        for trace, span, evaluator, value in session.execute(query):
            if value is not None:
                out.setdefault((trace, span), {})[evaluator] = float(value)
    return out


def source_of(span: TraceSpan) -> str:
    return f"trace:{span.trace_id}/{span.span_id}"


def _promoted(session: Session, dataset: str, sources: Sequence[str]) -> set[str]:
    """Which of ``sources`` are pending, duplicate or approved drafts of earlier
    promotions into ``dataset``."""
    if not sources:
        return set()
    return set(
        session.scalars(
            select(CaseDraft.source)
            .join(Generation, Generation.id == CaseDraft.generation_id)
            .where(
                Generation.dataset == dataset,
                CaseDraft.source.in_(sources),
                CaseDraft.status != "rejected",
            )
        )
    )


class _Redacting:
    """The current redactor over every string of a draft, counting replacements."""

    def __init__(self, redactor: Redactor) -> None:
        self.redactor = redactor
        self.counts: dict[str, int] = {}

    def text(self, value: str) -> str:
        result = self.redactor.redact(value)
        for label, n in result.counts.items():
            self.counts[label] = self.counts.get(label, 0) + n
        return result.text


def build_draft(
    spec: PromoteSpec, span: TraceSpan, scores: Mapping[str, float], redactor: Redactor
) -> PreviewDraft:
    """The draft for one selected span. Raises ValueError when it cannot be one."""
    red = _Redacting(redactor)
    messages = span.messages.get("input") if isinstance(span.messages, dict) else None
    value: Any
    if spec.conversation is not None:
        value = _conversation(spec.conversation, span, messages, red)
    elif span.input_text:
        text = red.text(span.input_text)
        value = text if spec.input_key is None else {spec.input_key: text}
    elif messages:
        # Stored messages are always {"role", "content"} (evalkit.otlp).
        value = [{"role": m["role"], "content": red.text(m["content"])} for m in messages]
    else:
        raise ValueError("the span has no input text or input messages")
    metadata: dict[str, Any] = {
        "source": source_of(span),
        "trace_id": span.trace_id,
        "span_id": span.span_id,
        "service": span.service,
        "name": red.text(span.name),
        "status": span.status,
        "started_at": datetime.fromtimestamp(span.start_ns / 1e9, UTC).isoformat(),
    }
    model = span.response_model or span.request_model
    if model:
        metadata["model"] = model
    if scores:
        metadata["scores"] = dict(sorted(scores.items()))
    if spec.keep_output and span.output_text:
        output = red.text(span.output_text)
        if len(output) > OUTPUT_CHARS:
            output = output[:OUTPUT_CHARS] + "…[truncated]"
        metadata["output"] = output
    case_id = f"{spec.id_prefix}-{sha256_hex(canonical_json(value))[:12]}"
    case = Case(id=case_id, input=value, tags=spec.tags, split=spec.split, metadata=metadata)
    if len(case.canonical().encode()) > MAX_LINE_BYTES:
        raise ValueError(f"longer than {MAX_LINE_BYTES} bytes as JSON")
    return PreviewDraft(
        case.id,
        source_of(span),
        "pending",
        case.model_dump(mode="json"),
        redactions=red.counts,
    )


def _conversation(
    template: ConversationTemplate, span: TraceSpan, messages: Any, red: _Redacting
) -> dict[str, Any]:
    """A conversation case whose user says what the span's user said, in order."""
    turns = [m["content"] for m in messages or () if m["role"] == "user" and m["content"]]
    if not turns and span.input_text:
        turns = [span.input_text]
    if not turns:
        raise ValueError("the span has no user messages to replay")
    try:
        conversation = Conversation(
            goal=template.goal,
            persona=template.persona,
            max_turns=template.max_turns,
            user_turns=tuple(red.text(t) for t in turns),
            success=template.success,
        )
    except ValidationError as exc:
        problem = exc.errors()[0]
        where = ".".join(str(part) for part in problem["loc"])
        raise ValueError(f"not a conversation case: {where}: {problem['msg']}") from None
    return conversation.model_dump(mode="json", exclude_defaults=True)


def draft_text(value: Any, spec: PromoteSpec) -> str:
    """What dedupe compares for one input: the user turns of a conversation,
    else the input text."""
    if spec.conversation is not None and isinstance(value, dict):
        turns = value.get("user_turns")
        if isinstance(turns, list) and all(isinstance(t, str) for t in turns):
            return "\n".join(turns)
    return case_text(value, spec.input_key)


def preview(session: Session, spec: PromoteSpec, redactor: Redactor) -> PromotionPlan:
    """The drafts a promotion would make, redacted and deduplicated, without
    writing anything."""
    expr = spec.expr()
    plan = PromotionPlan(
        dataset=spec.dataset,
        filter=str(expr),
        scanned=0,
        matched=0,
        already_promoted=0,
        scan_limited=False,
        drafts=[],
        invalid=0,
        errors=[],
        redactions={},
    )
    selected: list[tuple[TraceSpan, dict[str, float]]] = []
    stream = scan(session, spec, expr)
    for span, scores in stream:
        if plan.scanned >= spec.scan_limit:
            plan.scan_limited = True
            break
        plan.scanned += 1
        if evaluate(expr, span_record(span, scores)):
            plan.matched += 1
            selected.append((span, scores))
            if len(selected) >= spec.limit:
                break
    stream.close()
    done = _promoted(session, spec.dataset, [source_of(s) for s, _ in selected])
    # A reviewer sees every evaluator's score, not only those the filter read.
    every = span_scores(session, None, [s for s, _ in selected])
    for span, _ in selected:
        scores = every.get((span.trace_id, span.span_id), {})
        if source_of(span) in done:
            plan.already_promoted += 1
            continue
        try:
            draft = build_draft(spec, span, scores, redactor)
        except ValueError as exc:
            plan.invalid += 1
            if len(plan.errors) < MAX_ERRORS_KEPT:
                plan.errors.append({"source": source_of(span), "error": str(exc)})
            continue
        plan.drafts.append(draft)
        for label, n in draft.redactions.items():
            plan.redactions[label] = plan.redactions.get(label, 0) + n
    _dedupe(session, spec, plan)
    return plan


def _dedupe(session: Session, spec: PromoteSpec, plan: PromotionPlan) -> None:
    """Same input, same id: later drafts become duplicates of the first. Then
    near-duplicates of the target dataset's newest version are marked."""
    work = [DraftCase(Case.model_validate(d.case), d.source) for d in plan.drafts]
    unique_ids(work)
    try:
        existing = load_cases(session, get_dataset(session, spec.dataset))
    except NotFoundError:
        existing = []
    against = [(c.id, draft_text(c.input, spec)) for c in existing]
    pending = [d for d in work if d.status == "pending"]
    found = spec.dedupe.deduper().find_duplicates(
        [(d.case.id, draft_text(d.case.input, spec)) for d in pending], against
    )
    by_id = {d.case.id: d for d in pending}
    for dup in found.duplicates:
        marked = by_id[dup.id]
        marked.status, marked.duplicate_of, marked.similarity = "duplicate", dup.of, dup.similarity
    for draft, done in zip(plan.drafts, work, strict=True):
        draft.id = done.case.id
        draft.case["id"] = done.case.id
        draft.status = done.status
        draft.duplicate_of = done.duplicate_of
        draft.similarity = done.similarity


def promote(
    session: Session,
    spec: PromoteSpec,
    redactor: Redactor,
    *,
    new_id: Callable[[], str] = lambda: uuid.uuid4().hex,
) -> PromotionReport:
    """Store the plan's drafts as a generation of kind ``promotion``, for review
    with ``evalkit drafts``. Nothing is stored when no draft was made."""
    plan = preview(session, spec, redactor)
    if not plan.drafts:
        return PromotionReport(None, plan)
    deduper: Deduper = spec.dedupe.deduper()
    generation = Generation(
        id=new_id(),
        dataset=spec.dataset,
        spec={"kind": "promotion", **spec.model_dump(mode="json")},
        generator={
            "kind": "promotion",
            "filter": plan.filter,
            "redaction": redactor.config.fingerprint(),
        },
        dedupe=deduper.identity(),
        requested=plan.matched,
        generated=len(plan.drafts),
        invalid=plan.invalid,
        duplicates=plan.duplicates,
        errors=plan.errors,
        calls=0,
        cached_calls=0,
        input_tokens=0,
        output_tokens=0,
        cost_usd=0.0,
    )
    session.add(generation)
    session.flush()
    session.add_all(
        CaseDraft(
            generation_id=generation.id,
            position=i,
            case_id=d.id,
            case=d.case,
            source=d.source,
            status=d.status,
            duplicate_of=d.duplicate_of,
            similarity=d.similarity,
        )
        for i, d in enumerate(plan.drafts)
    )
    session.commit()
    return PromotionReport(generation.id, plan)


__all__ = [
    "FIELDS",
    "And",
    "Compare",
    "ConversationTemplate",
    "FieldRef",
    "FilterError",
    "Has",
    "In",
    "Not",
    "Or",
    "PreviewDraft",
    "PromoteSpec",
    "PromotionPlan",
    "PromotionReport",
    "draft_text",
    "evaluate",
    "parse_filter",
    "preview",
    "promote",
    "pushdown",
    "scan",
    "scan_spans",
    "score_names",
    "source_of",
    "span_record",
    "span_scores",
    "tokenize",
]
