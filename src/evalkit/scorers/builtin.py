"""Deterministic scorers: no model calls, same answer every time."""

from __future__ import annotations

import json
import math
import re
import string
import unicodedata
from collections import Counter
from collections.abc import Iterator
from functools import lru_cache
from typing import Any

import regex
from jsonschema import Draft202012Validator, validators
from jsonschema.exceptions import SchemaError, ValidationError
from referencing.exceptions import Unresolvable

from evalkit.datasets import Case
from evalkit.scorers.base import Scorer, ScoreResult, expected_value

_WS = re.compile(r"\s+")
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", string.punctuation)
# A sign belongs to a number only when it starts one: "x=-5" is negative, but the
# hyphen in "pages 2-3" or "2024-05-06" and the plus in "5+3" are not signs.
_SIGN = r"(?:(?<![\w.])[-+])?"
# Digits are ASCII only, because _to_float refuses other scripts: a token found here
# must be one it can read, or "٣ items, answer 42" would stop at the first.
_NUMBER = re.compile(
    rf"{_SIGN}(?:[0-9]{{1,3}}(?:,[0-9]{{3}})+|[0-9]+)(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?"
    rf"|{_SIGN}\.[0-9]+"
)
# Models write a negative number with U+2212 as often as with a hyphen.
_MINUS_SIGN = "\N{MINUS SIGN}"
_FENCE = re.compile(r"^\s*```(?i:json)?\s*\n(.*?)\n\s*```\s*$", re.DOTALL)
# Some proxies and file-based targets put a byte order mark in front of the text.
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
MAX_DETAIL = 300
# Longest one regular expression in a schema may search one string.
SCHEMA_PATTERN_TIMEOUT = 0.25


def _reject_constant(token: str) -> Any:
    raise ValueError(f"{token} is not a JSON value")


def _short(text: str) -> str:
    return text if len(text) <= MAX_DETAIL else text[: MAX_DETAIL - 3] + "..."


@lru_cache(maxsize=256)
def _schema_regex(pattern: str) -> Any:
    return regex.compile(pattern)


def _pattern(validator: Any, pattern: str, instance: Any, schema: Any) -> Iterator[ValidationError]:
    if validator.is_type(instance, "string") and not _schema_regex(pattern).search(
        instance, timeout=SCHEMA_PATTERN_TIMEOUT
    ):
        yield ValidationError(f"{instance!r} does not match {pattern!r}")


def _pattern_properties(
    validator: Any, patterns: dict[str, Any], instance: Any, schema: Any
) -> Iterator[ValidationError]:
    if not validator.is_type(instance, "object"):
        return
    for pattern, subschema in patterns.items():
        compiled = _schema_regex(pattern)
        for key, value in instance.items():
            if compiled.search(key, timeout=SCHEMA_PATTERN_TIMEOUT):
                yield from validator.descend(value, subschema, path=key, schema_path=pattern)


# jsonschema searches patterns with the backtracking re module, where a pattern such
# as (a+)+$ takes exponential time on a near match and stalls the worker. These two
# keywords use the regex module with a time limit instead, as RegexMatch does.
_SchemaValidator = validators.extend(  # type: ignore[no-untyped-call]
    Draft202012Validator, {"pattern": _pattern, "patternProperties": _pattern_properties}
)


class ExactMatch(Scorer):
    def __init__(
        self,
        name: str,
        *,
        case_sensitive: bool = True,
        normalize_whitespace: bool = False,
        expected_key: str | None = None,
    ) -> None:
        super().__init__(name)
        self.case_sensitive = case_sensitive
        self.normalize_whitespace = normalize_whitespace
        self.expected_key = expected_key

    def _norm(self, text: str) -> str:
        if self.normalize_whitespace:
            text = _WS.sub(" ", text).strip()
        return text if self.case_sensitive else text.casefold()

    async def score(self, case: Case, output: str) -> ScoreResult:
        expected = expected_value(case, self.expected_key)
        if expected is None:
            return ScoreResult.unscorable("case has no expected value")
        if not isinstance(expected, str):
            expected = json.dumps(expected, sort_keys=True)
        return ScoreResult.passed(self._norm(output) == self._norm(expected))


class RegexMatch(Scorer):
    """Matches ``pattern``, or the case's expected value when no pattern is set."""

    def __init__(
        self,
        name: str,
        *,
        pattern: str | None = None,
        ignore_case: bool = False,
        full_match: bool = False,
        timeout_seconds: float = 0.25,
    ) -> None:
        super().__init__(name)
        self.flags = regex.IGNORECASE if ignore_case else 0
        self.full_match = full_match
        self.timeout = timeout_seconds
        self.pattern = regex.compile(pattern, self.flags) if pattern is not None else None

    async def score(self, case: Case, output: str) -> ScoreResult:
        pattern = self.pattern
        if pattern is None:
            raw = case.expected
            if not isinstance(raw, str) or not raw:
                return ScoreResult.unscorable("case has no expected pattern")
            if len(raw) > 1000:
                return ScoreResult.unscorable("expected pattern is longer than 1000 characters")
            try:
                pattern = regex.compile(raw, self.flags)
            except regex.error as exc:
                return ScoreResult.unscorable(f"expected pattern is invalid: {exc}")
        try:
            if self.full_match:
                found = pattern.fullmatch(output, timeout=self.timeout)
            else:
                found = pattern.search(output, timeout=self.timeout)
        except TimeoutError:
            return ScoreResult.unscorable("pattern took longer than the time limit")
        return ScoreResult.passed(found is not None)


class JsonSchemaMatch(Scorer):
    """The output parses as JSON and validates against the schema (Draft 2020-12).

    References are resolved only within the schema; nothing is fetched.
    """

    def __init__(self, name: str, *, schema: dict[str, Any] | None = None) -> None:
        super().__init__(name)
        self.validator: Draft202012Validator | None = None
        if schema is not None:
            Draft202012Validator.check_schema(schema)
            self.validator = _SchemaValidator(schema)

    async def score(self, case: Case, output: str) -> ScoreResult:
        validator = self.validator
        if validator is None:
            if not isinstance(case.expected, dict):
                return ScoreResult.unscorable("case has no expected schema")
            try:
                Draft202012Validator.check_schema(case.expected)
            except SchemaError as exc:
                return ScoreResult.unscorable(_short(f"expected schema is invalid: {exc.message}"))
            validator = _SchemaValidator(case.expected)
        output = output.removeprefix(_BOM)
        fenced = _FENCE.match(output)
        text = fenced.group(1) if fenced else output
        try:
            document = json.loads(text, parse_constant=_reject_constant)
        except (ValueError, RecursionError) as exc:
            return ScoreResult.passed(ok=False, detail=_short(f"not JSON: {exc}"))
        try:
            error = next(iter(validator.iter_errors(document)), None)
        except Unresolvable as exc:
            return ScoreResult.unscorable(_short(f"schema reference cannot be resolved: {exc}"))
        except TimeoutError:
            return ScoreResult.unscorable("schema pattern took longer than the time limit")
        if error is None:
            return ScoreResult.passed(ok=True)
        where = "/".join(str(p) for p in error.absolute_path) or "(root)"
        return ScoreResult.passed(ok=False, detail=_short(f"{where}: {error.message}"))


class NumericMatch(Scorer):
    """Compares a number in the output to the expected number within tolerance."""

    def __init__(
        self,
        name: str,
        *,
        abs_tol: float = 0.0,
        rel_tol: float = 1e-9,
        extract: str = "last",
        expected_key: str | None = None,
    ) -> None:
        super().__init__(name)
        if extract not in ("first", "last", "whole"):
            raise ValueError("extract must be first, last or whole")
        self.abs_tol = abs_tol
        self.rel_tol = rel_tol
        self.extract = extract
        self.expected_key = expected_key

    def _parse_output(self, output: str) -> float | None:
        if self.extract == "whole":
            return _to_float(output.strip())
        found = _NUMBER.findall(output.replace(_MINUS_SIGN, "-"))
        if not found:
            return None
        return _to_float(found[0] if self.extract == "first" else found[-1])

    async def score(self, case: Case, output: str) -> ScoreResult:
        raw = expected_value(case, self.expected_key)
        expected = _to_float(raw) if isinstance(raw, str | int | float) else None
        if expected is None or isinstance(raw, bool):
            return ScoreResult.unscorable("case has no numeric expected value")
        got = self._parse_output(output)
        if got is None:
            return ScoreResult.passed(ok=False, detail="no number in output")
        ok = math.isclose(got, expected, rel_tol=self.rel_tol, abs_tol=self.abs_tol)
        return ScoreResult.passed(ok, "" if ok else f"got {got:g}, expected {expected:g}")


def _to_float(value: str | float) -> float | None:
    if isinstance(value, int | float):
        # An int beyond float range cannot be compared, and math.isfinite raises on it.
        try:
            number = float(value)
        except OverflowError:
            return None
        return number if math.isfinite(number) else None
    text = value.strip().replace(_MINUS_SIGN, "-")
    # float() also reads 1_000 and digits from other scripts, and dropping every
    # comma turns 1,2,3 into 123. Only plain ASCII with commas as thousands
    # separators counts as a number, the same rule the extraction regex uses.
    if not text.isascii() or "_" in text or ("," in text and not _NUMBER.fullmatch(text)):
        return None
    try:
        number = float(text.replace(",", ""))
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def normalize_answer(text: str) -> list[str]:
    """SQuAD normalisation: lower case, drop punctuation and articles, split on spaces.

    Text is put in NFKC form first, so composed and decomposed accents and full-width
    letters compare equal, and punctuation includes the Unicode categories (curly
    quotes, dashes, the ellipsis character) that models often write.
    """
    text = unicodedata.normalize("NFKC", text).lower().translate(_PUNCT)
    text = "".join(c for c in text if not unicodedata.category(c).startswith("P"))
    return _ARTICLES.sub(" ", text).split()


def token_f1(prediction: str, reference: str) -> float:
    pred, ref = normalize_answer(prediction), normalize_answer(reference)
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    overlap = sum((Counter(pred) & Counter(ref)).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


class TokenF1(Scorer):
    """Bag-of-tokens F1 against the reference; partial credit without embeddings."""

    def __init__(self, name: str, *, expected_key: str | None = None) -> None:
        super().__init__(name)
        self.expected_key = expected_key

    async def score(self, case: Case, output: str) -> ScoreResult:
        expected = expected_value(case, self.expected_key)
        if not isinstance(expected, str):
            return ScoreResult.unscorable("case has no expected text")
        return ScoreResult(token_f1(output, expected))
