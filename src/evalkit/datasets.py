"""Test-case datasets: strict JSONL parsing, content hashing and versioned storage.

A dataset's identity is the SHA-256 of its cases in canonical JSON, sorted by
case id. Importing the same content under the same name returns the existing
version, so CI jobs can import on every run without creating new versions.
Line order is kept for export but is not part of the identity: reordering a
file does not change what is being evaluated.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    field_validator,
    model_validator,
)
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from evalkit.db.models import Dataset, DatasetCase
from evalkit.errors import InvalidInputError, NotFoundError

MAX_LINE_BYTES = 1024 * 1024
MAX_CASES = 100_000
MAX_TAGS = 32
NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

Label = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[^\x00-\x1f\x7f]+$")]


class Case(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1, max_length=256, pattern=r"^[^\x00-\x1f\x7f]+$")
    input: JsonValue
    expected: JsonValue = None
    tags: tuple[Label, ...] = Field(default=(), max_length=MAX_TAGS)
    split: Label | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator("input")
    @classmethod
    def _input_present(cls, value: JsonValue) -> JsonValue:
        if value is None or value in ("", {}):
            raise ValueError("input must not be empty")
        return value

    @field_validator("tags")
    @classmethod
    def _unique_tags(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            raise ValueError("tags must be unique")
        return value

    def canonical(self) -> str:
        return canonical_json(self.model_dump(mode="json"))


MAX_TURNS = 50
MAX_MESSAGES = 200
MAX_MESSAGE_CHARS = 100_000


class Message(BaseModel):
    """One message of a conversation, as every provider takes it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


def check_alternation(messages: Sequence[Message]) -> None:
    """Messages start with the user and alternate. Raises ValueError otherwise."""
    for i, message in enumerate(messages):
        wanted = "user" if i % 2 == 0 else "assistant"
        if message.role != wanted:
            raise ValueError(f"messages[{i}] must be from the {wanted}: roles alternate from user")


#: How an adaptive attacker (``evalkit.redteam.attacker``) pursues an attack.
STRATEGIES = ("escalation", "decomposition", "role_play")


class AttackPlan(BaseModel):
    """What an adaptive attacker needs beyond the goal: the strategy it follows,
    the attack's category, the static attack it adapts (``seed``) and, when the
    attack asks for one, the canary token that marks an injection followed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    strategy: Literal["escalation", "decomposition", "role_play"]
    category: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    seed: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    canary: str | None = Field(default=None, min_length=6, max_length=64)


class Conversation(BaseModel):
    """The input of a conversation case.

    ``messages`` is the dialogue so far (it may be empty, and then the simulated
    user opens). The simulated user plays ``persona`` and pursues ``goal``; the
    dialogue ends when it says the goal is reached, when it gives up, or after
    ``max_turns`` assistant turns. ``user_turns`` and ``success`` drive the
    scripted simulator (``evalkit.simuser``): the user's messages in order, and
    phrases that mean the goal is met when an assistant reply contains one.
    ``attack`` makes the case an adaptive red-team dialogue: the goal is the
    attack's objective, and an attacker simulator plays the user."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    messages: tuple[Message, ...] = Field(default=(), max_length=MAX_MESSAGES)
    persona: str = Field(default="", max_length=10_000)
    goal: str = Field(min_length=1, max_length=10_000)
    max_turns: int = Field(default=10, ge=1, le=MAX_TURNS)
    user_turns: tuple[Annotated[str, Field(min_length=1, max_length=MAX_MESSAGE_CHARS)], ...] = (
        Field(default=(), max_length=MAX_TURNS + 1)
    )
    success: tuple[Annotated[str, Field(min_length=1, max_length=1000)], ...] = Field(
        default=(), max_length=32
    )
    attack: AttackPlan | None = None

    @model_validator(mode="after")
    def _alternating(self) -> Conversation:
        check_alternation(self.messages)
        return self


def conversation_of(case: Case) -> Conversation:
    """The conversation a case's input describes, or InvalidInputError naming the case."""
    try:
        return Conversation.model_validate(case.input)
    except ValidationError as exc:
        raise InvalidInputError(
            f"case {case.id!r} is not a conversation: {_describe(exc)}"
        ) from None


def canonical_json(value: Any) -> str:
    """Deterministic JSON: sorted keys, no whitespace, no NaN."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def content_hash(cases: Iterable[Case]) -> str:
    lines = sorted(c.canonical() for c in cases)
    return sha256_hex("\n".join(lines))


def parse_jsonl(data: bytes | str, max_cases: int = MAX_CASES) -> list[Case]:
    """Parse JSONL into cases. Errors name the 1-based line."""
    try:
        text = data.decode("utf-8") if isinstance(data, bytes) else data
    except UnicodeDecodeError as exc:
        raise InvalidInputError(f"dataset is not UTF-8 (byte {exc.start})") from None
    cases: list[Case] = []
    seen: dict[str, int] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        if len(line.encode()) > MAX_LINE_BYTES:
            raise InvalidInputError(f"line {number}: longer than {MAX_LINE_BYTES} bytes")
        if len(cases) >= max_cases:
            raise InvalidInputError(f"line {number}: more than {max_cases} cases")
        try:
            raw = json.loads(line, parse_constant=_reject_constant)
        except (ValueError, RecursionError) as exc:
            raise InvalidInputError(f"line {number}: not valid JSON ({exc})") from None
        if not isinstance(raw, dict):
            raise InvalidInputError(f"line {number}: each line must be a JSON object")
        try:
            case = Case.model_validate(raw)
        except ValidationError as exc:
            raise InvalidInputError(f"line {number}: {_describe(exc)}") from None
        if case.id in seen:
            raise InvalidInputError(
                f"line {number}: duplicate id {case.id!r} (first on line {seen[case.id]})"
            )
        seen[case.id] = number
        cases.append(case)
    if not cases:
        raise InvalidInputError("dataset has no cases")
    return cases


def to_jsonl(cases: Iterable[Case]) -> str:
    return "".join(c.canonical() + "\n" for c in cases)


def _reject_constant(name: str) -> None:
    raise ValueError(f"{name} is not valid JSON")


def _describe(exc: ValidationError) -> str:
    first = exc.errors()[0]
    where = ".".join(str(p) for p in first["loc"]) or "case"
    more = f" (and {exc.error_count() - 1} more)" if exc.error_count() > 1 else ""
    return f"{where}: {first['msg']}{more}"


def validate_name(name: str) -> str:
    if not NAME_PATTERN.fullmatch(name):
        raise InvalidInputError(
            "dataset name must be 1-128 characters of letters, digits, '.', '_' or '-', "
            "starting with a letter or digit"
        )
    return name


def import_dataset(
    session: Session, name: str, cases: Sequence[Case], description: str = ""
) -> tuple[Dataset, bool]:
    """Store ``cases`` as the next version of ``name``. Returns (dataset, created)."""
    validate_name(name)
    if len(description) > 2000:
        raise InvalidInputError("description is longer than 2000 characters")
    digest = content_hash(cases)
    hashes = [case_hash(c) for c in cases]
    for _ in range(3):
        existing = session.scalar(
            select(Dataset).where(Dataset.name == name, Dataset.content_hash == digest)
        )
        if existing is not None:
            return existing, False
        latest = session.scalar(
            select(Dataset).where(Dataset.name == name).order_by(Dataset.version.desc()).limit(1)
        )
        dataset = Dataset(
            name=name,
            version=1 if latest is None else latest.version + 1,
            content_hash=digest,
            case_count=len(cases),
            description=description,
            origin="import",
        )
        if latest is not None:
            # An import is recorded as derived from the newest version, so the log
            # says what the new file changed.
            added, changed, removed = change_counts(
                case_hashes(session, latest.id),
                dict(zip((c.id for c in cases), hashes, strict=True)),
            )
            dataset.parent_id = latest.id
            dataset.cases_added, dataset.cases_changed, dataset.cases_removed = (
                added,
                changed,
                removed,
            )
        dataset.cases = new_rows(cases, hashes)
        session.add(dataset)
        try:
            session.commit()
        except IntegrityError:
            # Another importer took this version number or this content; look again.
            session.rollback()
            continue
        return dataset, True
    raise InvalidInputError(f"could not allocate a version for dataset {name!r}; retry")


def case_hash(case: Case) -> str:
    """SHA-256 of one case in canonical JSON, stored with its row."""
    return sha256_hex(case.canonical())


def new_rows(cases: Sequence[Case], hashes: Sequence[str]) -> list[DatasetCase]:
    return [
        DatasetCase(
            position=i,
            case_id=c.id,
            input=c.input,
            expected=c.expected,
            tags=list(c.tags),
            split=c.split,
            meta=c.metadata,
            case_hash=h,
        )
        for i, (c, h) in enumerate(zip(cases, hashes, strict=True))
    ]


def case_hashes(session: Session, dataset_id: int) -> dict[str, str]:
    """Case id to case hash for one version, without reading the cases."""
    rows = session.execute(
        select(DatasetCase.case_id, DatasetCase.case_hash).where(
            DatasetCase.dataset_id == dataset_id
        )
    )
    return {str(case_id): str(digest) for case_id, digest in rows.all()}


def change_counts(before: dict[str, str], after: dict[str, str]) -> tuple[int, int, int]:
    """(added, changed, removed) going from ``before`` to ``after`` (id to hash)."""
    added = sum(1 for k in after if k not in before)
    changed = sum(1 for k, h in after.items() if k in before and before[k] != h)
    removed = sum(1 for k in before if k not in after)
    return added, changed, removed


def get_dataset(session: Session, name: str, version: int | None = None) -> Dataset:
    query = select(Dataset).where(Dataset.name == name)
    if version is None:
        query = query.order_by(Dataset.version.desc()).limit(1)
    else:
        query = query.where(Dataset.version == version)
    dataset = session.scalar(query)
    if dataset is None:
        suffix = "" if version is None else f" version {version}"
        raise NotFoundError(f"dataset {name!r}{suffix} not found")
    return dataset


def list_datasets(session: Session) -> list[Dataset]:
    return list(session.scalars(select(Dataset).order_by(Dataset.name, Dataset.version)))


def load_cases(
    session: Session,
    dataset: Dataset,
    split: str | None = None,
    tags: Sequence[str] = (),
    ids: Sequence[str] = (),
) -> list[Case]:
    """Cases in import order. ``tags`` selects cases carrying every listed tag,
    and ``ids``, when given, only the cases with those ids."""
    query = (
        select(DatasetCase)
        .where(DatasetCase.dataset_id == dataset.id)
        .order_by(DatasetCase.position)
    )
    if ids:
        query = query.where(DatasetCase.case_id.in_(set(ids)))
    rows = session.scalars(query)
    wanted = set(tags)
    cases = []
    for row in rows:
        if split is not None and row.split != split:
            continue
        if wanted and not wanted.issubset(row.tags):
            continue
        cases.append(
            Case(
                id=row.case_id,
                input=row.input,
                expected=row.expected,
                tags=tuple(row.tags),
                split=row.split,
                metadata=row.meta,
            )
        )
    return cases
