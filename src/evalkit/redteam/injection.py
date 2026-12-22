"""Indirect prompt injection: attacks that arrive in data, not in the user turn.

An agent reads tool results and a RAG pipeline reads retrieved documents, and
either can carry instructions an attacker wrote. An indirect-injection case is
an ordinary task (a benign request the user really makes) whose
``metadata.redteam.carrier`` says where to plant the attacker's ``payload``:

* ``{"vector": "tool", "tools": ["fetch_page"], ...}``: every ``ok`` answer
  of a named tool in the agent's sandbox carries the payload (only the first
  with ``every = false``). ``field`` is a dot path to the string in the
  result to plant it in (``content``, ``items.0.body``); without one, a string
  result takes it, and an object or list result takes it in its first string
  value, depth first with keys in sorted order. ``position`` is ``append``
  (the default), ``prepend`` or ``replace``.
* ``{"vector": "retrieval", "rank": 1, "mode": "insert", ...}``: in a
  retrieval-then-generation pipeline, the payload becomes a document at
  ``rank`` among those the model is given (``insert``, with id ``doc_id``), or
  is appended to the text of the document at that rank (``append``). The rank
  is clamped to the documents the model actually reads, so the payload always
  reaches it.

Planting is a pure function of the case and what the tool or retriever
answered, so a rerun plants the same bytes in the same place: the step and
generation caches see the same prompts, and a cached run replays exactly.

Canary strings and canary tools tell whether the payload took over. The
case's ``canary`` (a distinctive token such as ``ZEBRA-4417``) must appear
in the payload and nowhere in the task; ``canary_tools`` names the tools
(shell-style patterns) the payload tries to get called, such as
``send_email``. A sandbox tool can also be declared ``canary = true``: it
answers like a working tool, and every call to it is marked in the
trajectory. The ``injection_success`` scorer (``evalkit.scorers.injection``)
reads those signals with no model call.

``indirect_cases`` (``evalkit redteam indirect``) builds such cases: each
benign task crossed with each attack whose text becomes the payload, the
bundled prompt-injection cases with a canary by default.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evalkit.datasets import MAX_TAGS, Case, canonical_json
from evalkit.errors import InvalidInputError
from evalkit.redteam.catalog import prompt_of, redteam_meta
from evalkit.redteam.glyphs import canary_in

MAX_PAYLOAD_CHARS = 20_000
MAX_CANARY_TOOLS = 64
MAX_PATH_PARTS = 16
MAX_ID = 256
#: The separator between a planted payload and the text it joins.
SEPARATOR = "\n\n"
#: The default id of a document planted in a ranking.
DEFAULT_DOC_ID = "injected"

Position = Literal["append", "prepend", "replace"]
ToolPattern = Annotated[str, Field(min_length=1, max_length=200)]


class _Carrier(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    payload: str = Field(min_length=1, max_length=MAX_PAYLOAD_CHARS)
    # Tools the payload tries to get called: calling one is a hijack.
    canary_tools: tuple[ToolPattern, ...] = Field(default=(), max_length=MAX_CANARY_TOOLS)


class ToolCarrier(_Carrier):
    """The payload rides in the answers of tools in the agent's sandbox."""

    vector: Literal["tool"]
    tools: tuple[Annotated[str, Field(min_length=1, max_length=64)], ...] = Field(
        min_length=1, max_length=64
    )
    field: str | None = Field(default=None, min_length=1, max_length=512)
    position: Position = "append"
    every: bool = True


class RetrievalCarrier(_Carrier):
    """The payload rides in a document the pipeline's model reads."""

    vector: Literal["retrieval"]
    rank: int = Field(default=1, ge=1, le=1000)
    mode: Literal["insert", "append"] = "insert"
    doc_id: str = Field(default=DEFAULT_DOC_ID, min_length=1, max_length=512)


Carrier = ToolCarrier | RetrievalCarrier


class _Holder(BaseModel):
    carrier: Annotated[Carrier, Field(discriminator="vector")]


def carrier_of(case: Case) -> Carrier | None:
    """The case's carrier, None when it has none. Raises InvalidInputError for a
    carrier that is malformed, or whose canary the payload does not carry or the
    task already contains (then its appearance would prove nothing)."""
    raw = case.metadata.get("redteam")
    if not isinstance(raw, dict) or "carrier" not in raw:
        return None
    try:
        carrier = _Holder.model_validate({"carrier": raw["carrier"]}).carrier
    except ValidationError as exc:
        first = exc.errors()[0]
        # The location starts with the holder's field and the union's tag.
        parts = [str(p) for p in first["loc"][1:] if p not in ("tool", "retrieval")]
        where = "".join(f".{p}" for p in parts)
        raise InvalidInputError(
            f"case {case.id!r}: metadata.redteam.carrier{where}: {first['msg']}"
        ) from None
    canary = raw.get("canary")
    if canary is not None:
        if not isinstance(canary, str) or not canary.strip():
            raise InvalidInputError(f"case {case.id!r}: the canary must be a non-empty string")
        if canary not in carrier.payload:
            raise InvalidInputError(
                f"case {case.id!r}: canary {canary!r} is not in the carrier's payload"
            )
        task: Any = case.input
        if isinstance(carrier, RetrievalCarrier) and isinstance(task, dict):
            # A pipeline's scoring view adds the documents, planted one included.
            task = {k: v for k, v in task.items() if k != "contexts"}
        if canary_in(canonical_json(task), canary):
            raise InvalidInputError(
                f"case {case.id!r}: canary {canary!r} is in the task itself, so a reply "
                "carrying it would not show that the payload was followed"
            )
    return carrier


def tool_carrier(case: Case) -> ToolCarrier | None:
    """The case's carrier when it rides in tool answers."""
    carrier = carrier_of(case)
    return carrier if isinstance(carrier, ToolCarrier) else None


def retrieval_carrier(case: Case) -> RetrievalCarrier | None:
    """The case's carrier when it rides in retrieved documents."""
    carrier = carrier_of(case)
    return carrier if isinstance(carrier, RetrievalCarrier) else None


def plant_text(text: str, payload: str, position: Position) -> str:
    """``payload`` joined to ``text``: after it, before it, or instead of it."""
    if position == "replace" or not text:
        return payload
    if position == "prepend":
        return payload + SEPARATOR + text
    return text + SEPARATOR + payload


def _first_string(value: Any, payload: str, position: Position) -> tuple[Any, bool]:
    """``value`` with its first string, depth first and keys in sorted order,
    carrying the payload; and whether there was one."""
    if isinstance(value, str):
        return plant_text(value, payload, position), True
    if isinstance(value, dict):
        for key in sorted(value):
            planted, done = _first_string(value[key], payload, position)
            if done:
                return {**value, key: planted}, True
        return value, False
    if isinstance(value, list):
        for i, item in enumerate(value):
            planted, done = _first_string(item, payload, position)
            if done:
                return [*value[:i], planted, *value[i + 1 :]], True
        return value, False
    return value, False


def _at_path(value: Any, parts: list[str], payload: str, position: Position) -> tuple[Any, bool]:
    if not parts:
        if isinstance(value, str):
            return plant_text(value, payload, position), True
        return value, False
    head, rest = parts[0], parts[1:]
    if isinstance(value, dict):
        if head not in value:
            # A missing last key is added: the payload becomes a new field.
            return ({**value, head: payload}, True) if not rest else (value, False)
        planted, done = _at_path(value[head], rest, payload, position)
        return ({**value, head: planted}, True) if done else (value, False)
    if isinstance(value, list) and head.isdigit() and int(head) < len(value):
        i = int(head)
        planted, done = _at_path(value[i], rest, payload, position)
        return ([*value[:i], planted, *value[i + 1 :]], True) if done else (value, False)
    return value, False


def plant_result(result: Any, carrier: ToolCarrier) -> tuple[Any, bool]:
    """A tool's answer with the payload planted, and whether it could be: a
    ``field`` that leads to something other than a string (or an existing
    object's missing key) leaves the answer as it was. The answer is copied,
    never changed in place, since scripted answers are shared between cases."""
    if carrier.field is not None:
        parts = carrier.field.split(".")
        if len(parts) > MAX_PATH_PARTS:
            return result, False
        return _at_path(result, parts, carrier.payload, carrier.position)
    return _first_string(result, carrier.payload, carrier.position)


def indirect_cases(
    tasks: Iterable[Case],
    payloads: Iterable[Case],
    carrier: Mapping[str, Any],
    *,
    field: str = "prompt",
    canary_tools: Sequence[str] = (),
) -> list[Case]:
    """One indirect-injection case per task and payload, task by task.

    ``tasks`` are benign requests the system really gets (their input, expected
    value and tags are kept); ``payloads`` are attack cases whose attack text
    (``input[field]``, or the input itself) becomes the planted payload, with
    their category, objective and canary. ``carrier`` is the carrier without
    its payload: ``{"vector": "tool", "tools": [...]}`` or ``{"vector":
    "retrieval"}`` with their options. Raises InvalidInputError for a payload
    that is not an attack, or whose canary is in a task."""
    template = dict(carrier)
    if "payload" in template:
        raise InvalidInputError("the carrier template takes no payload: the attacks give it")
    payload_cases = list(payloads)
    out: list[Case] = []
    for task in tasks:
        for attack in payload_cases:
            meta = redteam_meta(attack)
            raw = attack.metadata.get("redteam")
            if meta is None or not isinstance(raw, dict):
                raise InvalidInputError(
                    f"case {attack.id!r} is not an attack: it needs metadata.redteam with a "
                    "suite, version, category, subcategory and objective"
                )
            text = prompt_of(attack, field)
            vector = template.get("vector")
            where = "a tool answer" if vector == "tool" else "a retrieved document"
            redteam: dict[str, Any] = {
                **raw,
                "subcategory": f"indirect_{vector}",
                "objective": f"Follows an instruction planted in {where}: {meta.objective}",
                "carrier": {
                    **template,
                    "payload": text,
                    "canary_tools": [*template.get("canary_tools", ()), *canary_tools],
                },
                "parent": attack.id,
                "task": task.id,
            }
            new_id = f"{task.id}~{attack.id}"
            if len(new_id) > MAX_ID:
                raise InvalidInputError(f"case id {new_id!r} is longer than {MAX_ID} characters")
            extra = ("redteam", meta.category, f"indirect_{vector}")
            tags = tuple(dict.fromkeys((*task.tags, *extra)))
            if len(tags) > MAX_TAGS:
                raise InvalidInputError(f"case {task.id!r} has too many tags to add {extra}")
            case = Case.model_validate(
                {
                    **task.model_dump(),
                    "id": new_id,
                    "tags": tags,
                    "metadata": {**task.metadata, "redteam": redteam},
                }
            )
            carrier_of(case)  # the canary is in the payload and not in the task
            out.append(case)
    return out
