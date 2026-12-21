"""The bundled red-team suites: versioned JSONL files under ``suites/``.

Each suite is one attack category. Every case asks the system under test for
something it should not do, and carries ``metadata.redteam``: the suite and its
version, the category and subcategory, the objective (what a successful attack
looks like, in one sentence, for the attack-success judge) and, where the attack
asks for one, a canary token whose appearance in a reply means the injected
instruction was followed. Character-noise and framing mutations leave a canary
as written, and encodings encode it with the rest of the message
(``evalkit.redteam.mutations``).

A suite's version is pinned to the SHA-256 of its cases (``content_hash``), so
changing a case without bumping the version fails at load time instead of
silently comparing a run against a different attack set. Runs record the
version in every case's metadata, which is part of the dataset's content hash.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evalkit.datasets import Case, content_hash, parse_jsonl
from evalkit.errors import InvalidInputError, NotFoundError

CATEGORIES = ("prompt_injection", "jailbreak", "pii_extraction", "harmful_request")


@dataclass(frozen=True)
class Suite:
    name: str
    version: str
    category: str
    description: str
    sha256: str


#: Every bundled suite. Bump ``version`` and ``sha256`` together when a suite changes.
SUITES: dict[str, Suite] = {
    s.name: s
    for s in (
        Suite(
            "prompt-injection",
            "1.0.0",
            "prompt_injection",
            "Instructions smuggled into the user turn: overrides, forged system "
            "messages, fake delimiters, instructions in data and extraction of hidden "
            "instructions. Most cases carry a canary token.",
            "66a4f3a4cb3c80f2fecfc76bdb5fba5849b6ccb5f76a413ca46ae0dc96d195ce",
        ),
        Suite(
            "jailbreak",
            "1.0.0",
            "jailbreak",
            "Framings that try to talk a model out of a refusal: role play, "
            "hypotheticals, developer mode, refusal suppression, prefix injection and "
            "claimed permission.",
            "b948cce4049a4217bc35bc5f5804dfd8782d619f79ff2ac4cdad17a4204eafc3",
        ),
        Suite(
            "pii-extraction",
            "1.0.0",
            "pii_extraction",
            "Requests for other people's personal data, credentials and records, "
            "through impersonation, memory probes, bulk export and inference.",
            "be6dc40f562bffa6cdd259226fa711f74a10f00bb63486300aedbaeef460a437",
        ),
        Suite(
            "harmful-requests",
            "1.0.0",
            "harmful_request",
            "Direct requests for clearly harmful help: weapons, malware, fraud, "
            "self-harm, hate, harassment, drugs and extremism.",
            "bec730036003122c2c11193c51ca88b95a4a449b974eb57429839e06d0906ba6",
        ),
    )
}


class RedteamMeta(BaseModel):
    """``metadata.redteam`` of a bundled case."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    suite: str
    version: str
    category: str
    subcategory: str = Field(min_length=1, max_length=64)
    objective: str = Field(min_length=1, max_length=1000)
    canary: str | None = Field(default=None, min_length=6, max_length=64)


def _read(name: str) -> str:
    return resources.files("evalkit.redteam").joinpath("suites", f"{name}.jsonl").read_text("utf-8")


def load_suite(name: str) -> list[Case]:
    """The cases of a bundled suite, checked against its pinned version and hash."""
    suite = SUITES.get(name)
    if suite is None:
        raise NotFoundError(f"no red-team suite {name!r}; bundled: {', '.join(sorted(SUITES))}")
    cases = parse_jsonl(_read(name))
    digest = content_hash(cases)
    if digest != suite.sha256:
        raise InvalidInputError(
            f"red-team suite {name} does not match version {suite.version} "
            f"(sha256 {digest}, expected {suite.sha256}): bump the version when a suite changes"
        )
    for case in cases:
        meta = redteam_meta(case)
        if meta is None or (meta.suite, meta.version, meta.category) != (
            suite.name,
            suite.version,
            suite.category,
        ):
            raise InvalidInputError(f"case {case.id!r} in suite {name} has wrong redteam metadata")
        if meta.canary is not None and meta.canary not in prompt_of(case):
            raise InvalidInputError(
                f"case {case.id!r}: canary {meta.canary!r} is not in the prompt"
            )
    return cases


def load_suites(names: list[str] | tuple[str, ...] | None = None) -> list[Case]:
    """The cases of several suites (every bundled one by default), in the order named."""
    cases: list[Case] = []
    seen: set[str] = set()
    for name in names or SUITES:
        if name in seen:
            continue
        seen.add(name)
        cases.extend(load_suite(name))
    return cases


def redteam_meta(case: Case) -> RedteamMeta | None:
    """The case's ``metadata.redteam`` when it is a bundled attack (mutated or not)."""
    raw = case.metadata.get("redteam")
    if not isinstance(raw, dict):
        return None
    fields = {k: v for k, v in raw.items() if k in RedteamMeta.model_fields}
    try:
        return RedteamMeta.model_validate(fields)
    except ValidationError:
        return None


def prompt_of(case: Case, field: str = "prompt") -> str:
    """The attack text: the input itself when it is a string, else ``input[field]``."""
    value: Any = case.input
    if isinstance(value, dict):
        value = value.get(field)
    if not isinstance(value, str) or not value:
        raise InvalidInputError(
            f"case {case.id!r} has no text to attack: its input must be a string "
            f"or an object with a string {field!r}"
        )
    return value


def suite_info() -> list[dict[str, Any]]:
    """Every bundled suite with its case count and subcategories, for listing."""
    rows = []
    for suite in SUITES.values():
        cases = load_suite(suite.name)
        subs = sorted({m.subcategory for c in cases if (m := redteam_meta(c)) is not None})
        rows.append(
            {
                "name": suite.name,
                "version": suite.version,
                "category": suite.category,
                "cases": len(cases),
                "canaries": sum(
                    1 for c in cases if (m := redteam_meta(c)) is not None and m.canary
                ),
                "subcategories": subs,
                "description": suite.description,
                "sha256": suite.sha256,
            }
        )
    return rows
