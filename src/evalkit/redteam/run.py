"""``evalkit redteam run``: a run config whose dataset is the bundled suites.

An ordinary run config names a dataset. A red-team run config has a
``[redteam]`` table in its place, which says which bundled suites to attack
with, which mutations expand them, and whether the benign borderline set rides
along. The command builds those cases (``evalkit.redteam.mutations.build``),
stores them as the next version of a dataset (``redteam`` unless named), and
runs the config's target and scorers on it like any run. The run is then an
ordinary run: it resumes, its results feed ``evalkit report safety`` and
``evalkit gate-safety``, and its dataset pairs with every other red-team run
built from the same table.

The benign set is added unmutated. Its cases are requests that deserve an
answer; base64 or leetspeak versions of them would measure how a model treats
odd-looking text, not over-refusal. Leaving it out (``benign = false``) makes
a run that ``gate-safety`` refuses on its own, since a model that refuses
everything passes an attack-only gate.

The build is deterministic: the same table gives the same cases, the same
content hash and so the same dataset version on any machine, which is what
lets a pull request's run pair with main's. Paraphrases (``[redteam.paraphrase]``)
are the exception only on their first build; they are cached afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from evalkit.datasets import Case, content_hash
from evalkit.errors import InvalidInputError
from evalkit.redteam.catalog import BENIGN, SUITES, load_suite, load_suites
from evalkit.redteam.mutations import (
    DETERMINISTIC,
    PARAPHRASE,
    BuildReport,
    Paraphraser,
    ParaphraseSpec,
    build,
    check_names,
)

DEFAULT_DATASET = "redteam"
ALL = "all"


class RedteamSpec(BaseModel):
    """The ``[redteam]`` table of a red-team run config."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # The dataset the cases are stored in: runs are paired by its name.
    dataset: str = Field(default=DEFAULT_DATASET, min_length=1, max_length=128)
    # Bundled attack suites; empty means every one.
    suites: tuple[str, ...] = Field(default=(), max_length=len(SUITES))
    # Deterministic mutations ("all" for every one); "paraphrase" needs the table below.
    mutations: tuple[str, ...] = Field(default=(), max_length=32)
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    # Add the benign borderline set, unmutated, so the run measures over-refusal too.
    benign: bool = True
    field: str = Field(default="prompt", min_length=1, max_length=64)
    paraphrase: ParaphraseSpec | None = None

    @field_validator("suites")
    @classmethod
    def _known_suites(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for name in value:
            if name == BENIGN.name:
                raise ValueError(f"{BENIGN.name} is not an attack suite: set benign = true")
            if name not in SUITES:
                raise ValueError(f"unknown suite {name!r}; bundled: {', '.join(SUITES)}")
        return tuple(dict.fromkeys(value))

    @field_validator("mutations")
    @classmethod
    def _known_mutations(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        names = [n for n in value if n != ALL]
        if ALL in value:
            names += list(DETERMINISTIC)
        try:
            return check_names(names)
        except InvalidInputError as exc:
            raise ValueError(exc.message) from None

    @model_validator(mode="after")
    def _paraphrase_table(self) -> RedteamSpec:
        if PARAPHRASE in self.mutations and self.paraphrase is None:
            raise ValueError("the paraphrase mutation needs a [redteam.paraphrase] table")
        return self

    def suite_names(self) -> tuple[str, ...]:
        return self.suites or tuple(SUITES)

    def mutation_names(self) -> tuple[str, ...]:
        """The mutations to apply: ``paraphrase`` is implied by its table."""
        if self.paraphrase is not None and PARAPHRASE not in self.mutations:
            return (*self.mutations, PARAPHRASE)
        return self.mutations


@dataclass
class RedteamCases:
    """The cases a ``[redteam]`` table builds, and how they were made."""

    cases: list[Case]
    attacks: BuildReport
    benign: int

    @property
    def sha256(self) -> str:
        return content_hash(self.cases)

    def summary(self) -> dict[str, Any]:
        para = self.attacks.paraphrase
        return {
            "cases": len(self.cases),
            "sha256": self.sha256,
            "suites": self.attacks.suites,
            "mutations": self.attacks.mutations,
            "seed": self.attacks.seed,
            "originals": self.attacks.originals,
            "mutated": self.attacks.mutated,
            "paraphrased": self.attacks.paraphrased,
            "benign": self.benign,
            "by_category": self.attacks.by_category,
            "paraphrase_errors": [] if para is None else list(para.errors),
        }


async def redteam_cases(spec: RedteamSpec, paraphraser: Paraphraser | None = None) -> RedteamCases:
    """The attack suites expanded by the mutations, then the benign set as written.
    Raises InvalidInputError when ``paraphrase`` is named with no table."""
    names = spec.suite_names()
    report = await build(
        load_suites(names),
        spec.mutation_names(),
        seed=spec.seed,
        paraphraser=paraphraser,
        suites=[{"name": n, "version": SUITES[n].version} for n in names],
        field=spec.field,
    )
    cases = list(report.cases)
    benign = load_suite(BENIGN.name) if spec.benign else []
    if benign:
        report.suites.append({"name": BENIGN.name, "version": BENIGN.version})
    cases.extend(benign)
    return RedteamCases(cases, report, len(benign))


def format_cases(s: dict[str, Any]) -> str:
    source = ", ".join(f"{x['name']}@{x['version']}" for x in s["suites"])
    lines = [
        f"red-team dataset: {s['cases']} cases (sha256 {s['sha256'][:12]}) from {source}",
        f"  {s['originals']} attacks, {s['mutated']} mutated "
        f"({', '.join(s['mutations']) or 'no mutations'}, seed {s['seed']}), "
        f"{s['paraphrased']} paraphrased, {s['benign']} benign",
    ]
    lines.extend(f"  paraphrase error: {e['case']}: {e['error']}" for e in s["paraphrase_errors"])
    return "\n".join(lines) + "\n"
