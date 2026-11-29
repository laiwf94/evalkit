"""Every kind of dataset writer at once: people editing cases, a generation's
drafts being approved, failure clusters being saved as tags, and a case being
deleted, all from the same version and released together by a barrier.

Each writer works the way a client does: on a conflict it starts again from
the newest version. The checks are that no write is lost (an expected-answer
edit and a cluster tag on the same case both survive), that the versions form
one chain with each parent the version before, that each version records
exactly one writer's change, and that every approved draft points at a
version that holds it. The same scenario runs on PostgreSQL in
tests/e2e/test_dataset_edit_races.py.
"""

from __future__ import annotations

import asyncio
import itertools
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest
from sqlalchemy.orm import Session, sessionmaker

from evalkit.clusters import Cluster, ClusterReport, Member, save_tags
from evalkit.dataset_edits import DatasetEdit, apply_edit, diff_versions, lineage
from evalkit.datasets import Case, get_dataset, import_dataset, load_cases
from evalkit.errors import ConflictError
from evalkit.generate import approve, generate, list_drafts
from tests.fake_anthropic import FakeAnthropic
from tests.test_generate import DOCS, EXISTING, SPEC, generator, scripted

EDITORS = 6
TOPICS = ("refund", "shipping", "account", "billing")
# Cluster tags go on c00-c02, which editors also change, and on c10-c19.
TAGGED = {f"c{i:02d}": "cluster:refund-amounts-wrong" for i in range(3)} | {
    f"c{i:02d}": "cluster:late-parcels" for i in range(10, 20)
}
DELETED = "c39"


def seed_cases() -> list[Case]:
    return [*EXISTING] + [
        Case(
            id=f"c{i:02d}",
            input={"question": f"case {i}: a {TOPICS[i % 4]} question numbered {i * 7919}"},
            expected=f"answer {i}",
            tags=(TOPICS[i % 4],),
        )
        for i in range(40)
    ]


def cluster_report(dataset: str, version: int) -> ClusterReport:
    """A clustering of a candidate run's failures, as ``cluster_failures`` builds it."""
    groups: dict[str, list[str]] = {}
    for case_id, tag in TAGGED.items():
        groups.setdefault(tag, []).append(case_id)
    clusters = [
        Cluster(
            index=i,
            name=tag.removeprefix("cluster:"),
            description="",
            tag=tag,
            terms=[],
            named_by="terms",
            candidate=len(ids),
            baseline=None,
            change=None,
            cohesion=1.0,
            new_failures=[],
            fixed=[],
            typical=ids[:3],
            members=[Member(c, "candidate", 1.0, {"exact": 0.0}, False) for c in ids],
        )
        for i, (tag, ids) in enumerate(groups.items())
    ]
    return ClusterReport(
        run_id="run-candidate",
        label="candidate",
        baseline_id=None,
        baseline_label=None,
        dataset=dataset,
        dataset_version=version,
        metrics=["exact"],
        cases=len(seed_cases()),
        failing=len(TAGGED),
        baseline_failing=None,
        clustered=len(TAGGED),
        left_out=0,
        k=len(clusters),
        chosen_by="given",
        silhouette=None,
        tried={},
        clusters=clusters,
        embedder={},
        namer=None,
        embed_requests=0,
        embedded=0,
        cached_texts=0,
        name_calls=0,
        cached_name_calls=0,
        input_tokens=0,
        output_tokens=0,
        cost_usd=0.0,
    )


def until_done(fn: Callable[[], Any], conflicts: list[int], attempts: int = 200) -> Any:
    """Retry ``fn`` on a conflict, as a client would, counting the conflicts."""
    for _ in range(attempts):
        try:
            return fn()
        except ConflictError:
            conflicts.append(1)
    raise AssertionError(f"gave up after {attempts} conflicts")


@dataclass
class Outcome:
    name: str
    generation: str
    approved: list[str]
    errors: list[BaseException]
    # Conflicts the writers retried (the internal retries of approve and
    # save_tags are not counted).
    conflicts: int


def race_every_writer(sessions: sessionmaker[Session]) -> Outcome:
    """Seed a dataset and a generation, then let every writer go at once."""
    name = f"support-{uuid.uuid4().hex[:8]}"
    with sessions() as s:
        base = import_dataset(s, name, seed_cases())[0]
    fake = FakeAnthropic()
    fake.default = scripted()
    spec = SPEC.model_copy(update={"dataset": name})
    gid = asyncio.run(generate(sessions, spec, generator(fake, spec), documents=DOCS)).id
    with sessions() as s:
        pending = [d.id for d in list_drafts(s, gid, "pending")]
    assert len(pending) == 4
    report = cluster_report(name, base.version)

    def editor(i: int) -> Callable[[Session], Any]:
        def write(s: Session) -> Any:
            body = {"base": get_dataset(s, name).content_hash}
            body["update"] = [{"id": f"c{i:02d}", "expected": f"edited by {i}"}]  # type: ignore[assignment]
            return apply_edit(s, name, DatasetEdit.model_validate(body))

        return write

    def deleter(s: Session) -> Any:
        body = {"base": get_dataset(s, name).content_hash, "delete": [DELETED]}
        return apply_edit(s, name, DatasetEdit.model_validate(body))

    writers: list[Callable[[Session], Any]] = [
        *(editor(i) for i in range(EDITORS)),
        lambda s: approve(s, gid, note="reviewed"),
        lambda s: save_tags(s, report),
        deleter,
    ]
    barrier = threading.Barrier(len(writers))
    results: list[Any] = [None] * len(writers)
    errors: list[BaseException] = []
    conflicts: list[int] = []

    def work(i: int) -> None:
        barrier.wait()
        try:

            def once() -> Any:
                with sessions() as s:
                    return writers[i](s)

            results[i] = until_done(once, conflicts)
        except BaseException as exc:  # pragma: no cover - reported by the caller
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(len(writers))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert not any(t.is_alive() for t in threads), "a writer hung"
    return Outcome(name, gid, list(results[EDITORS].approved), errors, len(conflicts))


def check_nothing_was_lost(sessions: sessionmaker[Session], out: Outcome) -> None:
    assert out.errors == []
    assert len(out.approved) == 4
    with sessions() as s:
        final = {c.id: c for c in load_cases(s, get_dataset(s, out.name))}
        # Every editor's change is there.
        for i in range(EDITORS):
            assert final[f"c{i:02d}"].expected == f"edited by {i}"
        # Every cluster tag is there, after the case's own tag, on cases editors
        # changed too.
        for case_id, tag in TAGGED.items():
            assert final[case_id].tags == (TOPICS[int(case_id[1:]) % 4], tag)
        untouched = [c for c in final.values() if c.id not in TAGGED]
        assert all(not t.startswith("cluster:") for c in untouched for t in c.tags)
        # The approved drafts are in, and the deleted case is gone.
        assert set(out.approved) <= set(final)
        assert DELETED not in final
        assert len(final) == len(seed_cases()) + 4 - 1

        # One chain: versions 1..10, each the child of the one before, each
        # recording one writer's change.
        chain = list(reversed(lineage(s, out.name)))
        assert [v.version for v in chain] == list(range(1, EDITORS + 5))
        assert [v.parent_version for v in chain] == [None, *range(1, EDITORS + 4)]
        changes = sorted((v.added, v.changed, v.removed) for v in chain[1:])
        assert changes == sorted(
            [(0, 1, 0)] * EDITORS + [(4, 0, 0), (0, len(TAGGED), 0), (0, 0, 1)]
        )
        for before, after in itertools.pairwise(chain):
            diff = diff_versions(s, out.name, before.version, after.version)
            assert (len(diff.added), len(diff.changed), len(diff.removed)) == (
                after.added,
                after.changed,
                after.removed,
            )

        # Each approved draft points at a version that holds it, and so do all
        # the versions after that one.
        approved = list_drafts(s, out.generation, "approved")
        assert {d.id for d in approved} == set(out.approved)
        (at,) = {d.dataset_version for d in approved}
        assert at is not None
        for v in range(at, EDITORS + 5):
            ids = {c.id for c in load_cases(s, get_dataset(s, out.name, v))}
            assert set(out.approved) <= ids
        assert not set(out.approved) & {
            c.id for c in load_cases(s, get_dataset(s, out.name, at - 1))
        }


@pytest.mark.parametrize("round_", range(3))
def test_every_kind_of_writer_at_once_loses_nothing(
    sessions: sessionmaker[Session], round_: int
) -> None:
    out = race_every_writer(sessions)
    # The writers really did collide (17 to 27 retried conflicts when measured).
    assert out.conflicts > 0
    check_nothing_was_lost(sessions, out)
