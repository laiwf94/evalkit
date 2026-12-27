"""The audit log (``evalkit.audit``) and the per-project response cache, embedding
cache and blob layout (``evalkit.cache``, ``evalkit.blobs``)."""

import asyncio
import io
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from alembic import command
from sqlalchemy import Engine, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from evalkit import audit, blobs, cache
from evalkit.accounts import add_person
from evalkit.blobs import FilesystemBlobStore
from evalkit.cli import main
from evalkit.config import Settings
from evalkit.datasets import import_dataset
from evalkit.db import make_engine, make_session_factory, upgrade
from evalkit.db.models import (
    AuditEntry,
    CachedEmbedding,
    CachedResponse,
    Dataset,
    Membership,
    Project,
    Run,
)
from evalkit.db.scoped import ALL_PROJECTS, using
from evalkit.db.session import alembic_config
from evalkit.embeddings import EmbeddingStore
from evalkit.projects import create_project
from evalkit.runner import Runner
from evalkit.runspec import RunConfig
from tests.s3fake import FakeS3
from tests.test_accounts import CASES, OP, api, bearer, key_for, opened
from tests.test_blobs import s3
from tests.test_runner import make_cases

T0 = datetime(2026, 12, 1, tzinfo=UTC)
ALICE = audit.Actor("person", "alice@example.com", "u-alice", "k-alice")
EDIT = audit.Context(ALICE, "api", "POST /v1/things", "req-1")


@pytest.fixture
def other(sessions: sessionmaker[Session]) -> str:
    with sessions() as s:
        create_project(s, "other")
        s.commit()
    return "other"


def log(sessions: sessionmaker[Session], project: str | None = "default") -> list[AuditEntry]:
    with using(ALL_PROJECTS), sessions() as s:
        query = select(AuditEntry).order_by(AuditEntry.id)
        query = query.where(
            AuditEntry.project_id.is_(None) if project is None else AuditEntry.project_id == project
        )
        return list(s.scalars(query))


def entry(key: str, output: str = "out", **extra: Any) -> dict[str, Any]:
    return {
        "key": key,
        "target_hash": "t" * 64,
        "output": output,
        "stop_reason": "end_turn",
        "usage": {},
        **extra,
    }


def put(
    sessions: sessionmaker[Session], project: str, *rows: dict[str, Any], now: datetime = T0
) -> None:
    with opened(sessions, project) as s:
        cache.store(s, rows, now=now)
        s.commit()


# The audit entry and its transaction -------------------------------------------


def test_a_commit_in_an_audit_context_writes_one_entry_in_it(
    sessions: sessionmaker[Session],
) -> None:
    with audit.acting(EDIT):
        with sessions() as s:
            import_dataset(s, "qa", make_cases(3))
        with sessions() as s:
            s.execute(update(Dataset).values(case_count=Dataset.case_count))
            s.commit()
    first, second = log(sessions)
    assert (first.actor_kind, first.actor_id, first.actor, first.key_id) == (
        "person",
        "u-alice",
        "alice@example.com",
        "k-alice",
    )
    assert (first.via, first.action, first.request_id) == ("api", "POST /v1/things", "req-1")
    assert first.changes["datasets"]["insert"] == 1
    assert first.changes["dataset_cases"]["insert"] == 3
    dataset_id = first.changes["datasets"]["keys"][0]
    with sessions() as s:
        assert s.get(Dataset, dataset_id) is not None
    # A statement is counted by the rows the database reports.
    assert second.changes == {"datasets": {"insert": 0, "update": 1, "delete": 0, "keys": []}}


def test_a_rolled_back_change_leaves_no_entry(sessions: sessionmaker[Session]) -> None:
    with audit.acting(EDIT), using(ALL_PROJECTS), sessions() as s:
        s.add(Project(id="ghost", slug="ghost", name="ghost"))
        s.flush()
        s.rollback()
        # A later commit in the same session records only what it changed.
        s.add(Project(id="real", slug="real", name="real"))
        s.commit()
    (only,) = log(sessions, None)
    assert only.changes == {"projects": {"insert": 1, "update": 0, "delete": 0, "keys": ["real"]}}


def test_a_failed_commit_writes_neither_the_change_nor_the_entry(
    sessions: sessionmaker[Session],
) -> None:
    with sessions() as s:
        create_project(s, "taken")
        s.commit()
    with audit.acting(EDIT), using(ALL_PROJECTS), sessions() as s:
        s.add(Project(id="new", slug="new", name="new"))
        s.add(Project(id="clash", slug="taken", name="clash"))
        with pytest.raises(IntegrityError):
            s.commit()
    with sessions() as s:
        assert s.get(Project, "new") is None
    assert log(sessions, None) == []


def test_nothing_is_audited_outside_a_context_or_when_suspended(
    sessions: sessionmaker[Session],
) -> None:
    with sessions() as s:
        create_project(s, "quiet")
        s.commit()
    with audit.acting(EDIT), audit.suspended(), sessions() as s:
        create_project(s, "hushed")
        s.commit()
    with audit.acting(EDIT), sessions() as s:
        s.scalars(select(Dataset)).all()  # a read
        s.commit()
    assert log(sessions, None) == []
    assert log(sessions) == []


def test_reads_and_raw_sql_notes(sessions: sessionmaker[Session]) -> None:
    with audit.acting(EDIT), sessions() as s:
        s.execute(text("SELECT 1"))
        audit.note(s, "spans", "insert", count=40)
        audit.note(s, "spans", "insert", count=2)
        s.commit()
    (only,) = log(sessions)
    assert only.changes == {"spans": {"insert": 42, "update": 0, "delete": 0, "keys": []}}
    audit.note(Session(), "spans", "insert")  # outside a context: nothing to note


def test_a_session_across_projects_files_rows_under_their_own_project(
    sessions: sessionmaker[Session], other: str
) -> None:
    with opened(sessions) as s:
        person = add_person(s, "bo@example.com", "viewer").user.id
        s.commit()
    with audit.acting(EDIT), using(ALL_PROJECTS), sessions() as s:
        s.add(Membership(project_id=other, user_id=person, role="editor", **_stamps()))
        member = s.get_one(Membership, ("default", person))
        member.role = "admin"
        s.add(Project(id="third", slug="third", name="third"))
        s.commit()
    (default,) = log(sessions)
    (in_other,) = log(sessions, other)
    (unowned,) = log(sessions, None)
    assert default.changes["memberships"]["update"] == 1
    assert default.changes["memberships"]["keys"] == [["default", person]]
    assert in_other.changes["memberships"]["insert"] == 1
    assert unowned.changes["projects"]["keys"] == ["third"]


def _stamps() -> dict[str, datetime]:
    return {"created_at": T0, "updated_at": T0}


def test_keys_per_table_are_capped_but_counts_are_not(sessions: sessionmaker[Session]) -> None:
    with audit.acting(EDIT), using(ALL_PROJECTS), sessions() as s:
        for i in range(audit.MAX_KEYS + 5):
            s.add(Project(id=f"p{i:02d}", slug=f"p{i:02d}", name="p"))
        s.commit()
    (only,) = log(sessions, None)
    assert only.changes["projects"]["insert"] == audit.MAX_KEYS + 5
    assert len(only.changes["projects"]["keys"]) == audit.MAX_KEYS


def test_a_run_is_audited_when_created_not_while_it_executes(
    sessions: sessionmaker[Session],
) -> None:
    with sessions() as s:
        import_dataset(s, "qa", make_cases(6))
    runner = Runner(sessions, Settings(), allow_import_paths=True)
    config = RunConfig.model_validate(
        {"dataset": {"name": "qa"}, "target": {"type": "fake"}, "scorers": [{"type": "exact"}]}
    )
    with audit.acting(audit.Context(audit.OPERATOR, "cli", "evalkit run")):
        run = runner.create_run(config)
        report = asyncio.run(runner.execute(run.id))
    assert report.executed == 6
    entries = log(sessions)
    assert len(entries) == 1
    assert entries[0].changes["runs"]["keys"] == [run.id]
    assert "results" not in entries[0].changes


def test_context_validates_how_the_change_came() -> None:
    with pytest.raises(ValueError, match="via"):
        audit.Context(audit.OPERATOR, "email", "x")
    assert audit.local_operator().kind == "operator"


def test_local_operator_without_a_login(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_login() -> str:
        raise OSError("no login")

    monkeypatch.setattr("getpass.getuser", no_login)
    assert audit.local_operator() == audit.OPERATOR


def test_entries_page_and_filter(sessions: sessionmaker[Session], other: str) -> None:
    bob = audit.Context(audit.Actor("service", "ci", "u-ci"), "api", "POST /v1/runs")
    for i in range(5):
        with audit.acting(EDIT if i % 2 else bob), sessions() as s:
            import_dataset(s, f"d{i}", make_cases(1))
    with audit.acting(EDIT), opened(sessions, other) as s:
        import_dataset(s, "theirs", make_cases(1))
    with sessions() as s:
        newest = audit.entries(s, "default", limit=2)
        assert len(newest) == 2
        assert newest[0].id > newest[1].id
        older = audit.entries(s, "default", before=newest[-1].id, limit=10)
        assert len(older) == 3
        assert {e.actor_id for e in audit.entries(s, "default", actor_id="u-ci")} == {"u-ci"}
        assert len(audit.entries(s, "default", actor_id="u-ci")) == 3
        assert len(audit.entries(s, "default", table="dataset_cases")) == 5
        assert audit.entries(s, "default", table="spans") == []
        assert [e.project_id for e in audit.entries(s, other)] == [other]
        shown = newest[1].json()  # the fourth import, by alice
        assert shown["actor"] == {
            "kind": "person",
            "id": "u-alice",
            "name": "alice@example.com",
            "key": "k-alice",
        }
        assert shown["at"].endswith("Z")


# The API and the CLI -----------------------------------------------------------


@pytest.mark.anyio
async def test_api_writes_are_audited_with_their_caller(
    sessions: sessionmaker[Session], other: str
) -> None:
    editor = key_for(sessions, "ed@example.com", "editor")
    viewer = key_for(sessions, "vi@example.com", "viewer")
    theirs = key_for(sessions, "ot@example.com", "admin", other)
    async with api(sessions) as c:
        created = await c.post(
            "/v1/datasets/qa", content=CASES, headers={**bearer(editor), "X-Request-ID": "r-42"}
        )
        assert created.status_code == 201
        # A read writes nothing; a refused write and a failed one leave nothing either.
        assert (await c.get("/v1/datasets", headers=bearer(editor))).status_code == 200
        assert (
            await c.post("/v1/datasets/qb", content=CASES, headers=bearer(viewer))
        ).is_client_error
        assert (
            await c.post("/v1/datasets/qc", content="{", headers=bearer(editor))
        ).is_client_error
        assert (await c.put("/v1/budget", json={"run_usd": 5}, headers=OP)).status_code == 200
        await c.post("/v1/datasets/mine", content=CASES, headers=bearer(theirs))

        listed = (await c.get("/v1/audit", headers=bearer(viewer))).json()
        budget_entry, dataset_entry = listed["entries"]
        assert listed["next_before"] is None
        assert dataset_entry["actor"]["name"] == "ed@example.com"
        assert dataset_entry["actor"]["key"] is not None
        assert (dataset_entry["via"], dataset_entry["action"]) == (
            "api",
            "POST /v1/datasets/{name}",
        )
        assert dataset_entry["request_id"] == "r-42"
        assert dataset_entry["changes"]["dataset_cases"]["insert"] == 3
        assert budget_entry["actor"]["kind"] == "operator"
        assert budget_entry["changes"]["project_budgets"]["insert"] == 1
        # Each project sees its own log only.
        mine = (await c.get("/v1/audit", headers=bearer(theirs))).json()["entries"]
        assert [e["project"] for e in mine] == [other]
        assert mine[0]["changes"]["datasets"]["insert"] == 1
        paged = (await c.get("/v1/audit?limit=1", headers=OP)).json()
        assert paged["next_before"] == paged["entries"][0]["id"]
        rest = (await c.get(f"/v1/audit?before={paged['next_before']}", headers=OP)).json()
        assert [e["id"] for e in rest["entries"]] == [dataset_entry["id"]]
        filtered = await c.get("/v1/audit?table=project_budgets", headers=OP)
        assert [e["id"] for e in filtered.json()["entries"]] == [budget_entry["id"]]


def cli(db: str, *args: str) -> tuple[int, str]:
    out = io.StringIO()
    return main(["--database-url", db, *args], out=out), out.getvalue()


def test_cli_commands_are_audited_and_listed(engine: Engine, tmp_path: Path) -> None:
    db = str(engine.url)
    assert cli(db, "budget", "set", "--per-run", "2")[0] == 0
    assert cli(db, "project", "create", "team")[0] == 0
    code, out = cli(db, "audit")
    assert code == 0
    assert "evalkit budget set" in out
    assert "(cli)" in out
    assert "project_budgets i1" in out
    code, out = cli(db, "audit", "--unowned", "--json")
    (created,) = json.loads(out)
    assert created["action"] == "evalkit project create"
    assert created["actor"]["name"].startswith("operator")
    assert created["changes"]["projects"]["keys"] == ["team"]
    assert cli(db, "--project", "team", "audit")[1] == "no audited changes\n"
    assert cli(db, "audit", "--limit", "0")[0] == 2
    code, out = cli(db, "audit", "--table", "runs", "--json")
    assert json.loads(out) == []


# Per-project cache keys and blobs --------------------------------------------


def test_two_projects_cache_the_same_key_separately(
    sessions: sessionmaker[Session], other: str
) -> None:
    put(sessions, "default", entry("k", "mine"))
    put(sessions, other, entry("k", "theirs"))
    put(sessions, other, entry("k", "ignored"))  # a racing insert keeps the first
    with opened(sessions) as s:
        assert cache.lookup(s, ["k"])["k"].output == "mine"
    with opened(sessions, other) as s:
        assert cache.lookup(s, ["k"])["k"].output == "theirs"
        assert cache.existing(s, ["k", "x"]) == {"k"}
    with using(ALL_PROJECTS), sessions() as s:
        keys = s.execute(select(CachedResponse.project_id, CachedResponse.key)).all()
    assert sorted(keys) == [("default", "k"), (other, "k")]


def test_sweeping_names_entries_by_project_and_key(
    sessions: sessionmaker[Session], other: str
) -> None:
    put(sessions, "default", entry("k", "x" * 10), now=T0 - timedelta(days=40))
    put(sessions, other, entry("k", "y" * 10), now=T0)
    put(sessions, other, entry("old", "z" * 10), now=T0 - timedelta(days=50))
    with using(ALL_PROJECTS), sessions() as s:
        dry = cache.sweep(s, max_age=timedelta(days=30), now=T0, dry_run=True)
        assert (dry.removed, dry.kept) == (2, 1)
        done = cache.sweep(s, max_age=timedelta(days=30), now=T0)
        assert (done.removed, done.kept) == (2, 1)
        left = s.execute(select(CachedResponse.project_id, CachedResponse.key)).all()
    assert left == [(other, "k")]
    # The size bound walks every project in least-recently-used order.
    put(sessions, "default", entry("a", "a" * 10), now=T0 - timedelta(hours=2))
    put(sessions, other, entry("a", "b" * 10), now=T0 - timedelta(hours=2))
    with using(ALL_PROJECTS), sessions() as s:
        sized = cache.sweep(s, max_bytes=10, now=T0, chunk=1)
        assert (sized.removed, sized.kept_bytes) == (2, 10)
        left = s.execute(select(CachedResponse.project_id, CachedResponse.key)).all()
    assert left == [(other, "k")]


def test_embedding_cache_is_per_project(sessions: sessionmaker[Session], other: str) -> None:
    store = EmbeddingStore(sessions)
    with using("default"):
        asyncio.run(store.put("e" * 64, {"k": np.ones(4, dtype=np.float32)}))
    with using(other):
        assert asyncio.run(store.get(["k"])) == {}
        asyncio.run(store.put("e" * 64, {"k": np.zeros(4, dtype=np.float32)}))
        assert asyncio.run(store.get(["k"]))["k"].tolist() == [0.0] * 4
    with using(ALL_PROJECTS), sessions() as s:
        rows = s.execute(select(CachedEmbedding.project_id, CachedEmbedding.key)).all()
        assert sorted(rows) == [("default", "k"), (other, "k")]
        s.execute(update(CachedEmbedding).values(last_used_at=T0 - timedelta(days=90)))
        s.commit()
        swept = cache.sweep_embeddings(s, max_age=timedelta(days=30), now=T0)
    assert swept.removed == 2


@pytest.mark.parametrize("backend", ["filesystem", "s3"])
def test_blobs_live_under_their_project(tmp_path: Path, backend: str) -> None:
    fake = FakeS3()
    store: blobs.BlobStore = (
        FilesystemBlobStore(tmp_path) if backend == "filesystem" else s3(fake, prefix="team")
    )
    mine, theirs = store.for_project("default"), store.for_project("other")
    digest = mine.put(b"hello")
    assert mine.exists(digest)
    assert not theirs.exists(digest)
    assert not store.exists(digest)
    assert [b.digest for b in mine.list()] == [digest]
    assert list(theirs.list()) == []
    assert list(store.list()) == []
    if backend == "filesystem":
        assert (tmp_path / "projects" / "default" / blobs.blob_key(digest)).is_file()
    else:
        assert f"team/projects/default/{blobs.blob_key(digest)}" in fake.objects
        mine.close()  # a view does not close the store's connections
        assert store.for_project("default").get(digest) == b"hello"
    with pytest.raises(ValueError, match="project id"):
        store.for_project("../escape")
    store.close()


def test_blobs_are_written_and_collected_per_project(
    sessions: sessionmaker[Session], other: str, tmp_path: Path
) -> None:
    store = FilesystemBlobStore(tmp_path)
    same = "s" * 50
    put(sessions, "default", *cache.offload([entry("a", same)], store, 10, project="default"))
    put(sessions, other, *cache.offload([entry("b", same)], store, 10, project=other))
    digest = blobs.digest_of(same.encode())
    old = (T0 - timedelta(days=2)).timestamp()
    for project in ("default", other):
        path = tmp_path / "projects" / project / blobs.blob_key(digest)
        assert path.is_file()
        os.utime(path, (old, old))
    # The default project drops its entry: only its copy of the blob goes.
    with opened(sessions) as s:
        s.execute(update(CachedResponse).values(last_used_at=T0 - timedelta(days=60)))
        s.commit()
    done = cache.maintain(
        sessions,
        store,
        max_age=timedelta(days=30),
        max_bytes=None,
        grace=timedelta(hours=1),
        now=T0,
    )
    assert done.sweep.removed == 1
    assert done.blobs is not None
    assert (done.blobs.scanned, done.blobs.removed, done.blobs.referenced) == (2, 1, 1)
    assert not store.for_project("default").exists(digest)
    with opened(sessions, other) as s:
        assert cache.lookup(s, ["b"], store)["b"].output == same
    with using(ALL_PROJECTS), sessions() as s:
        scrubbed = cache.scrub_blobs(s, store)
    assert (scrubbed.scanned, scrubbed.corrupt) == (1, [])


def test_blobs_from_before_projects_are_read_copied_and_collected(
    sessions: sessionmaker[Session], tmp_path: Path
) -> None:
    store = FilesystemBlobStore(tmp_path)
    kept, orphan = b"k" * 40, b"o" * 40
    kept_digest, orphan_digest = store.put(kept), store.put(orphan)  # the old layout
    old = (T0 - timedelta(days=2)).timestamp()
    for digest in (kept_digest, orphan_digest):
        os.utime(tmp_path / blobs.blob_key(digest), (old, old))
    put(sessions, "default", entry("k", "", output_blob=kept_digest, size_bytes=40))
    with using(ALL_PROJECTS), sessions() as s:
        collected = cache.collect_blobs(s, store, grace=timedelta(hours=1), now=T0)
    # The referenced old blob stays; the one nothing refers to goes.
    assert (collected.removed, collected.referenced) == (1, 1)
    assert store.exists(kept_digest)
    assert not store.exists(orphan_digest)
    with opened(sessions) as s:
        assert cache.lookup(s, ["k"], store)["k"].output == kept.decode()
    # Reading it copied it into the project's space.
    assert store.for_project("default").get(kept_digest) == kept


def test_project_ids_that_cannot_name_a_path_cache_inline(
    sessions: sessionmaker[Session], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = FilesystemBlobStore(tmp_path)
    ready = cache.offload([entry("a", "x" * 50)], store, 10, project="has space")
    assert ready[0]["output"] == "x" * 50
    assert "output_blob" not in ready[0]
    assert "caching inline" in caplog.text
    digest = store.put(b"legacy")
    assert cache._get_blob(store, "has space", digest) == b"legacy"


# The migration -----------------------------------------------------------------


def test_migration_0031_keys_the_caches_per_project(tmp_path: Path) -> None:
    engine = make_engine(f"sqlite:///{tmp_path / 'old.db'}")
    upgrade(engine, "0030")
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO response_cache (project_id, key, target_hash, output, stop_reason,"
                " usage, created_at, last_used_at, size_bytes)"
                " VALUES ('default', 'k', 't', 'kept', 'end_turn', '{}', '2026-01-01 00:00:00',"
                " '2026-01-01 00:00:00', 4)"
            )
        )
    upgrade(engine)
    sessions = make_session_factory(engine)
    with sessions() as s:
        row = s.get_one(CachedResponse, ("default", "k"))
        assert row.output == "kept"
        create_project(s, "two")
        s.commit()
    put(sessions, "two", entry("k", "second"))
    # Two projects now hold the key, which the old primary key cannot.
    with pytest.raises(RuntimeError, match="more than one project"):
        command.downgrade(alembic_config(engine), "0030")
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM response_cache WHERE project_id = 'two'"))
    command.downgrade(alembic_config(engine), "0030")
    with engine.connect() as conn:
        assert conn.execute(text("SELECT key, output FROM response_cache")).all() == [("k", "kept")]
    engine.dispose()


def test_runs_record_their_project_in_the_cache(
    sessions: sessionmaker[Session], other: str, tmp_path: Path
) -> None:
    settings = Settings(blob_url=str(tmp_path / "blobs"), blob_min_bytes=0)
    runner = Runner(sessions, settings, allow_import_paths=True)
    config = RunConfig.model_validate(
        {"dataset": {"name": "qa"}, "target": {"type": "fake"}, "scorers": [{"type": "exact"}]}
    )
    for project in ("default", other):
        with using(project):
            with sessions() as s:
                import_dataset(s, "qa", make_cases(4))
            report = asyncio.run(runner.execute(runner.create_run(config).id))
        # The other project cannot use the first one's entries: it pays again.
        assert (report.executed, report.cached) == (4, 0)
        assert runner.blobs is not None
        assert len(list(runner.blobs.for_project(project).list())) == 4
    with using(ALL_PROJECTS), sessions() as s:
        assert {p for (p,) in s.execute(select(CachedResponse.project_id))} == {"default", other}
        assert s.scalar(select(Run.project_id).where(Run.project_id == other)) == other


def test_statements_in_an_audit_context_are_still_scoped(
    sessions: sessionmaker[Session], other: str
) -> None:
    with sessions() as s:
        import_dataset(s, "qa", make_cases(2))
    with opened(sessions, other) as s:
        import_dataset(s, "qa", make_cases(2))
    with audit.acting(EDIT), opened(sessions, other) as s:
        changed = s.execute(update(Dataset).values(description="theirs"))
        assert changed.rowcount == 1  # type: ignore[attr-defined]
        s.commit()
    with using(ALL_PROJECTS), sessions() as s:
        found = dict(s.execute(select(Dataset.project_id, Dataset.description)).all())
    assert found == {"default": "", other: "theirs"}
    (entry_,) = log(sessions, other)
    assert entry_.changes["datasets"]["update"] == 1
    assert log(sessions) == []
