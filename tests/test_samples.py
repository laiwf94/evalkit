"""Repeated sampling in runs: ``samples = N`` executes every case N times, each
sample its own lease, result row and cache entry."""

import asyncio
import json
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pytest
from alembic import command
from pydantic import ValidationError
from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session, sessionmaker

from evalkit import aggregates, cache
from evalkit.config import Settings
from evalkit.datasets import Case, canonical_json, import_dataset, sha256_hex
from evalkit.db import make_session_factory, upgrade
from evalkit.db.models import (
    CachedResponse,
    CaseLease,
    Dataset,
    Result,
    ResultStage,
    ResultStep,
    ResultTurn,
    Run,
)
from evalkit.db.session import alembic_config
from evalkit.errors import InvalidInputError
from evalkit.gate_run import gate_run
from evalkit.report import compare_runs, summarize
from evalkit.runner import CaseResult, Runner, batch_custom_id
from evalkit.runspec import RunConfig, RunOptions
from evalkit.sequential import random_order
from evalkit.targets import Stage, Step, Target, Turn, Usage
from evalkit.targets.base import current_sample, sample_salt, sampling
from evalkit.targets.conversation import turn_key
from evalkit.targets.fake import FakeTarget
from evalkit.targets.retrieval import retrieval_key
from evalkit.targets.specs import FakeTargetSpec, target_hash
from evalkit.tools.loop import step_key
from tests.test_batch import FakeBatchApi
from tests.test_runner import CountingFactory, Tracking

N_CASES = 30


def make_cases(n: int = N_CASES) -> list[Case]:
    return [Case(id=f"c{i:03d}", input={"q": f"q{i}"}, expected=f"a{i}") for i in range(n)]


@pytest.fixture
def dataset(sessions: sessionmaker[Session]) -> str:
    with sessions() as s:
        import_dataset(s, "qa", make_cases())
    return "qa"


def config(samples: int = 3, **target: Any) -> RunConfig:
    options = target.pop("options", {})
    return RunConfig.model_validate(
        {
            "label": target.pop("label", "sampled"),
            "dataset": {"name": "qa"},
            "target": {"type": "fake", **target},
            "scorers": [{"type": "exact"}],
            "options": {"concurrency": 4, "samples": samples, **options},
        }
    )


def runner(sessions: sessionmaker[Session], **kw: Any) -> Runner:
    return Runner(sessions, Settings.from_env({}), **kw)


def units(sessions: sessionmaker[Session], run_id: str) -> list[tuple[str, int]]:
    with sessions() as s:
        rows = s.execute(select(Result.case_id, Result.sample).where(Result.run_id == run_id)).all()
    return [(c, n) for c, n in rows]


def per_case_means(sessions: sessionmaker[Session], run_id: str) -> dict[str, float]:
    by_case: dict[str, list[float]] = defaultdict(list)
    with sessions() as s:
        for case_id, scores in s.execute(
            select(Result.case_id, Result.scores).where(Result.run_id == run_id)
        ):
            by_case[case_id].append(scores["exact"]["value"])
    return {c: sum(v) / len(v) for c, v in by_case.items()}


# Options and keys ----------------------------------------------------------


def test_samples_option_defaults_to_one_and_is_bounded() -> None:
    assert RunOptions().samples == 1
    assert RunOptions(samples=100).samples == 100
    for bad in (0, -1, 101):
        with pytest.raises(ValidationError):
            RunOptions(samples=bad)


def test_sampling_sets_the_index_for_the_block_and_its_tasks() -> None:
    assert current_sample() == 0

    async def inside() -> list[int]:
        seen = [current_sample()]
        with sampling(4):
            seen.append(current_sample())
            # A task started inside the block inherits the index.
            seen.append(await asyncio.create_task(asyncio.sleep(0, current_sample())))
            with sampling(0):
                seen.append(current_sample())
            seen.append(current_sample())
        seen.append(current_sample())
        return seen

    assert asyncio.run(inside()) == [0, 4, 4, 0, 4, 0]
    with pytest.raises(ValueError, match="never negative"), sampling(-1):
        pass
    with pytest.raises(RuntimeError), sampling(2):
        raise RuntimeError
    assert current_sample() == 0


def test_sample_zero_keeps_every_key_and_later_samples_get_their_own() -> None:
    h, fp, payload = "t" * 64, "fp", {"q": "hello"}
    # The keys a run without samples has always used.
    legacy = {
        "case": sha256_hex(canonical_json([h, payload, fp])),
        "turn": sha256_hex(canonical_json(["turn", "assistant", h, payload, fp])),
        "retrieval": sha256_hex(canonical_json(["retrieval", h, payload, fp])),
        "step": sha256_hex(canonical_json(["agent-step", h, [], fp])),
    }

    def keys(sample: int) -> dict[str, str]:
        with sampling(sample):
            return {
                "case": cache.cache_key(h, payload, fp, sample),
                "turn": turn_key("assistant", h, payload, fp),
                "retrieval": retrieval_key(h, payload, fp),
                "step": step_key(h, [], fp),
            }

    assert keys(0) == legacy
    assert sample_salt(["x"]) == ["x"]
    first, second = keys(1), keys(2)
    for name, key in legacy.items():
        assert len({key, first[name], second[name]}) == 3, name
    with sampling(3):
        assert sample_salt(["x"]) == ["x", ["sample", 3]]


def test_batch_ids_differ_per_sample() -> None:
    assert batch_custom_id("case 1") == batch_custom_id("case 1", 0)
    ids = {batch_custom_id("case 1", s) for s in range(5)}
    assert len(ids) == 5
    assert all(len(i) <= 64 and i.isalnum() for i in ids)


def test_fake_target_sample_noise() -> None:
    plain = FakeTargetSpec(type="fake", accuracy=0.5, seed=3)
    # Without noise the identity is the one it had before samples existed.
    dumped = plain.model_dump(mode="json")
    del dumped["sample_noise"]
    assert target_hash(plain) == sha256_hex(canonical_json({"spec": dumped, "extra": None}))
    noisy = plain.model_copy(update={"sample_noise": 1.0})
    assert target_hash(noisy) != target_hash(plain)
    cases = make_cases(200)

    async def answers(spec: FakeTargetSpec, sample: int) -> list[str]:
        target = FakeTarget(spec)
        with sampling(sample):
            return [(await target.generate(c)).text for c in cases]

    base = asyncio.run(answers(plain, 0))
    # No noise: every sample answers like the first.
    assert asyncio.run(answers(plain, 1)) == base
    # Full noise: sample 0 is unchanged, later samples redraw independently.
    assert asyncio.run(answers(noisy, 0)) == base
    redrawn = asyncio.run(answers(noisy, 1))
    changed = sum(a != b for a, b in zip(base, redrawn, strict=True))
    assert 60 < changed < 140  # about half of the cases flip at accuracy 0.5
    right = sum(text == c.expected for text, c in zip(redrawn, cases, strict=True))
    assert 70 < right < 130


def test_result_rows_carry_the_sample() -> None:
    result = CaseResult(
        case_id="c1",
        status="ok",
        sample=2,
        turns=(Turn(index=1, role="assistant", content="hi", usage=Usage()),),
        steps=(Step(index=0, kind="model", text="ok"),),
        stages=(Stage(index=0, name="generation", output="ok"),),
    )
    assert result.unit == ("c1", 2)
    assert result.row("r")["sample"] == 2
    for rows in (result.turn_rows("r"), result.step_rows("r"), result.stage_rows("r")):
        assert [r["sample"] for r in rows] == [2]


# Execution ------------------------------------------------------------------


def test_a_sampled_run_executes_every_case_and_sample_once(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    factory = CountingFactory()
    r = runner(sessions, target_factory=factory)
    run = r.create_run(config(accuracy=0.6, sample_noise=1.0, seed=7))
    report = asyncio.run(r.execute(run.id))
    assert (report.status, report.executed, report.cached) == ("completed", 90, 0)
    assert factory.calls == 90
    done = units(sessions, run.id)
    assert sorted(done) == sorted((c.id, s) for c in make_cases() for s in range(3))
    means = per_case_means(sessions, run.id)
    # The noise makes some cases disagree with themselves.
    assert any(0 < m < 1 for m in means.values())
    with sessions() as s:
        summary = summarize(s, run.id, resamples=300)
        stored = s.get_one(Run, run.id)
        arrays = aggregates.load_scores(s, stored, ["exact"])
        verified = aggregates.verify(s, run.id)
    assert (summary.samples, summary.cases_total, summary.completed, summary.ok) == (3, 30, 90, 90)
    (exact,) = summary.metrics
    # Scores are averaged per case before cases are compared.
    assert exact.n == N_CASES
    assert exact.mean == pytest.approx(float(np.mean(list(means.values()))))
    expected = np.array([means[c.id] for c in make_cases()])
    assert np.allclose(arrays["exact"], expected)
    assert verified.ok, verified.problems


def test_leases_cover_every_case_before_any_second_sample(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    r = runner(sessions)
    ordered = r.create_run(config(samples=2))
    shuffled = r.create_run(config(samples=2, options={"order": "random", "seed": 11}))
    for run in (ordered, shuffled):
        asyncio.run(r.execute(run.id))
    ids = [c.id for c in make_cases()]

    def lease_order(run_id: str) -> list[tuple[str, int]]:
        with sessions() as s:
            rows = s.execute(
                select(CaseLease.case_id, CaseLease.sample)
                .where(CaseLease.run_id == run_id)
                .order_by(CaseLease.position)
            ).all()
        return [(c, n) for c, n in rows]

    assert lease_order(ordered.id) == [(c, s) for s in range(2) for c in ids]
    # A random order is one permutation of the cases, the same for every sample.
    permuted = random_order(ids, 11)
    assert lease_order(shuffled.id) == [(c, s) for s in range(2) for c in permuted]


def test_samples_have_their_own_cache_entries(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    factory = CountingFactory()
    r = runner(sessions, target_factory=factory)
    first = r.create_run(config(sample_noise=1.0, accuracy=0.5))
    asyncio.run(r.execute(first.id))
    with sessions() as s:
        assert s.scalar(select(func.count()).select_from(CachedResponse)) == 90
    # The same run again is answered from the cache, sample by sample.
    again = r.create_run(config(sample_noise=1.0, accuracy=0.5))
    report = asyncio.run(r.execute(again.id))
    assert (report.executed, report.cached) == (0, 90)
    assert per_case_means(sessions, again.id) == per_case_means(sessions, first.id)
    # One sample per case reuses the first sample's entries...
    single = r.create_run(config(samples=1, sample_noise=1.0, accuracy=0.5))
    assert asyncio.run(r.execute(single.id)).cached == 30
    # ...and more samples pay only for the new ones.
    more = r.create_run(config(samples=4, sample_noise=1.0, accuracy=0.5))
    report = asyncio.run(r.execute(more.id))
    assert (report.executed, report.cached) == (30, 90)
    assert factory.calls == 120
    with sessions() as s:
        outputs = dict(
            s.execute(
                select(Result.sample, func.count(func.distinct(Result.output)))
                .where(Result.run_id == more.id)
                .group_by(Result.sample)
            ).all()
        )
    assert set(outputs) == {0, 1, 2, 3}


def test_a_resumed_sampled_run_skips_the_samples_already_saved(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    holder: dict[str, Runner] = {}
    run_ids: list[str] = []

    class Draining(Tracking):
        """Drains the run on its 10th call, while that call is in flight."""

        async def generate(self, case: Case) -> Any:
            if self.calls == 9 and run_ids:
                holder["runner"].request_drain(run_ids[0])
            return await super().generate(case)

    class Factory(CountingFactory):
        def __call__(self, spec: Any) -> Target:
            target = Draining(spec)
            self.targets.append(target)
            return target

    factory = Factory()
    r = holder["runner"] = runner(sessions, target_factory=factory)
    run = r.create_run(config(options={"use_cache": False}))
    run_ids.append(run.id)
    report = asyncio.run(r.execute(run.id))
    assert report.status == "interrupted"
    saved = units(sessions, run.id)
    # Calls in flight when the drain began were finished and saved.
    assert len(saved) == factory.calls
    assert 10 <= len(saved) < 90
    run_ids.clear()
    resumed = asyncio.run(r.execute(run.id))
    assert resumed.status == "completed"
    assert resumed.skipped == len(saved)
    done = units(sessions, run.id)
    assert len(done) == len(set(done)) == 90
    assert factory.calls == 90


def test_two_runners_share_a_sampled_run(sessions: sessionmaker[Session], dataset: str) -> None:
    factory = CountingFactory()
    a = runner(sessions, target_factory=factory)
    b = runner(sessions, target_factory=factory)
    run = a.create_run(config(samples=4, latency_ms=1, options={"use_cache": False}))

    async def both() -> None:
        await asyncio.gather(a.execute(run.id), b.execute(run.id))

    asyncio.run(both())
    done = units(sessions, run.id)
    assert len(done) == len(set(done)) == 120
    assert factory.calls == 120
    assert Counter(s for _, s in done) == dict.fromkeys(range(4), 30)


def test_comparisons_pair_per_case_means(sessions: sessionmaker[Session], dataset: str) -> None:
    r = runner(sessions)
    good = r.create_run(config(label="good", accuracy=1.0))
    noisy = r.create_run(config(label="noisy", accuracy=0.3, sample_noise=1.0, seed=2))
    for run in (good, noisy):
        asyncio.run(r.execute(run.id))
    with sessions() as s:
        report = compare_runs(s, good.id, noisy.id, resamples=500)
    (exact,) = report.comparisons
    means = per_case_means(sessions, noisy.id)
    assert exact.n_pairs == N_CASES
    assert exact.candidate_mean == pytest.approx(float(np.mean(list(means.values()))))
    assert exact.verdict == "worse"


def test_gate_run_refuses_repeated_samples(sessions: sessionmaker[Session], dataset: str) -> None:
    r = runner(sessions)
    base = r.create_run(config(samples=1))
    asyncio.run(r.execute(base.id))
    with pytest.raises(InvalidInputError, match="samples = 1"):
        asyncio.run(gate_run(r, base.id, config(samples=2)))


def test_batch_mode_sends_one_request_per_sample(sessions: sessionmaker[Session]) -> None:
    items = [Case(id=f"case {i}", input={"q": f"a{i}"}, expected=f"a{i}") for i in range(5)]
    with sessions() as s:
        import_dataset(s, "qa", items)
    api = FakeBatchApi(failing=("case 1",))
    r = Runner(sessions, Settings(), claude=api.client())
    spec = {
        "dataset": {"name": "qa"},
        "target": {"type": "prompt", "template": "Echo: {{q}}"},
        "scorers": [{"type": "exact"}],
        "options": {
            "mode": "batch",
            "samples": 3,
            "batch_poll_seconds": 0.01,
            "retry": {"base_delay": 0},
        },
    }
    run = r.create_run(RunConfig.model_validate(spec))
    report = asyncio.run(r.execute(run.id))
    (requests,) = api.created
    assert len(requests) == 15
    assert len({q["custom_id"] for q in requests}) == 15
    # "case 1" failed only for sample 0's id, so that one went online.
    assert (report.batched, report.executed) == (14, 1)
    done = units(sessions, run.id)
    assert sorted(done) == sorted((c.id, s) for c in items for s in range(3))


# Reading samples back ---------------------------------------------------------


def test_migration_adds_the_sample_and_downgrade_keeps_sample_zero(engine: Engine) -> None:
    from datetime import UTC, datetime

    sessions = make_session_factory(engine)
    with sessions() as s:
        ds = Dataset(name="d", version=1, content_hash="h" * 64, case_count=1)
        s.add(ds)
        s.flush()
        s.add(
            Run(
                id="r1",
                dataset_id=ds.id,
                target_spec={},
                target_hash="t" * 64,
                scorers=[],
                options={},
                seed=1,
                created_at=datetime.now(UTC),
            )
        )
        s.flush()
        for sample in (0, 1):
            s.add(Result(run_id="r1", case_id="c", sample=sample, status="ok", scores={}))
            s.add(ResultTurn(run_id="r1", case_id="c", sample=sample, turn=1, role="a", content=""))
            s.add(ResultStep(run_id="r1", case_id="c", sample=sample, step=0, kind="model"))
            s.add(ResultStage(run_id="r1", case_id="c", sample=sample, position=0, stage="g"))
            s.add(CaseLease(run_id="r1", case_id="c", sample=sample, position=sample))
        s.commit()
    command.downgrade(alembic_config(engine), "0019")
    with engine.connect() as conn:
        for table in ("results", "result_turns", "result_steps", "result_stages", "case_leases"):
            rows = conn.exec_driver_sql(f"SELECT * FROM {table}").mappings().all()  # noqa: S608
            assert len(rows) == 1, table
            assert "sample" not in rows[0], table
    upgrade(engine)
    with sessions() as s:
        assert s.execute(select(Result.case_id, Result.sample)).all() == [("c", 0)]
        assert s.scalars(select(CaseLease.sample)).all() == [0]
        # The new keys take a second sample again.
        s.add(Result(run_id="r1", case_id="c", sample=1, status="ok", scores={}))
        s.add(CaseLease(run_id="r1", case_id="c", sample=1, position=1))
        s.commit()


@pytest.mark.anyio
async def test_api_pages_results_by_case_and_sample(sessions: sessionmaker[Session]) -> None:
    from tests.test_api import AUTH, CASES, serving, wait_done

    async with serving(sessions) as (client, _):
        await client.post("/v1/datasets/qa", content=CASES, headers=AUTH)
        body = {
            "dataset": {"name": "qa"},
            "target": {"type": "fake"},
            "scorers": [{"type": "exact"}],
            "options": {"samples": 2},
        }
        started = await client.post("/v1/runs", json=body, headers=AUTH)
        run = await wait_done(client, started.json()["run_id"])
        assert run["status"] == "completed"
        assert (run["samples"], run["cases_total"], run["completed"]) == (2, 12, 24)
        url = f"/v1/runs/{run['run_id']}/results"
        page = (await client.get(f"{url}?limit=3", headers=AUTH)).json()
        assert [(r["case_id"], r["sample"]) for r in page["results"]] == [
            ("c00", 0),
            ("c00", 1),
            ("c01", 0),
        ]
        assert (page["next"], page["next_sample"]) == ("c01", 0)
        seen = [(r["case_id"], r["sample"]) for r in page["results"]]
        while page["next"] is not None:
            query = f"after={page['next']}&after_sample={page['next_sample']}&limit=5"
            page = (await client.get(f"{url}?{query}", headers=AUTH)).json()
            seen += [(r["case_id"], r["sample"]) for r in page["results"]]
        assert len(seen) == len(set(seen)) == 24
        # ``after`` alone skips every sample of that case.
        rest = (await client.get(f"{url}?after=c00&limit=1", headers=AUTH)).json()
        assert [(r["case_id"], r["sample"]) for r in rest["results"]] == [("c01", 0)]
        traj = await client.get(f"{url}/c03/trajectory?sample=1", headers=AUTH)
        assert (traj.json()["case_id"], traj.json()["sample"]) == ("c03", 1)
        assert (await client.get(f"{url}/c03/trajectory", headers=AUTH)).json()["sample"] == 0
        missing = await client.get(f"{url}/c03/trajectory?sample=2", headers=AUTH)
        assert missing.status_code == 404
        assert "sample 2" in missing.json()["error"]["message"]


def test_show_counts_results_of_a_sampled_run(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    from evalkit.cli import _format_summary

    r = runner(sessions)
    sampled = r.create_run(config(samples=3))
    single = r.create_run(config(samples=1))
    for run in (sampled, single):
        asyncio.run(r.execute(run.id))
    with sessions() as s:
        assert "results 90/90 (30 cases x 3 samples)" in _format_summary(summarize(s, sampled.id))
        assert "cases 30/30 " in _format_summary(summarize(s, single.id))


def test_single_row_views_read_the_first_sample(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    from evalkit.clusters import _case_ids

    r = runner(sessions)
    run = r.create_run(config(samples=2))
    asyncio.run(r.execute(run.id))
    with sessions() as s:
        assert _case_ids(s, run.id) == {c.id for c in make_cases()}
    assert json.dumps(sorted(units(sessions, run.id))[:2]) == '[["c000", 0], ["c000", 1]]'
