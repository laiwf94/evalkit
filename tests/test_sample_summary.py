"""The repeated-sample summary in runs: pass@k, pass^k, consistency, unstable
cases and the two-level interval in run summaries, ``evalkit show``, ``evalkit
report samples``, the API, and the paired two-level interval in comparisons."""

import asyncio
import io
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from alembic import command
from sqlalchemy import Engine, inspect, select, update
from sqlalchemy.orm import Session, sessionmaker

from evalkit import aggregates
from evalkit.cli import _format_compare, _format_summary, main
from evalkit.datasets import Case, import_dataset
from evalkit.db.models import Result, Run, RunScores
from evalkit.db.session import alembic_config
from evalkit.errors import InvalidInputError, PreconditionError
from evalkit.repeated import (
    UNSTABLE_LIMIT,
    RepeatedMetric,
    brief,
    run_ks,
    summarise,
    summarise_matrix,
)
from evalkit.report import compare_runs, samples_report, summarize
from evalkit.stats import (
    BOOTSTRAP_MAX_N,
    mean_interval,
    paired_two_level_bootstrap_ci,
    two_level_bootstrap_ci,
)
from tests.test_samples import N_CASES, config, make_cases, runner

RESAMPLES = 500


@pytest.fixture
def dataset(sessions: sessionmaker[Session]) -> str:
    with sessions() as s:
        import_dataset(s, "qa", make_cases())
    return "qa"


def execute(sessions: sessionmaker[Session], cfg: Any) -> str:
    r = runner(sessions)
    run = r.create_run(cfg)
    asyncio.run(r.execute(run.id))
    return run.id


def per_sample(sessions: sessionmaker[Session], run_id: str) -> dict[str, list[float]]:
    """The exact metric's score of every sample, by case, straight from the rows."""
    out: dict[str, list[float]] = {}
    with sessions() as s:
        rows = s.execute(
            select(Result.case_id, Result.status, Result.scores)
            .where(Result.run_id == run_id)
            .order_by(Result.case_id, Result.sample)
        )
        for case_id, status, scores in rows:
            value = aggregates.score_of(status, scores, "exact")
            assert value is not None
            out.setdefault(case_id, []).append(value)
    return out


def matrix(sessions: sessionmaker[Session], run_id: str, width: int) -> np.ndarray:
    m = np.full((N_CASES, width), np.nan)
    with sessions() as s:
        for case_id, sample, status, scores in s.execute(
            select(Result.case_id, Result.sample, Result.status, Result.scores).where(
                Result.run_id == run_id
            )
        ):
            value = aggregates.score_of(status, scores, "exact")
            assert value is not None
            m[int(case_id[1:]), sample] = value
    return m


NOISY = {"accuracy": 0.5, "sample_noise": 1.0, "seed": 3}


# The summary's pieces ---------------------------------------------------------


def test_run_ks_reports_one_five_and_the_sample_count() -> None:
    assert run_ks(1) == (1,)
    assert run_ks(3) == (1, 3)
    assert run_ks(5) == (1, 5)
    assert run_ks(8) == (1, 5, 8)


def test_brief_keeps_the_numbers_and_limits_the_unstable_list() -> None:
    scores = {f"c{i}": [1.0, 0.0, float(i % 2)] for i in range(30)} | {"all": [1.0, 1.0, 1.0]}
    full = summarise("exact", scores, ks=(1, 3), resamples=RESAMPLES)
    short = brief(full, limit=5)
    assert (short.cases, short.samples, short.unstable_count) == (31, 93, 30)
    assert [u.case_id for u in short.unstable] == [c.case_id for c in full.unstable[:5]]
    assert (short.mean, short.ci_low, short.ci_high) == (
        full.mean.mean,
        full.mean.low,
        full.mean.high,
    )
    assert [(p.k, p.pass_at_k, p.pass_hat_k_high) for p in short.pass_k] == [
        (p.k, p.pass_at_k.mean, p.pass_hat_k.high) for p in full.pass_k
    ]
    assert len(brief(full, limit=None).unstable) == 30
    # JSON round trip, as run_scores stores it.
    assert RepeatedMetric.from_json(json.loads(json.dumps(short.to_json()))) == short


def test_summarise_matrix_skips_cases_without_scores() -> None:
    m = np.array([[1.0, 0.0], [np.nan, np.nan], [1.0, np.nan]])
    found = summarise_matrix("exact", ["a", "b", "c"], m, ks=(1, 2), resamples=RESAMPLES)
    assert found is not None
    assert [(c.case_id, c.samples, c.passes) for c in found.cases] == [("a", 2, 1), ("c", 1, 1)]
    assert summarise_matrix("exact", ["a"], np.full((1, 2), np.nan)) is None
    with pytest.raises(ValueError, match="one row per case"):
        summarise_matrix("exact", ["a"], m)


def test_large_runs_use_normal_intervals() -> None:
    n = BOOTSTRAP_MAX_N + 1
    rng = np.random.default_rng(0)
    scores = {f"c{i:06d}": rng.integers(0, 2, size=2).astype(float).tolist() for i in range(n)}
    found = summarise("exact", scores, ks=(1, 2))
    means = [c.mean for c in found.cases]
    assert found.mean == mean_interval(means)
    assert found.mean.n == n
    assert found.pass_k[0].pass_at_k == mean_interval([c.pass_rate for c in found.cases])
    assert not found.two_level


def test_many_samples_use_the_case_bootstrap_of_case_means(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scores = {f"c{i}": [1.0, 0.0, float(i % 3 == 0)] for i in range(40)}
    full = summarise("exact", scores, ks=(1, 3), resamples=RESAMPLES)
    assert full.two_level
    assert full.mean == two_level_bootstrap_ci(
        [v for _, v in sorted(scores.items())], resamples=RESAMPLES
    )
    assert full.pass_k[0].pass_hat_k == full.pass_k[0].pass_at_k
    monkeypatch.setattr("evalkit.repeated.TWO_LEVEL_MAX_SAMPLES", 119)
    capped = summarise("exact", scores, ks=(1, 3), resamples=RESAMPLES)
    assert not capped.two_level
    assert not brief(capped).two_level
    means = [sum(v) / 3 for _, v in sorted(scores.items())]
    assert capped.mean == mean_interval(means, resamples=RESAMPLES)
    assert capped.pass_k == full.pass_k
    shown = _format_summary_line(brief(capped))
    assert "case bootstrap 95% CI" in shown


def _format_summary_line(r: RepeatedMetric) -> str:
    from evalkit.cli import _format_repeated

    return "\n".join(_format_repeated(r, 3))


# Run summaries ----------------------------------------------------------------


def test_a_completed_sampled_run_reports_its_repeated_summary(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    run_id = execute(sessions, config(samples=3, **NOISY))
    with sessions() as s:
        summary = summarize(s, run_id)
        run = s.get_one(Run, run_id)
        expected = brief(summarise("exact", per_sample(sessions, run_id), ks=(1, 3), seed=run.seed))
        stored = s.scalars(select(RunScores).where(RunScores.run_id == run_id)).one()
        assert stored.samples is not None
        assert stored.repeated is not None
    assert summary.repeated == [expected]
    (r,) = summary.repeated
    assert [p.k for p in r.pass_k] == [1, 3]
    assert r.samples == 90
    assert r.cases == N_CASES
    assert r.unstable_count == sum(0 < sum(v) < 3 for v in per_sample(sessions, run_id).values())
    assert r.unstable_count > 0
    assert len(r.unstable) == min(r.unstable_count, UNSTABLE_LIMIT)
    # pass@1 is the mean pass rate, which for a 0/1 scorer is the mean score.
    assert r.pass_k[0].pass_at_k == pytest.approx(summary.metrics[0].mean)
    assert r.mean == pytest.approx(summary.metrics[0].mean)
    assert r.pass_k[1].pass_at_k >= r.pass_k[0].pass_at_k >= r.pass_k[1].pass_hat_k


def test_a_single_sample_run_has_no_repeated_summary(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    run_id = execute(sessions, config(samples=1))
    with sessions() as s:
        assert summarize(s, run_id).repeated is None
        stored = s.scalars(select(RunScores).where(RunScores.run_id == run_id)).one()
        assert stored.samples is None
        assert stored.repeated is None
    with sessions() as s, pytest.raises(PreconditionError, match="one sample per case"):
        samples_report(s, run_id)


def test_a_running_run_is_summarised_from_its_results(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    run_id = execute(sessions, config(samples=3, **NOISY))
    with sessions() as s:
        done = summarize(s, run_id).repeated
        s.execute(update(Run).where(Run.id == run_id).values(status="running"))
        s.commit()
    with sessions() as s:
        live = summarize(s, run_id).repeated
    assert live == done
    with sessions() as s, pytest.MonkeyPatch.context() as mp:
        mp.setattr("evalkit.report.LIVE_EXACT_MAX", 10)
        assert summarize(s, run_id).repeated is None


def test_runs_compacted_before_sample_matrices_are_compacted_again(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    run_id = execute(sessions, config(samples=3, **NOISY))
    with sessions() as s:
        before = summarize(s, run_id).repeated
        s.execute(
            update(RunScores).where(RunScores.run_id == run_id).values(samples=None, repeated=None)
        )
        s.commit()
    with sessions() as s:
        assert summarize(s, run_id).repeated == before
        assert s.scalars(select(RunScores.samples).where(RunScores.run_id == run_id)).one()


def test_other_resample_counts_recompute_from_the_stored_matrix(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    run_id = execute(sessions, config(samples=4, **NOISY))
    with sessions() as s:
        seed = s.get_one(Run, run_id).seed
        summary = summarize(s, run_id, resamples=RESAMPLES)
    expected = summarise(
        "exact", per_sample(sessions, run_id), ks=(1, 4), resamples=RESAMPLES, seed=seed
    )
    assert summary.repeated == [brief(expected)]


def test_verify_checks_and_repairs_the_sample_matrix_and_summary(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    run_id = execute(sessions, config(samples=3, **NOISY))
    with sessions() as s:
        assert aggregates.verify(s, run_id).ok
    with sessions() as s:
        row = s.scalars(select(RunScores).where(RunScores.run_id == run_id)).one()
        values = aggregates.decode(row.samples or b"").copy()
        values[0] = 1.0 - values[0]
        assert row.repeated is not None
        row.samples = aggregates.encode(values)
        row.repeated = {**row.repeated, "unstable_count": row.repeated["unstable_count"] + 1}
        s.commit()
    with sessions() as s:
        problems = aggregates.verify(s, run_id).problems
    assert problems == [
        "exact: sample matrix differs from the results",
        "exact: repeated-sample summary differs from the results",
    ]
    with sessions() as s:
        assert aggregates.verify(s, run_id, repair=True).repaired
    with sessions() as s:
        assert aggregates.verify(s, run_id).ok


# Comparisons ------------------------------------------------------------------


def test_comparisons_of_sampled_runs_add_the_paired_two_level_interval(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    base = execute(sessions, config(samples=3, label="base", accuracy=0.7, seed=1))
    cand = execute(sessions, config(samples=4, label="cand", **NOISY))
    with sessions() as s:
        report = compare_runs(s, base, cand, resamples=RESAMPLES)
        seed = s.get_one(Run, cand).seed
    (c,) = report.comparisons
    expected = paired_two_level_bootstrap_ci(
        matrix(sessions, base, 3), matrix(sessions, cand, 4), resamples=RESAMPLES, seed=seed
    )
    assert (c.two_level_low, c.two_level_high) == (expected.low, expected.high)
    assert expected.mean == pytest.approx(c.difference)
    assert c.two_level_low is not None
    assert c.two_level_high is not None
    assert c.two_level_low <= c.difference <= c.two_level_high
    assert "samples exact: paired two-level 95% CI [" in _format_compare(report)


def test_a_sampled_run_against_a_single_sample_run(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    single = execute(sessions, config(samples=1, label="single", accuracy=0.8))
    sampled = execute(sessions, config(samples=3, label="sampled", **NOISY))
    with sessions() as s:
        (c,) = compare_runs(s, single, sampled, resamples=RESAMPLES).comparisons
        seed = s.get_one(Run, sampled).seed
    expected = paired_two_level_bootstrap_ci(
        matrix(sessions, single, 1), matrix(sessions, sampled, 3), resamples=RESAMPLES, seed=seed
    )
    assert (c.two_level_low, c.two_level_high) == (expected.low, expected.high)


def test_single_sample_comparisons_have_no_two_level_interval(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    a = execute(sessions, config(samples=1, label="a", accuracy=0.8))
    b = execute(sessions, config(samples=1, label="b", accuracy=0.6))
    with sessions() as s:
        report = compare_runs(s, a, b, resamples=RESAMPLES)
    assert report.comparisons[0].two_level_low is None
    assert "two-level" not in _format_compare(report)


def test_the_two_level_interval_is_skipped_above_its_pair_limit(
    sessions: sessionmaker[Session], dataset: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = execute(sessions, config(samples=2, label="a", **NOISY))
    b = execute(sessions, config(samples=2, label="b", accuracy=0.3, seed=9))
    monkeypatch.setattr("evalkit.report.TWO_LEVEL_MAX_PAIRED_SAMPLES", N_CASES * 4 - 1)
    with sessions() as s:
        (c,) = compare_runs(s, a, b, resamples=RESAMPLES).comparisons
    assert c.two_level_low is None
    assert c.n_pairs == N_CASES


def test_two_level_interval_across_dataset_versions_pairs_unchanged_cases(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    base = execute(sessions, config(samples=3, label="base", **NOISY))
    cases = make_cases()
    cases[0] = Case(id="c000", input={"q": "changed"}, expected="a0")
    with sessions() as s:
        import_dataset(s, "qa", [*cases, Case(id="c999", input={"q": "new"}, expected="x")])
    cand = execute(sessions, config(samples=3, label="cand", accuracy=0.4, seed=5))
    with sessions() as s:
        report = compare_runs(s, base, cand, resamples=RESAMPLES)
        seed = s.get_one(Run, cand).seed
        cand_rows = s.execute(
            select(Result.case_id, Result.sample, Result.status, Result.scores).where(
                Result.run_id == cand
            )
        ).all()
    (c,) = report.comparisons
    assert c.n_pairs == N_CASES - 1
    cand_m = np.full((N_CASES, 3), np.nan)
    for case_id, sample, status, scores in cand_rows:
        if case_id != "c999":
            cand_m[int(case_id[1:]), sample] = aggregates.score_of(status, scores, "exact")
    expected = paired_two_level_bootstrap_ci(
        matrix(sessions, base, 3)[1:], cand_m[1:], resamples=RESAMPLES, seed=seed
    )
    assert (c.two_level_low, c.two_level_high) == (expected.low, expected.high)


# The report, the CLI and the API -----------------------------------------------


def test_samples_report_lists_every_unstable_case(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    run_id = execute(sessions, config(samples=3, **NOISY))
    with sessions() as s:
        full = samples_report(s, run_id)
        short = samples_report(s, run_id, metrics=["exact"], limit=2)
        summary = summarize(s, run_id)
        with pytest.raises(InvalidInputError, match="not in run"):
            samples_report(s, run_id, metrics=["nope"])
        with pytest.raises(InvalidInputError, match="negative"):
            samples_report(s, run_id, limit=-1)
    (m,) = full.metrics
    assert (full.samples, full.cases_total) == (3, N_CASES)
    assert len(m.unstable) == m.unstable_count
    assert summary.repeated is not None
    assert replace(m, unstable=m.unstable[:UNSTABLE_LIMIT]) == summary.repeated[0]
    assert [u.case_id for u in short.metrics[0].unstable] == [u.case_id for u in m.unstable[:2]]


def test_show_prints_the_repeated_summary(sessions: sessionmaker[Session], dataset: str) -> None:
    run_id = execute(sessions, config(samples=3, **NOISY))
    with sessions() as s:
        summary = summarize(s, run_id)
    text = _format_summary(summary)
    assert summary.repeated is not None
    r = summary.repeated[0]
    assert f"samples exact: 90 over {N_CASES} cases (up to 3 each)" in text
    assert "two-level 95% CI" in text
    assert "pass@1 " in text
    assert "pass^3 " in text
    assert f"unstable {r.unstable_count} case(s), least consistent first: " in text
    stable = replace(summary, repeated=[replace(r, unstable_count=0, unstable=[])])
    assert "unstable 0 cases" in _format_summary(stable)
    many = replace(summary, repeated=[replace(r, unstable_count=r.unstable_count + 7)])
    assert f"and {r.unstable_count + 7 - min(len(r.unstable), 5)} more" in _format_summary(many)


def write_files(tmp_path: Path) -> Path:
    lines = [
        json.dumps({"id": f"q{i}", "input": {"q": f"q {i}"}, "expected": f"a{i}"})
        for i in range(40)
    ]
    (tmp_path / "qa.jsonl").write_text("\n".join(lines) + "\n")
    cfg = tmp_path / "sampled.toml"
    cfg.write_text(
        'label = "sampled"\n[dataset]\nname = "qa"\npath = "qa.jsonl"\n'
        '[target]\ntype = "fake"\naccuracy = 0.5\nsample_noise = 1.0\nseed = 2\n'
        '[[scorers]]\ntype = "exact"\n[options]\nsamples = 3\n'
    )
    return cfg


def cli(db: str, *args: str) -> tuple[int, str]:
    out = io.StringIO()
    return main(["--database-url", db, *args], out=out), out.getvalue()


def test_cli_show_json_and_report_samples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("ANTHROPIC_API_KEY", "EVALKIT_DATABASE_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
    db = f"sqlite:///{tmp_path / 'cli.db'}"
    cfg = write_files(tmp_path)
    code, out = cli(db, "run", str(cfg))
    assert code == 0
    assert "samples exact: 120 over 40 cases" in out
    code, out = cli(db, "show", "label:sampled", "--json")
    shown = json.loads(out)
    (r,) = shown["repeated"]
    assert [p["k"] for p in r["pass_k"]] == [1, 3]
    code, out = cli(db, "report", "samples", "label:sampled")
    assert code == 0
    assert "40 cases x 3 samples" in out
    assert f"{r['unstable_count']} unstable case(s)" in out
    assert f"{'case':<24}{'passes':>8}" in out
    code, out = cli(db, "report", "samples", "label:sampled", "--json", "--limit", "1")
    report = json.loads(out)
    assert len(report["metrics"][0]["unstable"]) == min(1, r["unstable_count"])
    code, out = cli(db, "report", "samples", "label:sampled", "--metric", "nope")
    assert code == 2


@pytest.mark.anyio
async def test_api_run_summary_and_samples(sessions: sessionmaker[Session]) -> None:
    from tests.test_api import AUTH, CASES, serving, wait_done

    async with serving(sessions) as (client, _):
        await client.post("/v1/datasets/qa", content=CASES, headers=AUTH)
        body = {
            "dataset": {"name": "qa"},
            "target": {"type": "fake", "accuracy": 0.5, "sample_noise": 1.0},
            "scorers": [{"type": "exact"}],
            "options": {"samples": 3},
        }
        started = await client.post("/v1/runs", json=body, headers=AUTH)
        run = await wait_done(client, started.json()["run_id"])
        (r,) = run["repeated"]
        assert r["name"] == "exact"
        assert r["samples"] == 36
        url = f"/v1/runs/{run['run_id']}/samples"
        found = (await client.get(f"{url}?metric=exact&limit=0", headers=AUTH)).json()
        assert found["samples"] == 3
        assert found["metrics"][0]["unstable"] == []
        assert found["metrics"][0]["unstable_count"] == r["unstable_count"]
        bad = await client.get(f"{url}?metric=nope", headers=AUTH)
        assert bad.status_code == 400
        single = {**body, "options": {}}
        one = await client.post("/v1/runs", json=single, headers=AUTH)
        done = await wait_done(client, one.json()["run_id"])
        assert done["repeated"] is None
        refused = await client.get(f"/v1/runs/{done['run_id']}/samples", headers=AUTH)
        assert refused.status_code == 412


def test_migration_adds_the_columns_and_downgrade_drops_them(engine: Engine) -> None:
    cfg = alembic_config(engine)
    columns = {c["name"] for c in inspect(engine).get_columns("run_scores")}
    assert {"samples", "repeated"} <= columns
    command.downgrade(cfg, "0020")
    columns = {c["name"] for c in inspect(engine).get_columns("run_scores")}
    assert not {"samples", "repeated"} & columns
    command.upgrade(cfg, "head")
    columns = {c["name"] for c in inspect(engine).get_columns("run_scores")}
    assert {"samples", "repeated"} <= columns
