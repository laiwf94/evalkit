"""The console's run pages (``evalkit.console.runs``): the runs list, a run's
detail and cases, and the comparison view with verdicts per metric and slice,
the server-side interval charts (``evalkit.console.charts``) and the per-case
text diffs (``evalkit.console.diffs``).

The runs come from the fake target with one seed and two accuracies, so the
cases each run gets right are known exactly: a case is right when its draw
``unit(seed, id)`` is below the accuracy. The candidate (accuracy 0.4) loses
every case whose draw is in [0.4, 0.9) and gains none."""

from __future__ import annotations

import asyncio
import json
import re
import time

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sqlalchemy.orm import Session, sessionmaker

from evalkit import authz
from evalkit.authz import Permission
from evalkit.config import Settings
from evalkit.console import ProjectView, charts, diffs, runs
from evalkit.datasets import Case, import_dataset
from evalkit.db.scoped import using
from evalkit.projects import create_project
from evalkit.report import compare_runs, summarize
from evalkit.runner import Runner
from evalkit.runspec import RunConfig
from evalkit.targets.fake import unit
from tests.test_console import HOSTILE, assert_safe_page, loopback, parse

SEED = 7
IDS = [f"case-{n:02d}" for n in range(40)]
WRONG = "<b>wrong</b> & unsure"


def cases() -> list[Case]:
    return [
        Case(
            id=case_id,
            input={"question": f"{HOSTILE} {case_id}"},
            expected=f"The answer to {case_id} is <{n}>.\nSecond line stays.",
            tags=("billing",) if n % 2 else ("shipping",),
            split="test" if n % 4 else "dev",
        )
        for n, case_id in enumerate(IDS)
    ]


def config(label: str, accuracy: float, **extra: object) -> RunConfig:
    return RunConfig.model_validate(
        {
            "label": label,
            "dataset": {"name": "support"},
            "target": {
                "type": "fake",
                "accuracy": accuracy,
                "seed": SEED,
                "wrong_answer": WRONG,
            },
            "scorers": [{"type": "exact"}, {"type": "token_f1", "name": "overlap"}],
            **extra,
        }
    )


def execute(sessions: sessionmaker[Session], cfg: RunConfig) -> str:
    runner = Runner(sessions, Settings.from_env({}))
    run = runner.create_run(cfg)
    asyncio.run(runner.execute(run.id))
    return run.id


@pytest.fixture
def two_runs(sessions: sessionmaker[Session]) -> tuple[str, str]:
    with sessions() as s:
        import_dataset(s, "support", cases())
    return execute(sessions, config("baseline", 0.9)), execute(sessions, config("candidate", 0.4))


def lost() -> list[str]:
    return [i for i in IDS if 0.4 <= unit(SEED, i) < 0.9]


def right(accuracy: float) -> list[str]:
    return [i for i in IDS if unit(SEED, i) < accuracy]


def text_of(html: str) -> str:
    """A page's text, tags removed and whitespace collapsed."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))


# Charts -------------------------------------------------------------------------


def test_an_interval_on_the_unit_scale() -> None:
    bar = charts.interval(0.5, 0.25, 0.75, what="exact mean")
    usable = charts.WIDTH - 2 * charts.PAD
    assert (bar.x, bar.x_low, bar.x_high) == (
        charts.PAD + usable / 2,
        charts.PAD + usable / 4,
        charts.PAD + 3 * usable / 4,
    )
    assert bar.zero is None
    assert bar.band is None
    assert not bar.clipped
    assert bar.label == "exact mean 50.0%, interval 25.0% to 75.0%"
    # Bounds given the wrong way round are put right; values off the scale are
    # drawn at its edge and flagged.
    flipped = charts.interval(0.5, 0.75, 0.25)
    assert (flipped.x_low, flipped.x_high) == (bar.x_low, bar.x_high)
    off = charts.interval(1.0, 0.9, 1.2)
    assert off.x_high == charts.WIDTH - charts.PAD
    assert off.clipped
    with pytest.raises(ValueError, match="finite"):
        charts.interval(float("nan"), 0, 1)


def test_a_difference_scale_is_centred_and_just_wide_enough() -> None:
    assert charts.difference_scale([-0.01, 0.03]) == charts.Scale(-0.05, 0.05)
    assert charts.difference_scale([-0.07, 0.02]) == charts.Scale(-0.1, 0.1)
    assert charts.difference_scale([-0.21, 0.0]) == charts.Scale(-0.25, 0.25)
    assert charts.difference_scale([-0.3, 0.6]) == charts.Scale(-1.0, 1.0)
    assert charts.difference_scale([0.01], min_effect=0.15) == charts.Scale(-0.2, 0.2)
    assert charts.difference_scale([float("nan"), 0.04]) == charts.Scale(-0.05, 0.05)
    scale = charts.Scale(-0.1, 0.1)
    bar = charts.interval(
        -0.04, -0.08, 0.0, scale=scale, tone="worse", signed=True, min_effect=0.02
    )
    assert bar.zero == charts.WIDTH / 2
    assert bar.x < bar.zero
    assert bar.x_high == bar.zero
    assert bar.band == (scale.x(-0.02), scale.x(0.02))
    assert bar.label == "mean -4.0%, interval -8.0% to 0.0%"


def test_axis_ticks() -> None:
    unit_axis = charts.axis(charts.UNIT)
    assert [t.text for t in unit_axis.ticks] == ["0", "25", "50", "75", "100"]
    assert unit_axis.ticks[0].x == charts.PAD
    assert unit_axis.zero is None
    signed = charts.axis(charts.Scale(-0.2, 0.2), signed=True)
    assert [t.text for t in signed.ticks] == ["-20", "-10", "0", "+10", "+20"]
    assert signed.zero == charts.WIDTH / 2
    assert charts.percent(-0.0001, signed=True) == "0.0%"


# Diffs --------------------------------------------------------------------------


def test_a_changed_word_is_marked_as_a_word() -> None:
    d = diffs.diff("The cat sat.\nOn the mat.", "The dog sat.\nOn the mat.")
    assert [(s.op, s.text) for s in d.segments] == [
        ("same", "The "),
        ("del", "cat"),
        ("ins", "dog"),
        ("same", " sat.\nOn the mat."),
    ]
    assert (d.identical, d.truncated, d.removed, d.added) == (False, False, 3, 3)


def test_inserted_and_removed_lines() -> None:
    d = diffs.diff("a\nb\n", "a\nnew\nb\n")
    assert [(s.op, s.text) for s in d.segments] == [
        ("same", "a\n"),
        ("ins", "new\n"),
        ("same", "b\n"),
    ]
    d = diffs.diff("keep\ndrop\n", "keep\n")
    assert [(s.op, s.text) for s in d.segments] == [("same", "keep\n"), ("del", "drop\n")]
    d = diffs.diff(None, "now there is text")
    assert [(s.op, s.text) for s in d.segments] == [("ins", "now there is text")]
    assert diffs.diff("", None) == diffs.TextDiff((), True, False, 0, 0)


def test_identical_outputs_and_long_unchanged_stretches() -> None:
    same = diffs.diff("x" * 10, "x" * 10)
    assert same.identical
    assert same.segments == (diffs.Segment("same", "x" * 10),)
    long = "word " * 400
    d = diffs.diff(long + "old", long + "new")
    ops = [s.op for s in d.segments]
    assert ops == ["skip", "same", "del", "ins"]
    assert len(d.segments[1].text) == diffs.CONTEXT
    hidden = len(long) - diffs.CONTEXT
    assert d.segments[0].text == f"{hidden:,} unchanged characters"
    # An unchanged stretch in the middle keeps both of its ends.
    d = diffs.diff("a\n" + long + "\nz", "b\n" + long + "\ny")
    middle = [s for s in d.segments if s.op in ("same", "skip")]
    assert [s.op for s in middle][:3] == ["same", "skip", "same"]


def test_huge_outputs_are_cut_and_a_large_block_is_not_split_into_words() -> None:
    big = "a" * (diffs.MAX_CHARS + 50)
    d = diffs.diff(big, big + "tail")
    assert d.truncated
    assert not d.identical
    # Equal up to the cut, so all that shows is the ends of the compared part.
    assert [s.op for s in d.segments] == ["same", "skip", "same"]
    hidden = diffs.MAX_CHARS - 2 * diffs.CONTEXT
    assert d.segments[1].text == f"{hidden:,} unchanged characters"
    many = " ".join(f"w{i}" for i in range(diffs.MAX_WORD_TOKENS))
    other = " ".join(f"v{i}" for i in range(diffs.MAX_WORD_TOKENS))
    d = diffs.diff(many, other)
    assert [s.op for s in d.segments] == ["del", "ins"]


def test_a_diff_stays_fast_on_its_worst_inputs() -> None:
    """difflib is quadratic at worst: repeated lines and a small vocabulary.
    Each of these is bounded well under the page's budget."""
    import random

    rng = random.Random(1)
    words = ["alpha", "beta", "gamma", "x", "y"]
    worst = [
        ("\n" * diffs.MAX_CHARS, "\n" * (diffs.MAX_CHARS - 1) + "x"),
        ("a\nz\n" * 4000, "a\nz\n" * 2000 + "b\n" + "a\nz\n" * 1999),
        tuple(
            " ".join(rng.choice(words) for _ in range(diffs.MAX_WORD_TOKENS // 2 - 1))
            for _ in range(2)
        ),
        tuple(
            "\n".join(" ".join(rng.choice(words) for _ in range(3)) for _ in range(3000))
            for _ in range(2)
        ),
    ]
    for before, after in worst:
        started = time.perf_counter()
        d = diffs.diff(before, after)
        assert time.perf_counter() - started < 0.5
        assert d.segments
        assert not d.identical
    # A single change in a long text of repeated lines is found exactly.
    d = diffs.diff("a\n" * 8000, "a\n" * 4000 + "b\n" + "a\n" * 3999)
    assert [(s.op, s.text) for s in d.segments if s.op in ("del", "ins")] == [
        ("del", "a"),
        ("ins", "b"),
    ]


@given(st.text(alphabet="ab \n.", max_size=120), st.text(alphabet="ab \n.", max_size=120))
@settings(max_examples=300, deadline=None)
def test_a_short_diff_rebuilds_both_sides(before: str, after: str) -> None:
    """Below the collapsing length nothing is hidden: the unchanged and removed
    text is the baseline, and the unchanged and added text the candidate."""
    d = diffs.diff(before, after)
    assert "".join(s.text for s in d.segments if s.op in ("same", "del")) == before
    assert "".join(s.text for s in d.segments if s.op in ("same", "ins")) == after
    assert d.identical == (before == after)
    assert d.removed == sum(len(s.text) for s in d.segments if s.op == "del")
    assert all(s.text for s in d.segments)


# The runs list ------------------------------------------------------------------


@pytest.mark.anyio
async def test_the_runs_list_filters_and_links(
    sessions: sessionmaker[Session], two_runs: tuple[str, str]
) -> None:
    base, cand = two_runs
    runner = Runner(sessions, Settings.from_env({}))
    pending = runner.create_run(config(HOSTILE, 0.5)).id
    async with loopback(sessions) as c:
        r = await c.get("/console/p/default/runs")
        assert r.status_code == 200
        page = assert_safe_page(r)
        links = [a["href"] for a in page.all("a")]
        for run_id in (base, cand, pending):
            assert f"/console/p/default/runs/{run_id}" in links
        # Newest first, and the label is text.
        assert r.text.index(pending) < r.text.index(cand) < r.text.index(base)
        assert HOSTILE not in r.text
        assert "&lt;script&gt;" in r.text
        nav = [a for a in page.all("a") if a.get("aria-current") == "page"]
        assert [a["href"] for a in nav] == ["/console/p/default/runs"]

        r = await c.get("/console/p/default/runs", params={"label": "cand"})
        assert cand in r.text
        assert base not in r.text
        assert pending not in r.text
        r = await c.get("/console/p/default/runs", params={"status": "pending"})
        assert pending in r.text
        assert cand not in r.text
        # The status filter offers the statuses this project's runs have.
        options = [o["value"] for o in parse(r.text).all("option")]
        assert options == ["", "completed", "pending"]
        r = await c.get("/console/p/default/runs", params={"label": "%"})
        assert "No run matches." in r.text
        assert (await c.get("/console/p/default/runs", params={"page": 0})).status_code == 400


def test_runs_are_listed_a_page_at_a_time(sessions: sessionmaker[Session]) -> None:
    with sessions() as s:
        import_dataset(s, "support", cases())
    runner = Runner(sessions, Settings.from_env({}))
    made = [runner.create_run(config(f"r{i}", 0.5)).id for i in range(runs.RUNS_PER_PAGE + 3)]
    project = ProjectView("default", "default", "Default", "operator")
    with sessions() as s:
        first = runs.list_runs(s, project)
        second = runs.list_runs(s, project, page=2)
    assert len(first.runs) == runs.RUNS_PER_PAGE
    assert first.has_more
    assert len(second.runs) == 3
    assert not second.has_more
    listed = [r.id for r in first.runs + second.runs]
    assert sorted(listed) == sorted(made)
    assert len(set(listed)) == len(made)
    assert first.runs[0].target == "fake"
    assert first.runs[0].cases_total == len(IDS)


# A run --------------------------------------------------------------------------


@pytest.mark.anyio
async def test_a_runs_page_shows_its_metrics_with_intervals_and_its_cases(
    sessions: sessionmaker[Session], two_runs: tuple[str, str]
) -> None:
    base, cand = two_runs
    with sessions() as s:
        summary = summarize(s, cand)
    async with loopback(sessions) as c:
        r = await c.get(f"/console/p/default/runs/{cand}")
        assert r.status_code == 200
        page = assert_safe_page(r)
        text = text_of(r.text)
        assert f"{len(IDS)} of {len(IDS)} results" in text
        exact = next(m for m in summary.metrics if m.name == "exact")
        assert exact.mean == pytest.approx(len(right(0.4)) / len(IDS))
        assert exact.mean is not None
        assert exact.ci_low is not None
        assert exact.ci_high is not None
        label = (
            f"exact mean {charts.percent(exact.mean)}, interval "
            f"{charts.percent(exact.ci_low)} to {charts.percent(exact.ci_high)}"
        )
        svgs = page.all("svg")
        assert label in [s.get("aria-label") for s in svgs]
        assert {s.get("role") for s in svgs} == {"img"}
        assert "Scale from 0% to 100%" in [s.get("aria-label") for s in svgs]
        # The first page of cases, in case order, input and expected escaped.
        shown = re.findall(r"<summary>\s*<code>([^<]+)</code>", r.text)
        assert shown == IDS[: runs.CASES_PER_PAGE]
        assert HOSTILE not in r.text
        assert WRONG not in r.text
        assert "&lt;b&gt;wrong&lt;/b&gt; &amp; unsure" in r.text
        # The compare form offers the other completed run.
        options = [o["value"] for o in page.all("option")]
        assert options == [base]
        forms = [f["action"] for f in page.all("form")]
        assert "/console/p/default/compare" in forms

        r = await c.get(f"/console/p/default/runs/{cand}", params={"show": "imperfect"})
        missed = [i for i in IDS if i not in right(0.4)]
        assert f"{len(missed)} results." in text_of(r.text)
        shown = re.findall(r"<summary>\s*<code>([^<]+)</code>", r.text)
        assert shown == missed[: runs.CASES_PER_PAGE]
        r = await c.get(f"/console/p/default/runs/{cand}", params={"show": "imperfect", "page": 2})
        shown = re.findall(r"<summary>\s*<code>([^<]+)</code>", r.text)
        assert shown == missed[runs.CASES_PER_PAGE :]
        assert "show=imperfect&amp;page=1" in r.text

        r = await c.get(f"/console/p/default/runs/{cand}", params={"show": "errors"})
        assert "0 results." in text_of(r.text)
        assert (
            await c.get(f"/console/p/default/runs/{cand}", params={"show": "odd"})
        ).status_code == 400


@pytest.mark.anyio
async def test_a_run_of_another_project_or_none_is_not_found(
    sessions: sessionmaker[Session], two_runs: tuple[str, str]
) -> None:
    base, _ = two_runs
    with sessions() as s:
        create_project(s, "beta")
        s.commit()
    async with loopback(sessions) as c:
        r = await c.get(f"/console/p/beta/runs/{base}")
        assert r.status_code == 404
        assert_safe_page(r)
        assert f"run {base} not found" in r.text
        assert (await c.get("/console/p/default/runs/nope")).status_code == 404
        r = await c.get(f"/console/p/beta/compare?baseline={base}&candidate={base}")
        assert r.status_code == 404
        assert "not found" in r.text
        r = await c.get("/console/p/beta/runs")
        assert base not in r.text


def test_failed_cases_count_as_below_full_marks_and_as_errors(
    sessions: sessionmaker[Session],
) -> None:
    with sessions() as s:
        import_dataset(s, "support", cases())
    cfg = RunConfig.model_validate(
        {
            **config("flaky", 1.0).model_dump(exclude_none=True),
            "target": {"type": "fake", "failure_rate": 0.95, "seed": 3},
            "options": {"retry": {"max_attempts": 1}},
        }
    )
    run_id = execute(sessions, cfg)
    project = ProjectView("default", "default", "Default", "operator")
    with sessions() as s:
        detail = runs.run_detail(s, project, run_id, show="errors", page=1)
        summary = detail.summary
        assert summary.errors > 0
        assert detail.cases.total == summary.errors
        failed = detail.cases.cases[0]
        assert failed.status != "ok"
        assert all(sc.value == "0" and sc.low for sc in failed.scores)
        assert failed.scores[0].detail == "the target call failed"
        imperfect = runs.run_detail(s, project, run_id, show="imperfect", page=1)
        assert imperfect.cases.total == summary.errors


def test_a_sampled_run_lists_each_sample(sessions: sessionmaker[Session]) -> None:
    with sessions() as s:
        import_dataset(s, "support", cases()[:5])
    run_id = execute(sessions, config("sampled", 0.5, options={"samples": 2}))
    project = ProjectView("default", "default", "Default", "operator")
    with sessions() as s:
        detail = runs.run_detail(s, project, run_id, show="all", page=1)
    assert detail.cases.total == 10
    assert [(c.case_id, c.sample) for c in detail.cases.cases[:4]] == [
        (IDS[0], 0),
        (IDS[0], 1),
        (IDS[1], 0),
        (IDS[1], 1),
    ]


# A comparison -------------------------------------------------------------------


@pytest.mark.anyio
async def test_the_comparison_gives_the_gates_verdicts_charts_and_diffs(
    sessions: sessionmaker[Session], two_runs: tuple[str, str]
) -> None:
    base, cand = two_runs
    with sessions() as s:
        report = compare_runs(s, base, cand)
    exact = next(c for c in report.comparisons if c.metric == "exact")
    assert exact.verdict == "worse"
    async with loopback(sessions) as c:
        r = await c.get("/console/p/default/compare", params={"baseline": base, "candidate": cand})
        assert r.status_code == 200
        page = assert_safe_page(r)
        text = text_of(r.text)
        assert "The gate fails" in text
        assert f"It fails on: {'; '.join(report.failures)}." in text
        row = re.search(r"<th scope=\"row\">exact</th>(.*?)</tr>", r.text, re.S)
        assert row is not None
        cells = text_of(row.group(1))
        assert "worse" in cells
        assert charts.percent(exact.difference, signed=True) in cells
        assert charts.percent(exact.baseline_mean) in cells
        labels = [s.get("aria-label") for s in page.all("svg")]
        assert (
            f"exact difference {charts.percent(exact.difference, signed=True)}, interval "
            f"{charts.percent(exact.ci_low, signed=True)} to "
            f"{charts.percent(exact.ci_high, signed=True)}"
        ) in labels
        worse_svgs = [s for s in page.all("svg") if "tone-worse" in (s.get("class") or "")]
        assert worse_svgs

        # The cases that moved: exactly those the candidate lost, worst first
        # (every one dropped by 1 on exact), then by case id.
        expected = lost()
        assert f"{len(expected)} of {len(IDS)} compared cases" in text
        shown = re.findall(r"<summary>\s*<code>([^<]+)</code>", r.text)
        assert shown == sorted(expected)[: runs.CASES_PER_PAGE]
        # The diff of the first lost case: its right answer struck out, the
        # fake's wrong answer inserted, both escaped.
        first = sorted(expected)[0]
        n = IDS.index(first)
        block = r.text[r.text.index(f"<code>{first}</code>") :]
        diff = re.search(r'<pre class="diff">(.*?)</pre>', block, re.S)
        assert diff is not None
        assert "<del>" in diff.group(1)
        assert "<ins>" in diff.group(1)
        assert f"&lt;{n}&gt;" in diff.group(1)
        assert "&lt;b&gt;wrong&lt;/b&gt;" in diff.group(1)

        r = await c.get(
            "/console/p/default/compare",
            params={"baseline": base, "candidate": cand, "show": "all"},
        )
        shown = re.findall(r"<summary>\s*<code>([^<]+)</code>", r.text)
        # Every compared case; the lost ones first.
        assert f"{len(IDS)} of {len(IDS)} compared cases" in text_of(r.text)
        assert shown[: len(expected)] == sorted(expected)[: runs.CASES_PER_PAGE]
        assert "The outputs are the same." in r.text

        r = await c.get(
            "/console/p/default/compare",
            params={"baseline": cand, "candidate": base, "show": "worse"},
        )
        assert "The gate passes" in text_of(r.text)
        assert f"0 of {len(IDS)} compared cases" in text_of(r.text)


@pytest.mark.anyio
async def test_slices_have_their_own_verdicts(
    sessions: sessionmaker[Session], two_runs: tuple[str, str]
) -> None:
    base, cand = two_runs
    with sessions() as s:
        from evalkit.config import GateRules

        report = compare_runs(s, base, cand, slices=GateRules(by="tag"))
    assert report.slices is not None
    async with loopback(sessions) as c:
        r = await c.get(
            "/console/p/default/compare",
            params={"baseline": base, "candidate": cand, "by": "tag"},
        )
        assert r.status_code == 200
        assert_safe_page(r)
        text = text_of(r.text)
        assert "Per slice, by tag" in text
        for sl in report.slices.slices:
            assert f'<th scope="row">{sl.name}</th>' in r.text
        tests = report.slices.tests
        assert f"Holm-adjusted over all {tests} slice tests" in text
        # Each slice's verdict on exact is the report's.
        for sl in report.slices.slices:
            row = re.search(
                rf'<caption>exact</caption>.*?<th scope="row">{sl.name}</th>(.*?)</tr>',
                r.text,
                re.S,
            )
            assert row is not None
            tested = {c.metric: c for c in sl.comparisons}
            if "exact" in tested:
                assert tested["exact"].verdict in text_of(row.group(1))
            else:
                assert "Not tested" in row.group(1)
        # Showing other cases keeps the slicing.
        hidden = [i for i in parse(r.text).all("input") if i.get("name") == "by"]
        assert [i["value"] for i in hidden] == ["tag", "tag"]

        r = await c.get(
            "/console/p/default/compare",
            params={"baseline": base, "candidate": cand, "by": "colour"},
        )
        assert r.status_code == 400
        assert_safe_page(r)
        assert "Slice by tag, split or metadata.KEY, not &#39;colour&#39;." in r.text


@pytest.mark.anyio
async def test_a_comparison_that_cannot_be_made_says_why_on_the_form(
    sessions: sessionmaker[Session], two_runs: tuple[str, str]
) -> None:
    base, _ = two_runs
    runner = Runner(sessions, Settings.from_env({}))
    pending = runner.create_run(config("waiting", 0.5)).id
    async with loopback(sessions) as c:
        r = await c.get("/console/p/default/compare")
        assert r.status_code == 200
        page = assert_safe_page(r)
        assert "The gate" not in r.text
        selects = [s["name"] for s in page.all("select")]
        assert selects == ["baseline", "candidate", "alpha"]

        r = await c.get(
            "/console/p/default/compare", params={"baseline": base, "candidate": pending}
        )
        assert r.status_code == 412
        assert_safe_page(r)
        assert f"run {pending} is pending, not completed" in r.text
        # The pending run is still selected in the form, marked as pending.
        assert re.search(rf'<option value="{pending}" selected>[^<]*pending\)', r.text)

        r = await c.get(
            "/console/p/default/compare", params={"baseline": base, "candidate": "missing"}
        )
        assert r.status_code == 404
        r = await c.get(
            "/console/p/default/compare",
            params={"baseline": base, "candidate": base, "alpha": 2},
        )
        assert r.status_code == 400


def test_across_dataset_versions_only_unchanged_cases_are_listed(
    sessions: sessionmaker[Session],
) -> None:
    rows = cases()
    with sessions() as s:
        import_dataset(s, "support", rows)
    base = execute(sessions, config("v1", 0.9))
    edited = [
        Case(
            id=c.id,
            input=c.input,
            expected="changed" if c.id == lost()[0] else c.expected,
            tags=c.tags,
            split=c.split,
        )
        for c in rows
    ]
    with sessions() as s:
        import_dataset(s, "support", edited)
    cand = execute(sessions, config("v2", 0.4))
    project = ProjectView("default", "default", "Default", "operator")
    form = runs.CompareForm(base, cand, "", 0.05, 0.0, "", "changed", 1)
    with using("default"), sessions() as s:
        view = runs.comparison(s, project, form)
    assert view.report.dataset_change is not None
    assert view.report.dataset_change.shared == len(IDS) - 1
    assert view.cases.compared == len(IDS) - 1
    listed = [c.case_id for c in view.cases.cases]
    assert lost()[0] not in listed
    assert listed == sorted(lost()[1:])[: runs.CASES_PER_PAGE]


def test_case_order_follows_the_chosen_metric(
    sessions: sessionmaker[Session], two_runs: tuple[str, str]
) -> None:
    """Ordered by the change on the chosen metric, biggest drop first: with the
    candidate better, ``show=all`` puts the unchanged cases first and the
    gains last."""
    base, cand = two_runs
    with sessions() as s:
        pages = [
            runs.case_diffs(s, cand, base, ["exact", "overlap"], sort="overlap", show="all", page=n)
            for n in (1, 2)
        ]
    assert [p.sort for p in pages] == ["overlap", "overlap"]
    assert [p.total for p in pages] == [len(IDS), len(IDS)]
    assert [p.pages for p in pages] == [2, 2]
    gained = sorted(lost())
    unchanged = sorted(set(IDS) - set(gained))
    listed = [c.case_id for p in pages for c in p.cases]
    assert listed == unchanged + gained
    assert all(d.tone in ("better", "same") for p in pages for c in p.cases for d in c.deltas)
    with sessions() as s:
        both = runs.case_diffs(s, cand, base, ["exact"], sort="nope", show="changed", page=1)
    assert both.sort == "exact"
    assert [c.case_id for c in both.cases] == gained[: runs.CASES_PER_PAGE]
    assert all(c.deltas[0].change == "+100.0%" for c in both.cases)


# Permissions --------------------------------------------------------------------


def test_the_run_pages_need_the_same_permission_as_the_runs_api() -> None:
    for path in (
        "/console/p/{project}/runs",
        "/console/p/{project}/runs/{run_id}",
        "/console/p/{project}/compare",
    ):
        assert authz.CONSOLE_ROUTES[("GET", path)] is Permission.RUNS_READ
    assert authz.ROUTES[("GET", "/v1/runs/{run_id}")] is Permission.RUNS_READ
    assert authz.ROUTES[("POST", "/v1/compare")] is Permission.RUNS_READ


@pytest.mark.anyio
async def test_a_role_without_runs_read_is_refused_every_run_page(
    sessions: sessionmaker[Session],
    two_runs: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base, cand = two_runs
    stricter = dict.fromkeys(authz.CONSOLE_ROUTES, Permission.BUDGET_ADMIN)
    monkeypatch.setattr(authz, "CONSOLE_ROUTES", stricter)
    from tests.fake_oidc import FakeProvider
    from tests.test_console import VIC
    from tests.test_oidc import api, browser_sign_in

    idp = FakeProvider()
    async with api(sessions, idp) as c:
        assert (await browser_sign_in(c, idp, VIC)).status_code == 303
        for url in (
            "/console/p/default/runs",
            f"/console/p/default/runs/{base}",
            f"/console/p/default/compare?baseline={base}&candidate={cand}",
        ):
            r = await c.get(url)
            assert r.status_code == 403, url
            assert "cannot open this page" in r.text
            assert base not in text_of(r.text.split("<main", 1)[1])


def test_every_new_template_parses_and_renders_only_known_names() -> None:
    from evalkit.console import env

    for name in ("runs.html", "run.html", "compare.html", "_charts.html", "_pager.html"):
        env.get_template(name)
    assert json.loads(json.dumps(runs.ALPHAS)) == [0.01, 0.05, 0.1]
