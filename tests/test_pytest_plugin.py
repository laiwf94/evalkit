"""The pytest plugin: run configs as test items, the session gate and the
assertion helpers. Sessions run in process through pytester, each on its own
copy of the migrated SQLite database."""

from __future__ import annotations

import json
import shutil
import sys
import textwrap
import xml.etree.ElementTree as ET
from importlib.metadata import entry_points
from pathlib import Path

import pytest
from sqlalchemy import select

from evalkit import pytest_plugin, pytest_run
from evalkit.cli import main as cli_main
from evalkit.datasets import Case
from evalkit.db import make_engine, make_session_factory
from evalkit.db.models import Run
from evalkit.errors import PreconditionError
from evalkit.pytest_plugin import (
    assert_no_regression,
    assert_score,
    parse_baselines,
    parse_thresholds,
    score,
)
from evalkit.pytest_run import ResultRow, case_verdict
from evalkit.runner import Runner
from evalkit.runspec import RunConfig

pytest_plugins = ["pytester"]

CASES = 30


@pytest.fixture
def db_url(tmp_path: Path, migrated: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    db = tmp_path / "plugin.db"
    shutil.copyfile(migrated, db)
    url = f"sqlite:///{db}"
    monkeypatch.setenv("EVALKIT_DATABASE_URL", url)
    monkeypatch.delenv("EVALKIT_PROJECT", raising=False)
    return url


def write_dataset(where: Path, name: str = "cases.jsonl", n: int = CASES) -> Path:
    tags = ["billing", "account", "skip"]
    lines = [
        json.dumps(
            {
                "id": f"c{i:02d}",
                "input": {"question": f"question {i}"},
                "expected": f"answer {i}",
                "tags": [tags[i % 3]],
                "split": "test" if i % 2 else "dev",
            }
        )
        for i in range(n)
    ]
    path = where / name
    path.write_text("\n".join(lines) + "\n")
    return path


def write_config(
    where: Path,
    name: str,
    *,
    label: str,
    accuracy: float = 1.0,
    dataset: str = "plugin",
    data: str = "cases.jsonl",
    extra: str = "",
    target: str = "",
) -> Path:
    target = target or f'type = "fake"\naccuracy = {accuracy}\nseed = 3\nwrong_answer = "no idea"'
    text = textwrap.dedent(
        f"""\
        label = "{label}"

        [dataset]
        name = "{dataset}"
        path = "{data}"

        [target]
        {{target}}

        [[scorers]]
        type = "exact"

        [[scorers]]
        type = "token_f1"
        gate = false
        {{extra}}
        """
    ).format(target=target, extra=extra)
    path = where / name
    path.write_text(text)
    return path


def runs(url: str) -> list[Run]:
    engine = make_engine(url)
    try:
        with make_session_factory(engine)() as session:
            return list(session.scalars(select(Run).order_by(Run.created_at)))
    finally:
        engine.dispose()


def baseline_run(where: Path, accuracy: float = 1.0, label: str = "base") -> None:
    write_config(where, "base.toml", label=label, accuracy=accuracy)
    assert cli_main(["run", str(where / "base.toml")]) == 0


def assert_collection_error(result: pytest.RunResult, lines: list[str]) -> None:
    """A config that cannot be collected fails like a test file that cannot."""
    assert result.ret == pytest.ExitCode.INTERRUPTED
    result.stdout.fnmatch_lines(["*ERROR collecting*", *lines])
    result.stdout.fnmatch_lines(["*1 error*"])


# --- Registration ---------------------------------------------------------------


def test_the_plugin_is_registered_as_a_pytest11_entry_point() -> None:
    (found,) = [e for e in entry_points(group="pytest11") if e.name == "evalkit"]
    assert found.value == "evalkit.pytest_plugin"
    assert found.load() is pytest_plugin


def test_a_session_without_evalkit_never_imports_the_rest_of_evalkit(
    pytester: pytest.Pytester,
) -> None:
    pytester.makepyfile(
        """
        import sys

        def test_light():
            assert "evalkit.pytest_plugin" in sys.modules
            assert "evalkit.pytest_run" not in sys.modules
            assert "evalkit.cli" not in sys.modules
            assert "sqlalchemy" not in sys.modules
        """
    )
    result = pytester.runpytest_subprocess("-p", "no:cacheprovider")
    result.assert_outcomes(passed=1)


# --- Cases as tests -------------------------------------------------------------


def test_every_case_is_a_test_named_by_its_id(pytester: pytest.Pytester, db_url: str) -> None:
    write_dataset(pytester.path)
    config = write_config(pytester.path, "evals.toml", label="good")
    result = pytester.runpytest("--evalkit", str(config), "-v")
    result.assert_outcomes(passed=CASES)
    result.stdout.fnmatch_lines(["evals.toml::c00 PASSED*", "evals.toml::c29 PASSED*"])
    result.stdout.fnmatch_lines(["*= evalkit =*", "good: run * completed, 30 cases: 30 passed*"])
    assert result.ret == 0
    (run,) = runs(db_url)
    assert run.label == "good"
    assert run.status == "completed"
    assert run.cases_total == CASES
    assert run.case_filter["cases"] == []


def test_collect_only_lists_cases_without_running_them(
    pytester: pytest.Pytester, db_url: str
) -> None:
    write_dataset(pytester.path)
    config = write_config(pytester.path, "evals.toml", label="good")
    result = pytester.runpytest("--evalkit", str(config), "--collect-only", "-q")
    result.stdout.fnmatch_lines(["evals.toml::c00", "evals.toml::c29", "30 tests collected*"])
    assert runs(db_url) == []


def test_a_failing_case_shows_why_with_its_input_expected_value_and_output(
    pytester: pytest.Pytester, db_url: str
) -> None:
    write_dataset(pytester.path)
    config = write_config(pytester.path, "evals.toml", label="bad", accuracy=0.0)
    result = pytester.runpytest("--evalkit", str(config), "-k", "c04")
    result.assert_outcomes(failed=1, deselected=CASES - 1)
    result.stdout.fnmatch_lines(
        [
            "*evalkit case c04*",
            "evalkit case 'c04' of run * (bad)",
            "  exact 0.000 < 0.5",
            'input:    {"question": "question 4"}',
            "expected: answer 4",
            "output:   no idea",
        ]
    )
    assert result.ret == 1


def test_tags_are_markers_and_the_selection_is_what_runs(
    pytester: pytest.Pytester, db_url: str
) -> None:
    write_dataset(pytester.path)
    config = write_config(pytester.path, "evals.toml", label="sel")
    # --strict-markers: the plugin registers every tag it makes a marker.
    result = pytester.runpytest("--evalkit", str(config), "-m", "billing", "--strict-markers")
    result.assert_outcomes(passed=10, deselected=20)
    (run,) = runs(db_url)
    assert run.case_filter["cases"] == [f"c{i:02d}" for i in range(0, CASES, 3)]
    assert run.cases_total == 10
    result = pytester.runpytest("--evalkit", str(config), "-m", "evalkit and not account")
    result.assert_outcomes(passed=20, deselected=10)


def test_a_tag_named_like_a_pytest_marker_stays_a_keyword(
    pytester: pytest.Pytester, db_url: str
) -> None:
    write_dataset(pytester.path)
    config = write_config(pytester.path, "evals.toml", label="kw")
    # "skip" would skip the case as a marker; as a keyword it only selects.
    result = pytester.runpytest("--evalkit", str(config), "-k", "skip")
    result.assert_outcomes(passed=10, deselected=20)
    result = pytester.runpytest("--evalkit", str(config), "-k", "dev and billing")
    result.assert_outcomes(passed=5, deselected=25)


def test_a_selection_larger_than_a_filter_runs_every_case(
    pytester: pytest.Pytester, db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pytest_run, "MAX_FILTER_CASES", 5)
    write_dataset(pytester.path)
    config = write_config(pytester.path, "evals.toml", label="wide")
    result = pytester.runpytest("--evalkit", str(config), "-m", "billing")
    result.assert_outcomes(passed=10, deselected=20)
    (run,) = runs(db_url)
    assert run.cases_total == CASES
    assert run.case_filter["cases"] == []


def test_deselecting_every_case_runs_nothing(pytester: pytest.Pytester, db_url: str) -> None:
    write_dataset(pytester.path)
    config = write_config(pytester.path, "evals.toml", label="none")
    baseline_run(pytester.path)
    args = ["--evalkit", str(config), "--evalkit-baseline", "label:base"]
    result = pytester.runpytest(*args, "-k", "nothing_matches")
    result.assert_outcomes(deselected=CASES)
    assert "gate against" not in result.stdout.str()
    assert result.ret == pytest.ExitCode.NO_TESTS_COLLECTED
    result.stdout.fnmatch_lines(["none: no case selected, not run"])
    assert [r.label for r in runs(db_url)] == ["base"]


def test_thresholds_and_ungated_scorers(pytester: pytest.Pytester, db_url: str) -> None:
    write_dataset(pytester.path)
    # A wrong answer shares the word "answer" with none: token_f1 is 0 but ungated.
    config = write_config(pytester.path, "evals.toml", label="thr", accuracy=0.0)
    result = pytester.runpytest("--evalkit", str(config), "--evalkit-threshold", "0")
    result.assert_outcomes(passed=CASES)
    result = pytester.runpytest("--evalkit", str(config), "--evalkit-threshold", "exact=0")
    result.assert_outcomes(passed=CASES)
    result = pytester.runpytest("--evalkit", str(config), "--evalkit-threshold", "exact=2")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(["*--evalkit-threshold: 'exact=2' must be between 0 and 1*"])


def test_xfail_reports_failing_cases_as_expected_failures(
    pytester: pytest.Pytester, db_url: str
) -> None:
    write_dataset(pytester.path)
    config = write_config(pytester.path, "evals.toml", label="half", accuracy=0.5)
    result = pytester.runpytest("--evalkit", str(config), "--evalkit-failing-cases", "xfail")
    outcomes = result.parseoutcomes()
    assert outcomes["passed"] + outcomes["xfailed"] == CASES
    assert 0 < outcomes["xfailed"] < CASES
    assert "failed" not in outcomes
    assert result.ret == 0


def test_target_errors_fail_even_as_xfail(pytester: pytest.Pytester, db_url: str) -> None:
    write_dataset(pytester.path, n=6)
    target = 'type = "fake"\nfailure_rate = 0.95\nseed = 5'
    extra = "\n[options.retry]\nmax_attempts = 1\nbase_delay = 0"
    config = write_config(pytester.path, "evals.toml", label="err", target=target, extra=extra)
    result = pytester.runpytest("--evalkit", str(config), "--evalkit-failing-cases", "xfail")
    outcomes = result.parseoutcomes()
    assert outcomes.get("failed", 0) >= 1
    assert "xfailed" not in outcomes
    result.stdout.fnmatch_lines(["  target error: *fake transient failure*"])
    assert result.ret == 1


def test_a_run_that_cannot_be_created_fails_every_case(
    pytester: pytest.Pytester, db_url: str
) -> None:
    write_dataset(pytester.path, n=3)
    target = 'type = "prompt"\nmodel = "no-such-model"\ntemplate = "{{question}}"'
    config = write_config(pytester.path, "evals.toml", label="bad", target=target)
    result = pytester.runpytest("--evalkit", str(config))
    result.assert_outcomes(failed=3)
    result.stdout.fnmatch_lines(["  the run could not be created: *no-such-model*"])
    result.stdout.fnmatch_lines(["bad: the run could not be created: *"])


def test_scores_are_recorded_as_junit_properties(pytester: pytest.Pytester, db_url: str) -> None:
    write_dataset(pytester.path, n=3)
    config = write_config(pytester.path, "evals.toml", label="junit")
    result = pytester.runpytest("--evalkit", str(config), "--junitxml", "out.xml")
    result.assert_outcomes(passed=3)
    (run,) = runs(db_url)
    tree = ET.parse(pytester.path / "out.xml")  # noqa: S314 - written by this test
    case = tree.find(".//testcase[@name='c01']")
    assert case is not None
    props = {p.get("name"): p.get("value") for p in case.iter("property")}
    assert props == {"evalkit_run": run.id, "exact": "1.0000", "token_f1": "1.0000"}


def test_configs_from_the_ini_file(pytester: pytest.Pytester, db_url: str) -> None:
    write_dataset(pytester.path, n=4)
    write_config(pytester.path, "evals.toml", label="ini")
    pytester.makeini("[pytest]\nevalkit_configs = evals.toml\nevalkit_failing_cases = xfail\n")
    result = pytester.runpytest()
    result.assert_outcomes(passed=4)
    baseline_run(pytester.path, label="ini")
    pytester.makeini(
        "[pytest]\nevalkit_configs = evals.toml\nevalkit_baseline = label:ini\n"
        "evalkit_failing_cases = xfail\n"
    )
    result = pytester.runpytest()
    result.assert_outcomes(passed=4)
    result.stdout.fnmatch_lines(["gate against *", "  PASS: no regression"])
    pytester.makeini("[pytest]\nevalkit_configs = evals.toml\nevalkit_failing_cases = maybe\n")
    result = pytester.runpytest()
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(["*evalkit_failing_cases must be fail or xfail, not 'maybe'*"])


def test_a_matrix_config_is_a_collection_error(pytester: pytest.Pytester, db_url: str) -> None:
    write_dataset(pytester.path, n=2)
    target = 'type = "prompt"\nmodel = "claude-opus-5-5"\ntemplate = "{{question}}"'
    extra = '\n[matrix]\nmodel = ["claude-opus-5-5", "claude-sonnet-5-5"]'
    config = write_config(pytester.path, "evals.toml", label="m", target=target, extra=extra)
    result = pytester.runpytest("--evalkit", str(config))
    assert_collection_error(result, ["*evals.toml: a ?matrix? config expands into several runs*"])


def test_an_invalid_config_is_a_collection_error(pytester: pytest.Pytester, db_url: str) -> None:
    write_dataset(pytester.path, n=2)
    config = write_config(pytester.path, "evals.toml", label="x", extra="\nsurprise = 1")
    result = pytester.runpytest("--evalkit", str(config))
    assert_collection_error(result, ["*--evalkit *evals.toml: *surprise*"])


def test_a_filter_that_selects_nothing_is_a_collection_error(
    pytester: pytest.Pytester, db_url: str
) -> None:
    write_dataset(pytester.path, n=2)
    config = write_config(
        pytester.path, "evals.toml", label="x", extra='\n[filter]\nsplit = "nope"'
    )
    result = pytester.runpytest("--evalkit", str(config))
    assert_collection_error(result, ["*evals.toml: the filter selects no cases*"])


def test_an_unknown_project_is_a_collection_error(pytester: pytest.Pytester, db_url: str) -> None:
    write_dataset(pytester.path, n=2)
    config = write_config(pytester.path, "evals.toml", label="x")
    result = pytester.runpytest("--evalkit", str(config), "--evalkit-project", "nowhere")
    assert_collection_error(result, ["*project nowhere not found*"])


def test_the_database_can_be_named_on_the_command_line(
    pytester: pytest.Pytester, db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVALKIT_DATABASE_URL", "sqlite:////nonexistent/dir/x.db")
    write_dataset(pytester.path, n=2)
    config = write_config(pytester.path, "evals.toml", label="url")
    result = pytester.runpytest("--evalkit", str(config), "--evalkit-database-url", db_url)
    result.assert_outcomes(passed=2)
    assert [r.label for r in runs(db_url)] == ["url"]


def test_bad_settings_are_a_collection_error(
    pytester: pytest.Pytester, db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVALKIT_REQUIRE_AUTH", "perhaps")
    write_dataset(pytester.path, n=2)
    config = write_config(pytester.path, "evals.toml", label="x")
    result = pytester.runpytest("--evalkit", str(config))
    assert_collection_error(result, ["*EVALKIT_REQUIRE_AUTH*"])


def test_an_error_executing_the_run_fails_its_cases(
    pytester: pytest.Pytester, db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def held(self: Runner, run_id: str) -> None:
        raise PreconditionError(f"run {run_id} is held by another process")

    monkeypatch.setattr(Runner, "execute", held)
    write_dataset(pytester.path, n=2)
    config = write_config(pytester.path, "evals.toml", label="held")
    result = pytester.runpytest("--evalkit", str(config))
    result.assert_outcomes(failed=2)
    result.stdout.fnmatch_lines(
        [
            "  run * is pending with no result for the case: run * is held by another process",
            "held: run * pending, 0 cases: 0 passed, 0 below the threshold, 0 with errors",
            "  error: run * is held by another process",
        ]
    )


def test_an_unexpected_collection_error_shows_its_traceback(
    pytester: pytest.Pytester, db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(self: pytest_run.State, path: Path) -> None:
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(pytest_run.State, "load", broken)
    write_dataset(pytester.path, n=2)
    config = write_config(pytester.path, "evals.toml", label="x")
    result = pytester.runpytest("--evalkit", str(config))
    assert_collection_error(result, ["*RuntimeError: disk on fire*"])


# --- The session gate -----------------------------------------------------------


def test_the_session_fails_on_a_regression(pytester: pytest.Pytester, db_url: str) -> None:
    write_dataset(pytester.path)
    baseline_run(pytester.path)
    config = write_config(pytester.path, "evals.toml", label="base", accuracy=0.0)
    # The candidate has the baseline's label: the baseline is resolved before it runs.
    result = pytester.runpytest(
        "--evalkit", str(config), "--evalkit-baseline", "label:base",
        "--evalkit-failing-cases", "xfail",
    )  # fmt: skip
    result.assert_outcomes(xfailed=CASES)
    base, cand = runs(db_url)
    result.stdout.fnmatch_lines(
        [
            f"gate against {base.id}:",
            f"  baseline {base.id}  candidate {cand.id}  alpha 0.05",
            "  exact * worse",
            "  FAIL: exact",
        ]
    )
    assert result.ret == 1


def test_the_session_passes_without_a_regression(pytester: pytest.Pytester, db_url: str) -> None:
    write_dataset(pytester.path)
    baseline_run(pytester.path)
    config = write_config(pytester.path, "evals.toml", label="cand")
    result = pytester.runpytest("--evalkit", str(config), "--evalkit-baseline", "cand=label:base")
    result.assert_outcomes(passed=CASES)
    result.stdout.fnmatch_lines(["  PASS: no regression"])
    assert result.ret == 0


def test_gate_options_reach_the_comparison(pytester: pytest.Pytester, db_url: str) -> None:
    write_dataset(pytester.path)
    baseline_run(pytester.path)
    config = write_config(pytester.path, "evals.toml", label="cand", accuracy=0.8)
    args = ["--evalkit", str(config), "--evalkit-baseline", "label:base"]
    args += ["--evalkit-failing-cases", "xfail"]
    result = pytester.runpytest(*args)
    assert result.ret == 1
    result = pytester.runpytest(*args, "--evalkit-min-effect", "0.5")
    result.stdout.fnmatch_lines(["  PASS: no regression"])
    assert result.ret == 0
    result = pytester.runpytest(*args, "--evalkit-metric", "token_f1")
    result.stdout.fnmatch_lines(["  token_f1 * worse", "  FAIL: token_f1"])
    assert result.ret == 1
    result = pytester.runpytest(*args, "--evalkit-metric", "nope")
    result.stdout.fnmatch_lines(["  cannot gate: *"])
    assert result.ret == 3


def test_a_baseline_for_another_label_does_not_gate(pytester: pytest.Pytester, db_url: str) -> None:
    write_dataset(pytester.path)
    baseline_run(pytester.path)
    config = write_config(pytester.path, "evals.toml", label="cand", accuracy=0.0)
    result = pytester.runpytest(
        "--evalkit", str(config), "--evalkit-baseline", "other=label:base",
        "--evalkit-failing-cases", "xfail",
    )  # fmt: skip
    result.assert_outcomes(xfailed=CASES)
    assert "gate against" not in result.stdout.str()
    assert result.ret == 0


def test_runs_that_cannot_be_compared_exit_3(pytester: pytest.Pytester, db_url: str) -> None:
    write_dataset(pytester.path)
    baseline_run(pytester.path)
    write_dataset(pytester.path, "other.jsonl", n=5)
    config = write_config(
        pytester.path, "evals.toml", label="other", dataset="other", data="other.jsonl"
    )
    result = pytester.runpytest("--evalkit", str(config), "--evalkit-baseline", "label:base")
    result.assert_outcomes(passed=5)
    result.stdout.fnmatch_lines(["gate against *", "  cannot gate: *"])
    assert result.ret == 3


def test_a_run_that_did_not_complete_cannot_be_gated(
    pytester: pytest.Pytester, db_url: str
) -> None:
    write_dataset(pytester.path, n=3)
    baseline_run(pytester.path)
    target = 'type = "prompt"\nmodel = "no-such-model"\ntemplate = "{{question}}"'
    config = write_config(pytester.path, "evals.toml", label="bad", target=target)
    result = pytester.runpytest("--evalkit", str(config), "--evalkit-baseline", "label:base")
    result.assert_outcomes(failed=3)
    result.stdout.fnmatch_lines(["  cannot gate: run (not created) did not complete: *"])
    assert result.ret == 3


def test_a_missing_baseline_is_a_collection_error(pytester: pytest.Pytester, db_url: str) -> None:
    write_dataset(pytester.path, n=2)
    config = write_config(pytester.path, "evals.toml", label="x")
    result = pytester.runpytest("--evalkit", str(config), "--evalkit-baseline", "label:nope")
    assert_collection_error(result, ["*no completed run labelled 'nope'*"])


def test_two_configs_in_one_session_gate_separately(pytester: pytest.Pytester, db_url: str) -> None:
    write_dataset(pytester.path)
    baseline_run(pytester.path)
    good = write_config(pytester.path, "good.toml", label="good")
    bad = write_config(pytester.path, "bad.toml", label="bad", accuracy=0.0)
    result = pytester.runpytest(
        "--evalkit", str(good), "--evalkit", str(bad), "--evalkit-baseline", "label:base",
        "--evalkit-failing-cases", "xfail",
    )  # fmt: skip
    result.assert_outcomes(passed=CASES, xfailed=CASES)
    result.stdout.fnmatch_lines(
        ["good: run *", "*PASS: no regression", "bad: run *", "*FAIL: exact"]
    )
    assert result.ret == 1


# --- Pure parts -----------------------------------------------------------------


def test_parse_thresholds() -> None:
    assert parse_thresholds([]) == (0.5, {})
    assert parse_thresholds(["0.8", "exact=1", "f1=0.25"]) == (0.8, {"exact": 1.0, "f1": 0.25})
    for bad, message in [
        ("x", "not a number"),
        ("nan", "between 0 and 1"),
        ("=0.5", "names no scorer"),
        ("a=-1", "between 0 and 1"),
    ]:
        with pytest.raises(ValueError, match=message):
            parse_thresholds([bad])


def test_parse_baselines() -> None:
    assert parse_baselines(["label:main"]) == {None: "label:main"}
    assert parse_baselines(["a=label:x", "b=abc"]) == {"a": "label:x", "b": "abc"}
    for bad in (["=x"], ["a="], [" "], ["x", "y"], ["a=x", "a=y"]):
        with pytest.raises(pytest.UsageError):
            parse_baselines(bad)


def row(sample: int = 0, status: str = "ok", **scores: float | None) -> ResultRow:
    entries = {k: {"value": v, "detail": f"{k} says so"} for k, v in scores.items()}
    return ResultRow(sample, status, "out", "boom" if status != "ok" else "", entries)


SCORERS = [("exact", True), ("f1", False)]


def test_a_case_passes_when_every_gated_mean_reaches_its_threshold() -> None:
    v = case_verdict([row(exact=1.0, f1=0.0)], SCORERS, 0.5, {})
    assert v.passed
    assert v.scores == {"exact": 1.0, "f1": 0.0}
    assert v.outputs == ["out"]
    # Means over samples: 2 of 3 passes is 0.667.
    rows = [row(0, exact=1.0), row(1, exact=0.0), row(2, exact=1.0)]
    assert case_verdict(rows, SCORERS, 0.5, {}).passed
    v = case_verdict(rows, SCORERS, 0.5, {"exact": 0.9})
    assert v.failures == ["exact 0.667 < 0.9 (exact says so)"]
    assert not v.errored


def test_unscored_errored_and_missing_cases_fail() -> None:
    v = case_verdict([row(exact=None)], SCORERS, 0.5, {})
    assert v.failures == ["exact could not be scored: exact says so"]
    v = case_verdict([ResultRow(0, "ok", None, "", {})], SCORERS, 0.5, {})
    assert v.failures == ["exact could not be scored"]
    assert v.outputs == []
    v = case_verdict([row(0, exact=1.0), row(1, status="error")], SCORERS, 0.5, {})
    assert v.failures == ["sample 1: target error: boom"]
    assert v.errored
    assert v.scores["exact"] == 1.0
    v = case_verdict([ResultRow(0, "error", None, "", {})], SCORERS, 0.5, {})
    assert v.failures == ["target error: error"]
    v = case_verdict([], SCORERS, 0.5, {}, missing="run x is failed")
    assert v.failures == ["run x is failed"]
    assert v.scores == {"exact": None, "f1": None}


def test_failure_text_clips_long_values() -> None:
    config = RunConfig.model_validate(
        {"dataset": {"name": "d"}, "target": {"type": "fake"}, "scorers": [{"type": "exact"}]}
    )
    case = Case(id="c", input="q" * 5000)
    loaded = pytest_run.LoadedConfig(Path("x.toml"), config, [case], None, 0.5, {})
    verdict = pytest_run.Verdict(["exact 0.000 < 0.5"], {}, ["a", "b"])
    text = pytest_run.failure_text(case, verdict, loaded)
    lines = text.splitlines()
    assert lines[0] == "evalkit case 'c' of run (not created) (no label)"
    assert lines[2] == "input:    " + "q" * 1997 + "..."
    assert lines[3:] == ["output 0: a", "output 1: b"]


# --- Assertion helpers ----------------------------------------------------------


def test_score_runs_a_model_free_scorer() -> None:
    assert score("exact", "Paris", expected="Paris").value == 1.0
    assert score("exact", "paris", expected="Paris").value == 0.0
    regex = {"type": "regex", "pattern": r"\d+ days"}
    assert score(regex, "within 14 days").value == 1.0
    result = score({"type": "numeric", "abs_tol": 0.5}, "about 41.8", expected=42)
    assert result.value == 1.0


def test_score_refuses_what_it_cannot_run() -> None:
    with pytest.raises(ValueError, match="calls a model"):
        score({"type": "judge", "rubric": "5: right"}, "x")
    with pytest.raises(ValueError, match="not a valid scorer"):
        score("nonsense", "x")
    with pytest.raises(ValueError, match="invalid pattern"):
        score({"type": "regex", "pattern": "("}, "x")
    with pytest.raises(ValueError, match="not a valid case"):
        score("exact", "x", input="")


def test_assert_score_passes_and_fails_with_the_reason() -> None:
    assert assert_score("Paris", "exact", expected="Paris").value == 1.0
    f1 = assert_score("red green blue", "token_f1", expected="red green black", at_least=0.6)
    assert f1.value == pytest.approx(2 / 3)
    with pytest.raises(pytest.fail.Exception, match=r"exact 0.000 < 1\n"):
        assert_score("Lyon", "exact", expected="Paris")
    with pytest.raises(pytest.fail.Exception, match="numeric could not score"):
        assert_score("42", {"type": "numeric"})


def test_assert_score_in_a_users_test(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        """
        from evalkit.pytest_plugin import assert_score

        def test_reply():
            assert_score("Refunds take 5 days", {"type": "regex", "pattern": "[0-9]+ days"})

        def test_wrong():
            assert_score("Refunds are quick", {"type": "regex", "pattern": "[0-9]+ days"})
        """
    )
    result = pytester.runpytest()
    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(["E       Failed: regex 0.000 < 1", "E       output:   *"])


def test_assert_no_regression(db_url: str, tmp_path: Path) -> None:
    write_dataset(tmp_path)
    baseline_run(tmp_path)
    write_config(tmp_path, "good.toml", label="good")
    write_config(tmp_path, "bad.toml", label="bad", accuracy=0.0)
    assert cli_main(["run", str(tmp_path / "good.toml")]) == 0
    assert cli_main(["run", str(tmp_path / "bad.toml")]) == 0
    report = assert_no_regression("label:base", "label:good")
    assert report.passed
    with pytest.raises(pytest.fail.Exception, match=r"regression in exact\n(.|\n)*FAIL: exact"):
        assert_no_regression("label:base", "label:bad", database_url=db_url, project="default")
    assert assert_no_regression("label:base", "label:bad", metrics=["exact"], min_effect=1.0).passed


def test_assert_no_regression_reports_bad_settings(
    db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="project nowhere not found"):
        assert_no_regression("a", "b", project="nowhere")
    monkeypatch.setenv("EVALKIT_REQUIRE_AUTH", "perhaps")
    with pytest.raises(ValueError, match="EVALKIT_REQUIRE_AUTH"):
        assert_no_regression("a", "b")


def test_the_plugin_module_imports_nothing_heavy() -> None:
    """The plugin module itself names only the standard library and pytest."""
    source = Path(pytest_plugin.__file__).read_text()
    top = source.split("if TYPE_CHECKING:")[0]
    imports = [line for line in top.splitlines() if line.startswith(("import ", "from "))]
    assert all(not line.startswith(("from evalkit", "import evalkit")) for line in imports)
    assert "evalkit.pytest_run" in sys.modules
