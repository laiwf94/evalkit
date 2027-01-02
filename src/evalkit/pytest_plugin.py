"""evalkit as a pytest plugin: run configs become test items, one per case.

Registered through the ``pytest11`` entry point, so installing evalkit is
enough. It does nothing unless asked::

    pytest --evalkit evals/support.toml --evalkit-baseline label:main

* Every case the config selects is a test item, ``CONFIG::CASE_ID``. Its tags
  are markers (``-m billing``) and keywords (``-k billing``), and every item
  has the ``evalkit`` marker. ``-k`` and ``-m`` choose which cases are run.
* The config is run once, when its first item runs, as an ordinary evalkit run
  stored in the configured database (``EVALKIT_DATABASE_URL``). A case passes
  when the target answered and every gated scorer's mean over the case's
  samples is at least the threshold (0.5 unless ``--evalkit-threshold`` says
  otherwise). ``--evalkit-failing-cases xfail`` reports a failing case as an
  expected failure, so that only target errors and the gate fail the session.
* With a baseline, the run is compared with it after the last test, as
  ``evalkit gate`` compares two runs, and the session fails with exit code 1
  on a regression, or 3 when the runs cannot be compared (evalkit's codes).

``assert_score`` and ``score`` grade one output with a built-in scorer inside
any test, and ``assert_no_regression`` gates two stored runs.

Only the standard library and pytest are imported here, so a test session
that does not use ``--evalkit`` never loads the rest of evalkit (1.5 s of
imports, against 0.07 s for this module); the work is in ``evalkit.pytest_run``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from evalkit.datasets import Case
    from evalkit.pytest_run import LoadedConfig, State
    from evalkit.report import CompareReport
    from evalkit.scorers.base import ScoreResult

# A case passes when each gated scorer's mean is at least this (as ``evalkit
# report samples`` and ``evalkit report rag`` count a pass).
DEFAULT_THRESHOLD = 0.5
# Tags that would change how pytest runs an item if they became markers, or that
# ``-m`` cannot name. They stay keywords for ``-k``.
RESERVED_MARKERS = frozenset(
    {
        "evalkit",
        "filterwarnings",
        "parametrize",
        "skip",
        "skipif",
        "tryfirst",
        "trylast",
        "usefixtures",
        "xfail",
        "and",
        "or",
        "not",
        "True",
        "False",
        "None",
    }
)
# The characters ``-m`` accepts in a marker name.
_MARKER = re.compile(r"^[\w:+\-./]+$")

STATE: pytest.StashKey[State] = pytest.StashKey()


def _run_module() -> ModuleType:
    from evalkit import pytest_run  # noqa: PLC0415 - heavy, and only with --evalkit

    return pytest_run


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("evalkit", "evalkit: run configs as test cases")
    group.addoption(
        "--evalkit",
        action="append",
        default=[],
        metavar="CONFIG",
        help="collect every case of this evalkit run config as a test (repeatable)",
    )
    group.addoption(
        "--evalkit-baseline",
        action="append",
        default=[],
        metavar="[LABEL=]RUN",
        help="after the tests, gate each run against this run (an id or label:NAME); "
        "LABEL=RUN for the config with that label only (repeatable)",
    )
    group.addoption(
        "--evalkit-threshold",
        action="append",
        default=[],
        metavar="[NAME=]V",
        help=f"the score a case needs on every gated scorer (default {DEFAULT_THRESHOLD}); "
        "NAME=V for one scorer (repeatable)",
    )
    group.addoption(
        "--evalkit-failing-cases",
        choices=("fail", "xfail"),
        default=None,
        help="report a case below the threshold as a failure (default) or an expected "
        "failure, so that only errors and the gate fail the session",
    )
    group.addoption(
        "--evalkit-alpha", type=float, default=0.05, help="the gate's significance level"
    )
    group.addoption(
        "--evalkit-min-effect",
        type=float,
        default=0.0,
        help="the smallest drop the gate calls a regression",
    )
    group.addoption(
        "--evalkit-metric",
        action="append",
        default=[],
        metavar="NAME",
        help="gate only these metrics (repeatable; default: every gated scorer)",
    )
    group.addoption(
        "--evalkit-allow-judge-change",
        action="store_true",
        default=False,
        help="gate metrics whose judge differs between the runs",
    )
    group.addoption(
        "--evalkit-project",
        default=None,
        metavar="SLUG",
        help="the project to run in (default: EVALKIT_PROJECT, else default)",
    )
    group.addoption(
        "--evalkit-database-url",
        default=None,
        metavar="URL",
        help="the database to store runs in (default: EVALKIT_DATABASE_URL)",
    )
    parser.addini("evalkit_configs", "run configs collected as tests", type="paths", default=[])
    parser.addini("evalkit_baseline", "the run to gate against ([LABEL=]RUN)", default="")
    parser.addini("evalkit_failing_cases", "fail (default) or xfail for a case below the threshold")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "evalkit: a case of an evalkit run config")
    paths = [Path(p) for p in config.getoption("evalkit")]
    paths += [Path(p) for p in config.getini("evalkit_configs")]
    if not paths:
        return
    baselines = list(config.getoption("evalkit_baseline"))
    if not baselines and config.getini("evalkit_baseline"):
        baselines = [str(config.getini("evalkit_baseline"))]
    failing = config.getoption("evalkit_failing_cases") or config.getini("evalkit_failing_cases")
    if failing not in ("", "fail", "xfail"):
        raise pytest.UsageError(f"evalkit_failing_cases must be fail or xfail, not {failing!r}")
    try:
        default, per_metric = parse_thresholds(config.getoption("evalkit_threshold"))
    except ValueError as exc:
        raise pytest.UsageError(f"--evalkit-threshold: {exc}") from None
    options = _run_module().Options(
        paths=list(dict.fromkeys(p.resolve() for p in paths)),
        baselines=parse_baselines(baselines),
        threshold=default,
        thresholds=per_metric,
        xfail=failing == "xfail",
        alpha=config.getoption("evalkit_alpha"),
        min_effect=config.getoption("evalkit_min_effect"),
        metrics=list(config.getoption("evalkit_metric")),
        allow_judge_change=config.getoption("evalkit_allow_judge_change"),
        project=config.getoption("evalkit_project") or "",
        database_url=config.getoption("evalkit_database_url") or "",
    )
    config.stash[STATE] = _run_module().State(options)


def pytest_unconfigure(config: pytest.Config) -> None:
    state = config.stash.get(STATE, None)
    if state is not None:
        state.close()


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(
    session: pytest.Session, config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Add every config's cases before ``-k`` and ``-m`` choose among the items."""
    state = config.stash.get(STATE, None)
    if state is None:
        return
    for path in state.options.paths:
        # genitems reports the collection as pytest reports any file's, so the
        # counts, --collect-only and a broken config's error look the same.
        items.extend(session.genitems(EvalConfig.from_parent(session, path=path)))


@pytest.hookimpl(tryfirst=True)
def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Gate each executed run against its baseline; fail the session on a regression."""
    state = session.config.stash.get(STATE, None)
    if state is None:
        return
    worst = state.gate()
    if worst is not None and exitstatus in (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED):
        session.exitstatus = max(int(session.exitstatus), worst)


def pytest_terminal_summary(terminalreporter: Any, exitstatus: int, config: pytest.Config) -> None:
    state = config.stash.get(STATE, None)
    if state is None or not state.runs:
        return
    terminalreporter.write_sep("=", "evalkit")
    for line in state.summary_lines():
        terminalreporter.write_line(line)


class EvalConfig(pytest.File):
    """A run config: one item per case it selects. The run itself is executed by
    the first of its items that runs."""

    loaded: LoadedConfig

    def collect(self) -> Iterator[EvalCase]:
        state = self.config.stash[STATE]
        try:
            self.loaded = state.load(self.path)
        except ValueError as exc:
            raise EvalConfigError(f"--evalkit {self.path}: {exc}") from None
        for case in self.loaded.cases:
            item = EvalCase.from_parent(self, name=case.id, case=case)
            item.add_marker("evalkit")
            for tag in case.tags:
                item.extra_keyword_matches.add(tag)
                if tag not in RESERVED_MARKERS and _MARKER.match(tag):
                    self.config.addinivalue_line("markers", f"{tag}: an evalkit case tag")
                    item.add_marker(tag)
            if case.split is not None:
                item.extra_keyword_matches.add(case.split)
            yield item

    # pytest's Collector narrows Node.repr_failure the same way.
    def repr_failure(self, excinfo: pytest.ExceptionInfo[BaseException]) -> str:  # type: ignore[override]
        if isinstance(excinfo.value, EvalConfigError):
            return str(excinfo.value)
        return str(super().repr_failure(excinfo))


class EvalConfigError(Exception):
    """A run config that cannot be collected: invalid, a matrix, or naming a
    dataset, project or baseline that is not there."""


class EvalCaseFailedError(Exception):
    """A case the target failed on or that scored below the threshold."""


class EvalCase(pytest.Item):
    """One case of a run config."""

    def __init__(self, *, case: Case, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.case = case

    def runtest(self) -> None:
        config = self.parent
        if not isinstance(config, EvalConfig):  # pragma: no cover - made only by EvalConfig
            raise TypeError("an evalkit case belongs to a run config")
        state = self.config.stash[STATE]
        loaded = config.loaded
        # The first item to run executes the run; the others read its results.
        state.execute(
            loaded,
            {
                item.case.id
                for item in self.session.items
                if isinstance(item, EvalCase) and item.parent is config
            },
        )
        verdict = loaded.verdict(self.case.id)
        self.user_properties.append(("evalkit_run", loaded.run_id or ""))
        for name, value in verdict.scores.items():
            self.user_properties.append((name, "" if value is None else f"{value:.4f}"))
        if verdict.passed:
            return
        if state.options.xfail and not verdict.errored:
            pytest.xfail("; ".join(verdict.failures))
        raise EvalCaseFailedError(_run_module().failure_text(self.case, verdict, loaded))

    def repr_failure(
        self,
        excinfo: pytest.ExceptionInfo[BaseException],
        style: Any = None,
    ) -> str:
        if isinstance(excinfo.value, EvalCaseFailedError):
            return str(excinfo.value)
        return str(super().repr_failure(excinfo, style=style))

    def reportinfo(self) -> tuple[Path, int | None, str]:
        return self.path, None, f"evalkit case {self.case.id}"


def parse_thresholds(raw: Sequence[str]) -> tuple[float, dict[str, float]]:
    """``--evalkit-threshold`` values: ``V`` sets the default, ``NAME=V`` one
    scorer's; each between 0 and 1. Raises ValueError."""
    default = DEFAULT_THRESHOLD
    per_metric: dict[str, float] = {}
    for item in raw:
        name, sep, value = item.rpartition("=")
        try:
            number = float(value)
        except ValueError:
            raise ValueError(f"{item!r} is not a number or NAME=NUMBER") from None
        if not math.isfinite(number) or not 0 <= number <= 1:
            raise ValueError(f"{item!r} must be between 0 and 1")
        if not sep:
            default = number
        elif not name:
            raise ValueError(f"{item!r} names no scorer")
        else:
            per_metric[name] = number
    return default, per_metric


def parse_baselines(raw: Sequence[str]) -> dict[str | None, str]:
    """``--evalkit-baseline`` values: ``RUN`` for every config, ``LABEL=RUN`` for
    the config with that label (a run reference never contains ``=``)."""
    found: dict[str | None, str] = {}
    for item in raw:
        label, sep, ref = item.rpartition("=")
        key = label if sep else None
        if not ref.strip() or (sep and not label):
            raise pytest.UsageError(f"--evalkit-baseline {item!r}: give RUN or LABEL=RUN")
        if key in found:
            which = f"label {key!r}" if key is not None else "every config"
            raise pytest.UsageError(f"--evalkit-baseline: two baselines for {which}")
        found[key] = ref.strip()
    return found


def score(
    scorer: str | Mapping[str, Any],
    output: str,
    *,
    expected: Any = None,
    input: Any = "(assertion)",
    tags: Sequence[str] = (),
    metadata: Mapping[str, Any] | None = None,
) -> ScoreResult:
    """Grade ``output`` with one scorer, given by type (``"exact"``) or as the
    table a run config would have (``{"type": "regex", "pattern": "..."}``).
    Raises ValueError for a scorer that is not valid or that calls a model
    (judges and embeddings need a run config: run them with ``--evalkit``)."""
    result: ScoreResult = _run_module().score(
        scorer, output, expected=expected, input=input, tags=tags, metadata=metadata
    )
    return result


def assert_score(
    output: str,
    scorer: str | Mapping[str, Any],
    *,
    expected: Any = None,
    at_least: float = 1.0,
    input: Any = "(assertion)",
    tags: Sequence[str] = (),
    metadata: Mapping[str, Any] | None = None,
) -> ScoreResult:
    """Fail the test unless ``scorer`` gives ``output`` at least ``at_least`` (a
    pass, for a pass/fail scorer). Returns the score."""
    __tracebackhide__ = True
    result = score(scorer, output, expected=expected, input=input, tags=tags, metadata=metadata)
    name = scorer if isinstance(scorer, str) else scorer.get("name") or scorer.get("type")
    if result.value is None:
        pytest.fail(f"{name} could not score the output: {result.detail}\noutput: {output!r}")
    if result.value < at_least:
        why = f" ({result.detail})" if result.detail else ""
        shown = f"\nexpected: {expected!r}" if expected is not None else ""
        pytest.fail(f"{name} {result.value:.3f} < {at_least:g}{why}\noutput:   {output!r}{shown}")
    return result


def assert_no_regression(
    baseline: str,
    candidate: str,
    *,
    alpha: float = 0.05,
    min_effect: float = 0.0,
    metrics: Sequence[str] | None = None,
    allow_judge_change: bool = False,
    database_url: str | None = None,
    project: str | None = None,
) -> CompareReport:
    """Fail the test if ``candidate`` is worse than ``baseline`` (run ids or
    ``label:NAME``) on a gated metric, as ``evalkit gate`` decides. Reads
    ``database_url``, else ``EVALKIT_DATABASE_URL``; ``project``, else
    ``EVALKIT_PROJECT``, else the default project."""
    __tracebackhide__ = True
    report: CompareReport
    report, text = _run_module().compare(
        baseline,
        candidate,
        alpha=alpha,
        min_effect=min_effect,
        metrics=list(metrics) if metrics else None,
        allow_judge_change=allow_judge_change,
        database_url=database_url or "",
        project=project or "",
    )
    if not report.passed:
        pytest.fail(f"regression in {', '.join(report.failures)}\n{text}", pytrace=False)
    return report
