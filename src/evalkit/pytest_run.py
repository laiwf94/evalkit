"""The work behind the pytest plugin (``evalkit.pytest_plugin``): loading run
configs as cases, executing each as one run, deciding every case, gating the
runs and the assertion helpers. Imported only when the plugin is used."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import math
from collections.abc import Coroutine, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter, ValidationError
from sqlalchemy import select

from evalkit import audit
from evalkit.cli import App, CliError, _format_compare, chosen_project, load_run_config, resolve_run
from evalkit.config import ConfigError, Settings
from evalkit.datasets import Case, get_dataset, load_cases
from evalkit.db.models import Result, Run
from evalkit.errors import EvalkitError
from evalkit.logs import scrubber
from evalkit.report import CompareReport, compare_runs
from evalkit.runspec import MAX_FILTER_CASES, RunConfig
from evalkit.scorers import registry
from evalkit.scorers.base import ScoreResult

# What a failing item's report shows of the input, expected value and each output.
SHOWN_CHARS = 2_000
# The session gate's exit codes: pytest's "tests failed" for a regression, and 3
# when the gate cannot decide, which is also evalkit's "cannot be used".
EXIT_REGRESSION = 1
EXIT_UNUSABLE = 3
# The scorers ``score`` runs: every built-in that calls no model and reads no
# agent trajectory, and plugins.
MODEL_FREE = (
    registry.ExactSpec,
    registry.RegexSpec,
    registry.JsonSchemaSpec,
    registry.NumericSpec,
    registry.TokenF1Spec,
    registry.RankingSpec,
    registry.RefusalSpec,
    registry.PluginSpec,
)
_SCORER_SPEC: TypeAdapter[Any] = TypeAdapter(registry.ScorerSpec)


@dataclass(frozen=True)
class Options:
    """What the command line and ini file asked of the plugin."""

    paths: list[Path]
    baselines: dict[str | None, str]
    threshold: float
    thresholds: dict[str, float]
    xfail: bool = False
    alpha: float = 0.05
    min_effect: float = 0.0
    metrics: list[str] = field(default_factory=list)
    allow_judge_change: bool = False
    project: str = ""
    database_url: str = ""


@dataclass(frozen=True)
class ResultRow:
    """The parts of a stored result a verdict reads."""

    sample: int
    status: str
    output: str | None
    error: str
    scores: Mapping[str, Any]


@dataclass(frozen=True)
class Verdict:
    """One case's outcome: why it failed (nothing when it passed), its mean on
    every scorer (None where no sample was scored) and its outputs."""

    failures: list[str]
    scores: dict[str, float | None]
    outputs: list[str]
    errored: bool = False

    @property
    def passed(self) -> bool:
        return not self.failures


def case_verdict(
    rows: Sequence[ResultRow],
    scorers: Sequence[tuple[str, bool]],
    threshold: float,
    thresholds: Mapping[str, float],
    missing: str = "the case has no result",
) -> Verdict:
    """Decide one case from its results, one per sample. ``scorers`` lists each
    scorer's name and whether it is gated. The case fails if any sample has a
    target error, or if a gated scorer's mean over the samples it scored is
    below that scorer's threshold or it scored none. Ungated scorers are only
    reported."""
    if not rows:
        return Verdict([missing], {name: None for name, _ in scorers}, [], errored=True)
    ordered = sorted(rows, key=lambda r: r.sample)
    failures = [
        (f"sample {r.sample}: " if len(ordered) > 1 else "")
        + f"target error: {r.error or r.status}"
        for r in ordered
        if r.status != "ok"
    ]
    errored = bool(failures)
    scores: dict[str, float | None] = {}
    for name, gated in scorers:
        entries = [e for r in ordered if r.status == "ok" and (e := r.scores.get(name))]
        values = [float(e["value"]) for e in entries if e.get("value") is not None]
        mean = math.fsum(values) / len(values) if values else None
        scores[name] = mean
        if not gated or errored:
            continue
        need = thresholds.get(name, threshold)
        if mean is None:
            details = [e["detail"] for e in entries if e.get("detail")]
            failures.append(f"{name} could not be scored" + (f": {details[0]}" if details else ""))
        elif mean < need:
            details = [
                e["detail"]
                for e in entries
                if e.get("detail") and e.get("value") is not None and e["value"] < need
            ]
            why = f" ({details[0]})" if details else ""
            failures.append(f"{name} {mean:.3f} < {need:g}{why}")
    outputs = [r.output for r in ordered if r.output is not None]
    return Verdict(failures, scores, outputs, errored)


def _show(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= SHOWN_CHARS else text[: SHOWN_CHARS - 3] + "..."


def failure_text(case: Case, verdict: Verdict, loaded: LoadedConfig) -> str:
    """A failing item's report: why, then the input, expected value and outputs."""
    run = loaded.run_id or "(not created)"
    lines = [f"evalkit case {case.id!r} of run {run} ({loaded.label or 'no label'})"]
    lines += [f"  {failure}" for failure in verdict.failures]
    lines.append(f"input:    {_show(case.input)}")
    if case.expected is not None:
        lines.append(f"expected: {_show(case.expected)}")
    for i, output in enumerate(verdict.outputs):
        name = "output:" if len(verdict.outputs) == 1 else f"output {i}:"
        lines.append(f"{name:<9} {_show(output)}")
    return "\n".join(lines)


@dataclass
class GateOutcome:
    """A run's comparison with its baseline, or why there is none."""

    report: CompareReport | None = None
    error: str = ""


@dataclass
class LoadedConfig:
    """One collected config: its run config, its cases and, once executed, its run."""

    path: Path
    config: RunConfig
    cases: list[Case]
    baseline: str | None
    threshold: float
    thresholds: dict[str, float]
    executed: bool = False
    run_id: str | None = None
    status: str = ""
    error: str = ""
    results: dict[str, list[ResultRow]] = field(default_factory=dict)
    gate: GateOutcome | None = None

    @property
    def label(self) -> str:
        return self.config.label

    def scorers(self) -> list[tuple[str, bool]]:
        return [(s.resolved_name(), s.gate) for s in self.config.scorers]

    def verdict(self, case_id: str) -> Verdict:
        if self.run_id is None:
            missing = f"the run could not be created: {self.error}"
        else:
            missing = f"run {self.run_id} is {self.status} with no result for the case"
            if self.error:
                missing += f": {self.error}"
        return case_verdict(
            self.results.get(case_id, []),
            self.scorers(),
            self.threshold,
            self.thresholds,
            missing,
        )


def open_app(database_url: str, project: str) -> App:
    """The CLI's settings, database and providers, in the chosen project.
    Raises ValueError for bad settings or an unknown project."""
    try:
        settings = Settings.from_env()
    except ConfigError as exc:
        raise ValueError(str(exc)) from None
    if database_url:
        settings = settings.model_copy(update={"database_url": database_url})
    scrubber.register(*settings.secret_values())
    app = App(settings, io.StringIO())
    try:
        app.use_project(chosen_project(argparse.Namespace(project=project)))
    except CliError as exc:
        app.engine.dispose()
        raise ValueError(exc.message) from None
    return app


class State:
    """The session's configs and runs, and the database and event loop they share."""

    def __init__(self, options: Options) -> None:
        self.options = options
        self.runs: list[LoadedConfig] = []
        self._app: App | None = None
        self._loop: asyncio.Runner | None = None

    def app(self) -> App:
        if self._app is None:
            self._app = open_app(self.options.database_url, self.options.project)
        return self._app

    def run[T](self, coro: Coroutine[Any, Any, T]) -> T:
        if self._loop is None:
            self._loop = asyncio.Runner()
        return self._loop.run(coro)

    def close(self) -> None:
        if self._app is not None:
            self.run(self._app.aclose())
            self._app = None
        if self._loop is not None:
            self._loop.close()
            self._loop = None

    def load(self, path: Path) -> LoadedConfig:
        """Read ``path`` (importing its dataset), list the cases it selects and
        resolve its baseline now, before this session stores any run. Raises
        ValueError for a config that cannot be run."""
        app = self.app()
        try:
            config = load_run_config(path, app)
            if config.matrix is not None:
                raise ValueError(
                    "a [matrix] config expands into several runs; give one config per variant"
                )
            wanted = config.filter
            with app.sessions() as session:
                dataset = get_dataset(session, config.dataset.name, config.dataset.version)
                cases = load_cases(session, dataset, wanted.split, wanted.tags, wanted.cases)
                # Pin the version listed now, so that the run executes these cases.
                pinned = config.dataset.model_copy(update={"version": dataset.version})
                config = config.model_copy(update={"dataset": pinned})
                opts = self.options
                ref = opts.baselines.get(config.label, opts.baselines.get(None))
                baseline = resolve_run(session, ref) if ref else None
        except CliError as exc:
            raise ValueError(exc.message) from None
        except EvalkitError as exc:
            raise ValueError(exc.message) from None
        if not cases:
            raise ValueError("the filter selects no cases")
        loaded = LoadedConfig(
            path, config, cases, baseline, self.options.threshold, self.options.thresholds
        )
        self.runs.append(loaded)
        return loaded

    def execute(self, loaded: LoadedConfig, selected: set[str]) -> None:
        """Run ``loaded`` once, on the cases of it still selected after ``-k`` and
        ``-m``: as a filter on those cases when they are not all of them (and
        few enough for a filter), else on every case the config selects."""
        if loaded.executed:
            return
        loaded.executed = True
        config = loaded.config
        if len(selected) < len(loaded.cases) and len(selected) <= MAX_FILTER_CASES:
            ids = tuple(c.id for c in loaded.cases if c.id in selected)
            config = config.model_copy(
                update={"filter": config.filter.model_copy(update={"cases": ids})}
            )
        app = self.app()
        runner = app.runner()
        with audit.acting(audit.Context(audit.local_operator(), "cli", "pytest.run")):
            try:
                run_id = runner.create_run(config).id
            except EvalkitError as exc:
                loaded.error = exc.message
                return
            loaded.run_id = run_id
            try:
                self.run(runner.execute(run_id))
            except EvalkitError as exc:
                loaded.error = exc.message
        with app.sessions() as session:
            run = session.get_one(Run, run_id)
            loaded.status = run.status
            loaded.error = loaded.error or run.error
            rows = session.execute(
                select(
                    Result.case_id,
                    Result.sample,
                    Result.status,
                    Result.output,
                    Result.error,
                    Result.scores,
                ).where(Result.run_id == run_id)
            )
            for case_id, sample, status, output, error, scores in rows:
                loaded.results.setdefault(case_id, []).append(
                    ResultRow(sample, status, output, error, scores or {})
                )

    def gate(self) -> int | None:
        """Compare every executed run that has a baseline with it; the session's
        exit code if any gate failed (3 if a gate could not decide, else 1)."""
        worst: int | None = None
        for loaded in self.runs:
            if loaded.baseline is None or not loaded.executed:
                continue
            outcome = GateOutcome()
            loaded.gate = outcome
            if loaded.run_id is None or loaded.status != "completed":
                outcome.error = f"run {loaded.run_id or '(not created)'} did not complete"
                if loaded.error:
                    outcome.error += f": {loaded.error}"
            else:
                try:
                    with self.app().sessions() as session:
                        outcome.report = compare_runs(
                            session,
                            loaded.baseline,
                            loaded.run_id,
                            alpha=self.options.alpha,
                            min_effect=self.options.min_effect,
                            metrics=self.options.metrics or None,
                            allow_judge_change=self.options.allow_judge_change,
                        )
                except EvalkitError as exc:
                    outcome.error = exc.message
            if outcome.error:
                worst = EXIT_UNUSABLE
            elif outcome.report is not None and not outcome.report.passed and worst is None:
                worst = EXIT_REGRESSION
        return worst

    def summary_lines(self) -> list[str]:
        """The terminal summary: each run's cases, then its gate."""
        lines: list[str] = []
        for loaded in self.runs:
            name = loaded.label or loaded.path.name
            if not loaded.executed:
                lines.append(f"{name}: no case selected, not run")
                continue
            if loaded.run_id is None:
                lines.append(f"{name}: the run could not be created: {loaded.error}")
            else:
                verdicts = [loaded.verdict(case_id) for case_id in loaded.results]
                passed = sum(v.passed for v in verdicts)
                errored = sum(v.errored for v in verdicts)
                lines.append(
                    f"{name}: run {loaded.run_id} {loaded.status}, {len(verdicts)} cases: "
                    f"{passed} passed, {len(verdicts) - passed - errored} below the threshold, "
                    f"{errored} with errors"
                )
                if loaded.error:
                    lines.append(f"  error: {loaded.error}")
            outcome = loaded.gate
            if outcome is None:
                continue
            lines.append(f"gate against {loaded.baseline}:")
            if outcome.report is None:
                lines.append(f"  cannot gate: {outcome.error}")
                continue
            table = _format_compare(outcome.report).splitlines()
            lines += [f"  {line}" if line else "" for line in table]
        return lines


def score(
    scorer: str | Mapping[str, Any],
    output: str,
    *,
    expected: Any = None,
    input: Any = "(assertion)",
    tags: Sequence[str] = (),
    metadata: Mapping[str, Any] | None = None,
) -> ScoreResult:
    """``evalkit.pytest_plugin.score``: one output graded by one model-free scorer."""
    table = {"type": scorer} if isinstance(scorer, str) else dict(scorer)
    try:
        spec = _SCORER_SPEC.validate_python(table)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"])
        raise ValueError(f"not a valid scorer ({where}): {first['msg']}") from None
    if not isinstance(spec, MODEL_FREE):
        raise ValueError(  # noqa: TRY004 - a valid table of the wrong kind of scorer
            f"scorer type {table.get('type')!r} calls a model or reads an agent's steps; "
            "use it in a run config and run it with pytest --evalkit"
        )
    try:
        (built,) = registry.build_scorers([spec], allow_import_paths=True)
        case = Case(
            id="assertion",
            input=input,
            expected=expected,
            tags=tuple(tags),
            metadata=dict(metadata or {}),
        )
    except EvalkitError as exc:
        raise ValueError(exc.message) from None
    except ValidationError as exc:
        raise ValueError(f"not a valid case: {exc.errors()[0]['msg']}") from None
    return asyncio.run(built.score(case, output))


def compare(
    baseline: str,
    candidate: str,
    *,
    alpha: float,
    min_effect: float,
    metrics: list[str] | None,
    allow_judge_change: bool,
    database_url: str,
    project: str,
) -> tuple[CompareReport, str]:
    """``evalkit gate BASELINE CANDIDATE`` as a report and its printed table."""
    app = open_app(database_url, project)
    try:
        with app.sessions() as session:
            report = compare_runs(
                session,
                resolve_run(session, baseline),
                resolve_run(session, candidate),
                alpha=alpha,
                min_effect=min_effect,
                metrics=metrics,
                allow_judge_change=allow_judge_change,
            )
    finally:
        asyncio.run(app.aclose())
    return report, _format_compare(report)
