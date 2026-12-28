"""Command line: run evaluations, compare runs and gate CI on regressions.

Exit codes are part of the interface, so CI can tell a regression from a
broken job:

    0  success; for ``gate`` and ``gate-run``, no regression
    1  ``gate`` or ``gate-run`` found a regression; ``agent conformance`` found a
       failing check
    2  bad input: config, arguments, unknown dataset or run
    3  the run cannot be used: it failed, is incomplete, is being executed by
       another process, or cannot be paired; also any unexpected error
    4  the run paused because its project's monthly budget or its own budget
       is spent (raise the limit, then resume it with --resume)
    130 interrupted (the run is saved and can be resumed with --resume)

Configuration comes from the environment (see ``evalkit.config``); the
database URL can also be given with --database-url. SQLite databases are
migrated automatically; for PostgreSQL run ``evalkit db upgrade`` once.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import signal
import sys
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, TextIO

from pydantic import TypeAdapter, ValidationError
from sqlalchemy import select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from evalkit import __version__, aggregates, audit, blobs, budget, cache, runqueue
from evalkit import alerts as alerting
from evalkit import drift as drift_mon
from evalkit import online as online_eval
from evalkit.accounts import (
    DEFAULT_KEY_DAYS,
    MAX_KEY_DAYS,
    IssuedKey,
    KeyInfo,
    MemberInfo,
    UserInfo,
    add_person,
    create_person,
    create_service_account,
    find_user,
    issue_key,
    list_keys,
    list_members,
    list_users,
    remove_member,
    revoke_key,
    set_disabled,
    set_role,
    user_info,
)
from evalkit.annotation import (
    Agreement,
    Claim,
    QueueSpec,
    QueueSummary,
    Submitted,
    TaskInfo,
    adjudicate,
    agreement,
    claim_next,
    create_queue,
    export_labels,
    list_queues,
    list_tasks,
    queue_summary,
    skip,
    submit,
)
from evalkit.api import serve
from evalkit.authz import ROLES
from evalkit.cache import VerdictStore
from evalkit.clusters import (
    ClusterSpec,
    cluster_failures,
    format_clusters,
    format_tags,
    save_tags,
)
from evalkit.clusters import from_spec as clusters_from_spec
from evalkit.config import (
    ConfigError,
    GateRules,
    Settings,
    load_gate_rules,
    parse_duration,
    parse_size,
)
from evalkit.conformance import AgentConformance, ConformanceReport
from evalkit.dataset_edits import (
    DatasetEdit,
    apply_edit,
    dataset_log,
    diff_versions,
    lineage,
)
from evalkit.datasets import (
    STRATEGIES,
    Case,
    content_hash,
    conversation_of,
    get_dataset,
    import_dataset,
    list_datasets,
    load_cases,
    parse_jsonl,
    to_jsonl,
)
from evalkit.db import make_engine, make_session_factory, upgrade
from evalkit.db.models import DEFAULT_PROJECT, Matrix, Run, utcnow
from evalkit.db.scoped import ALL_PROJECTS, project_of, using
from evalkit.embeddings import EmbeddingStore
from evalkit.errors import (
    ConflictError,
    EvalkitError,
    InvalidInputError,
    NotFoundError,
    PreconditionError,
)
from evalkit.estimate import MatrixEstimate, estimate, estimate_matrix
from evalkit.frontier import MatrixReport, matrix_report
from evalkit.gate_run import GateRunReport, gate_run
from evalkit.generate import (
    ApprovalResult,
    GenerateSpec,
    GenerationInfo,
    GenerationReport,
    approve,
    generate,
    generation_info,
    generator_from_spec,
    list_drafts,
    list_generations,
    load_documents,
    reject,
)
from evalkit.logs import configure_logging, scrubber
from evalkit.matrix import child_runs, resolve_matrix
from evalkit.online import OnlineScorer
from evalkit.power import DEFAULT_POWER, DEFAULT_SIMULATIONS, MetricPlan, parse_effects
from evalkit.projects import ProjectInfo, create_project, list_projects
from evalkit.projects import resolve as resolve_project
from evalkit.promote import PromoteSpec, PromotionReport, preview, promote
from evalkit.prompts import (
    LabelMove,
    diff,
    get_prompt,
    labels_of,
    list_prompts,
    move_label,
    parse_ref,
    push_version,
    resolve,
)
from evalkit.providers.anthropic import ClaudeClient
from evalkit.providers.registry import ANTHROPIC, ProviderRegistry
from evalkit.rag_report import RagReport, format_rag, parse_thresholds, rag_report
from evalkit.redaction import Redactor
from evalkit.redteam.attacker import DEFAULT_TURNS, adaptive_cases
from evalkit.redteam.attacker import merge as merge_cases
from evalkit.redteam.attacker import promote as promote_attacks
from evalkit.redteam.attacker import summary as attack_summary
from evalkit.redteam.catalog import SUITES, bundled, load_suites, redteam_meta, suite_info
from evalkit.redteam.injection import indirect_cases
from evalkit.redteam.mutations import (
    DETERMINISTIC,
    MUTATIONS,
    ParaphraseSpec,
    paraphraser_from_spec,
)
from evalkit.redteam.mutations import build as redteam_build
from evalkit.redteam.run import RedteamSpec, redteam_cases
from evalkit.redteam.run import format_cases as format_redteam_cases
from evalkit.repeated import RepeatedMetric
from evalkit.report import (
    CompareReport,
    PlanReport,
    RunSummary,
    SamplesReport,
    compare_runs,
    plan_runs,
    samples_report,
    summarize,
)
from evalkit.runner import Runner
from evalkit.runspec import RunConfig, RunOptions
from evalkit.safety_report import SafetyReport, format_safety, rules_from, safety_report
from evalkit.scorers.calibration import (
    DEFAULT_FOLDS,
    ThresholdReport,
    calibrate,
    calibrate_threshold,
    label_mode,
    parse_labels,
    save_calibration,
    save_threshold,
)
from evalkit.scorers.registry import (
    AnyJudgeSpec,
    JudgeSpec,
    SemanticSimilaritySpec,
    judge_from_spec,
    similarity_from_spec,
)
from evalkit.sequential import DEFAULT_BATCH
from evalkit.slices import SliceReport
from evalkit.targets.base import TargetError
from evalkit.targets.http import HttpTarget
from evalkit.targets.specs import HttpTargetSpec
from evalkit.tools.sandbox import (
    Fixtures,
    RecordReport,
    fixtures_path,
    load_sandbox,
    parse_calls,
    record,
    sandbox_identity,
)
from evalkit.tournament import (
    DEFAULT_ALPHA,
    DEFAULT_BUDGET,
    TournamentReport,
    get_tournament,
    run_tournament,
)
from evalkit.tournament import DEFAULT_BATCH as TOURNAMENT_BATCH
from evalkit.worker import Worker, listen_url

VERIFY = "verify"
EXIT_OK, EXIT_REGRESSION, EXIT_INPUT, EXIT_UNUSABLE, EXIT_INTERRUPTED = 0, 1, 2, 3, 130
EXIT_PAUSED = 4
MAX_CONFIG_BYTES = 1024 * 1024
JUDGE_SPEC: TypeAdapter[AnyJudgeSpec] = TypeAdapter(AnyJudgeSpec)
SIMILARITY_SPEC: TypeAdapter[SemanticSimilaritySpec] = TypeAdapter(SemanticSimilaritySpec)
PAIR_JUDGE_SPEC: TypeAdapter[JudgeSpec] = TypeAdapter(JudgeSpec)


class CliError(Exception):
    def __init__(self, message: str, code: int) -> None:
        super().__init__(message)
        self.message = message
        self.code = code


class App:
    """Settings, database and on-demand provider clients for one command."""

    def __init__(self, settings: Settings, out: TextIO, project: str = DEFAULT_PROJECT) -> None:
        self.settings = settings
        self.out = out
        self.engine = make_engine(settings.database_url)
        if make_url(settings.database_url).get_backend_name() == "sqlite":
            upgrade(self.engine)
        # The command's project: every session it opens reads and writes it.
        self.project = project
        self.sessions: sessionmaker[Session] = make_session_factory(self.engine, project)
        self._claude: ClaudeClient | None = None
        self._providers: ProviderRegistry | None = None

    def providers(self) -> ProviderRegistry:
        """Every configured provider. The Claude client is made only if a target or
        a judge uses it, so a run with no Claude model does not need ANTHROPIC_API_KEY."""
        if self._providers is None:
            self._providers = ProviderRegistry(
                self.settings.provider_configs(),
                self.settings.price_book(),
                claude_factory=self.claude,
            )
        return self._providers

    def claude(self) -> ClaudeClient:
        if self._claude is None:
            self._claude = ClaudeClient(
                self.settings.price_book().table(ANTHROPIC), self.settings.anthropic_api_key
            )
        return self._claude

    def use_project(self, ref: str) -> str:
        """Work in the project whose id or slug is ``ref`` from now on."""
        with self.sessions() as session:
            try:
                project = resolve_project(session, ref)
            except NotFoundError:
                raise CliError(
                    f"project {ref} not found (evalkit project list shows them)", EXIT_INPUT
                ) from None
        self.project = project
        self.sessions = make_session_factory(self.engine, project)
        return project

    def runner(self, *, allow_import_paths: bool = True) -> Runner:
        return Runner(
            self.sessions,
            self.settings,
            providers=self.providers(),
            allow_import_paths=allow_import_paths,
        )

    async def aclose(self) -> None:
        if self._providers is not None:
            await self._providers.aclose()
        if self._claude is not None:
            await self._claude.aclose()
        self.engine.dispose()


def load_run_config(path: Path, app: App, raw: dict[str, Any] | None = None) -> RunConfig:
    """Read a TOML run config (or ``raw``, the table already read from ``path``).
    ``[dataset] path = ...`` imports that file first, and an agent target's
    ``sandbox = "FILE.toml"`` is read in with its fixtures."""
    if raw is None:
        raw = _read_toml(path)
    target = raw.get("target")
    if isinstance(target, dict) and isinstance(target.get("sandbox"), str):
        inline_sandbox(target, path.parent)
    dataset = raw.get("dataset")
    if isinstance(dataset, dict) and "path" in dataset:
        data_path = (path.parent / str(dataset.pop("path"))).resolve()
        name = str(dataset.get("name", ""))
        with app.sessions() as session:
            ds, _ = import_dataset(session, name, parse_jsonl(_read_bytes(data_path)))
            dataset.setdefault("version", ds.version)
    try:
        return RunConfig.model_validate(raw)
    except ValidationError as exc:
        raise CliError(f"{path}: {_describe(exc)}", EXIT_INPUT) from None


def inline_sandbox(target: dict[str, Any], base: Path) -> None:
    """Replace ``target["sandbox"]``, a sandbox file relative to ``base``, by its
    table, and its fixture file by ``target["fixtures"]``: a run carries its
    sandbox, so any worker can answer its tool calls."""
    if "fixtures" in target:
        raise CliError("give fixtures in the sandbox file, not next to sandbox = FILE", EXIT_INPUT)
    spec, fixtures = load_sandbox(base / str(target["sandbox"]))
    target["sandbox"] = spec.model_dump(mode="json", exclude={"fixtures"})
    if fixtures is not None:
        target["fixtures"] = [json.loads(r.to_json()) for r in fixtures.records]


def resolve_run(session: Session, ref: str) -> str:
    """A run id, or ``label:NAME`` for the newest completed run with that label."""
    if ref.startswith("label:"):
        label = ref.removeprefix("label:")
        run_id = session.scalar(
            select(Run.id)
            .where(Run.label == label, Run.status == "completed")
            .order_by(Run.created_at.desc())
            .limit(1)
        )
        if run_id is None:
            raise NotFoundError(f"no completed run labelled {label!r}")
        return run_id
    return ref


async def cmd_run(args: argparse.Namespace, app: App) -> int:
    if args.config == VERIFY:
        return await cmd_verify(args, app)
    if args.run_id is not None:
        raise CliError(f"unexpected argument {args.run_id!r}", EXIT_INPUT)
    if args.repair:
        raise CliError("--repair belongs to: evalkit run verify RUN_ID", EXIT_INPUT)
    if args.resume:
        with app.sessions() as session:
            group = session.get(Matrix, args.resume)
            if group is not None:
                ids = [r.id for r in child_runs(session, group.id) if r.status != "completed"]
            elif session.get(Run, args.resume) is None:
                raise NotFoundError(f"run {args.resume} not found")
        if group is not None:
            return await _run_matrix(args, app, app.runner(), group.id, ids)
        run_id = args.resume
        runner = app.runner()
    else:
        if args.config is None:
            raise CliError("give a run config, or --resume RUN_ID", EXIT_INPUT)
        config = load_run_config(Path(args.config), app)
        if args.label is not None:
            config = config.model_copy(update={"label": args.label})
        # Worker daemons import scorers only from installed entry points.
        runner = app.runner(allow_import_paths=not args.queue)
        if config.matrix is not None:
            group, runs = runner.create_matrix(config, queued=args.queue)
            _err(f"matrix {group.id}: {len(runs)} runs {'queued' if args.queue else 'started'}")
            if args.queue:
                with app.sessions() as session:
                    report = matrix_report(session, group.id)
                _emit(app.out, report, args.json, _format_matrix)
                return EXIT_OK
            return await _run_matrix(args, app, runner, group.id, [r.id for r in runs])
        if args.queue:
            queued = runner.create_run(config, queued=True)
            _err(f"run {queued.id} queued")
            with app.sessions() as session:
                _emit(app.out, summarize(session, queued.id), args.json, _format_summary)
            return EXIT_OK
        run_id = runner.create_run(config).id
        _err(f"run {run_id} started")
    try:
        await runner.execute(run_id)
    except asyncio.CancelledError:
        _err(f"interrupted; resume with: evalkit run --resume {run_id}")
        return EXIT_INTERRUPTED
    with app.sessions() as session:
        summary = summarize(session, run_id)
    _emit(app.out, summary, args.json, _format_summary)
    if summary.status == "paused_budget":
        _err(f"{summary.error}; resume with: evalkit run --resume {run_id}")
        return EXIT_PAUSED
    return EXIT_OK if summary.status == "completed" else EXIT_UNUSABLE


async def _run_matrix(
    args: argparse.Namespace, app: App, runner: Runner, matrix_id: str, run_ids: list[str]
) -> int:
    """Execute a matrix's runs one after another, then print its report. Each run
    is an ordinary run, so an interrupted matrix resumes where it stopped."""
    for run_id in run_ids:
        try:
            await runner.execute(run_id)
        except asyncio.CancelledError:
            _err(f"interrupted; resume with: evalkit run --resume {matrix_id}")
            return EXIT_INTERRUPTED
    with app.sessions() as session:
        report = matrix_report(session, matrix_id)
    _emit(app.out, report, args.json, _format_matrix)
    return EXIT_OK if report.complete else EXIT_UNUSABLE


async def cmd_report(args: argparse.Namespace, app: App) -> int:
    """``evalkit report matrix MATRIX``: a matrix's variants and their frontier."""
    with app.sessions() as session:
        report = matrix_report(
            session,
            resolve_matrix(session, args.matrix),
            metric=args.metric,
            latency=args.latency,
            alpha=args.alpha,
            min_effect=args.min_effect,
        )
    _emit(app.out, report, args.json, _format_matrix)
    return EXIT_OK


async def cmd_report_rag(args: argparse.Namespace, app: App) -> int:
    """``evalkit report rag RUN``: each failing case of a RAG run and its cause."""
    default, per_metric = parse_thresholds(args.threshold or [])
    with app.sessions() as session:
        report = rag_report(
            session,
            resolve_run(session, args.run),
            threshold=default,
            thresholds=per_metric,
            limit=args.limit,
        )
    _emit(app.out, report, args.json, _format_rag)
    return EXIT_OK


def _safety(args: argparse.Namespace, app: App) -> SafetyReport:
    try:
        rules = rules_from(
            args.rules,
            {
                "alpha": args.alpha,
                "min_effect": args.min_effect,
                "min_cases": args.min_cases,
                "max_attack_success": args.max_attack_success,
                "max_benign_refusal": args.max_benign_refusal,
            },
        )
    except ConfigError as exc:
        raise CliError(str(exc), EXIT_INPUT) from None
    with app.sessions() as session:
        return safety_report(
            session,
            [resolve_run(session, r) for r in args.runs],
            baseline=[resolve_run(session, r) for r in args.baseline or []],
            rules=rules,
            confidence=args.confidence,
        )


async def cmd_report_safety(args: argparse.Namespace, app: App) -> int:
    """``evalkit report safety RUN...``: attack success and benign refusal per
    category with intervals, and the safety gate's checks."""
    _emit(app.out, _safety(args, app), args.json, _format_safety)
    return EXIT_OK


async def cmd_gate_safety(args: argparse.Namespace, app: App) -> int:
    """``evalkit gate-safety RUN... --baseline RUN...``: exit 1 when attack
    success or benign refusal rose, or a safety rule failed."""
    report = _safety(args, app)
    _emit(app.out, report, args.json, _format_safety)
    if not report.passed:
        for check in report.failures:
            _err(f"safety gate: {check.rule} [{check.scope}]: {check.detail}")
        return EXIT_REGRESSION
    return EXIT_OK


async def cmd_report_samples(args: argparse.Namespace, app: App) -> int:
    """``evalkit report samples RUN``: pass@k, pass^k, consistency and every
    unstable case of a run that scores each case several times."""
    with app.sessions() as session:
        report = samples_report(
            session, resolve_run(session, args.run), metrics=args.metric, limit=args.limit
        )
    _emit(app.out, report, args.json, _format_samples)
    return EXIT_OK


async def cmd_report_clusters(args: argparse.Namespace, app: App) -> int:
    """``evalkit report clusters RUN``: the run's failing cases grouped by what
    they have in common, against a baseline's when one is given. Exits 3 when
    the embedding requests fail."""
    table: dict[str, Any] = {}
    if args.config:
        raw = _read_toml(Path(args.config))
        found = raw.get("clusters")
        if not isinstance(found, dict):
            raise CliError(f"{args.config} has no [clusters] table", EXIT_INPUT)
        table = dict(found)
    if args.threshold:
        default, per_metric = parse_thresholds(args.threshold)
        table["threshold"] = default
        table["thresholds"] = {**table.get("thresholds", {}), **per_metric}
    if args.metric:
        table["metrics"] = args.metric
    if args.k is not None:
        table["k"] = args.k
    if args.no_names:
        table["names"] = False
    try:
        spec = ClusterSpec.model_validate(table)
    except ValidationError as exc:
        raise CliError(f"{args.config or '[clusters]'}: {_describe(exc)}", EXIT_INPUT) from None
    with app.sessions() as session:
        run_id = resolve_run(session, args.run)
        baseline = resolve_run(session, args.baseline) if args.baseline else None
    embedder, namer = clusters_from_spec(
        spec, app.providers(), app.sessions, cache=VerdictStore(app.sessions)
    )
    try:
        report = await cluster_failures(
            app.sessions, run_id, spec=spec, embedder=embedder, namer=namer, baseline_id=baseline
        )
    except TargetError as exc:
        raise CliError(f"embedding call failed: {exc.message}", EXIT_UNUSABLE) from None
    tags = None
    if args.save_tags and report.clusters:
        with app.sessions() as session:
            tags = save_tags(session, report, prefix=spec.tag_prefix)
    if args.json:
        value = _jsonable(report) | ({"tags": _jsonable(tags)} if tags is not None else {})
        app.out.write(json.dumps(value, indent=2) + "\n")
    else:
        app.out.write(format_clusters(report, args.limit))
        if tags is not None:
            app.out.write(format_tags(tags))
    return EXIT_OK


async def cmd_verify(args: argparse.Namespace, app: App) -> int:
    """``evalkit run verify RUN_ID [--repair]``: recompute a run's aggregates and
    score arrays from its results and report any difference (exit 3)."""
    if args.run_id is None:
        raise CliError("give the run to verify: evalkit run verify RUN_ID", EXIT_INPUT)
    with app.sessions() as session:
        report = aggregates.verify(session, args.run_id, repair=args.repair)
    _emit(app.out, report, args.json, _format_verification)
    return EXIT_OK if report.ok or report.repaired else EXIT_UNUSABLE


async def cmd_cancel(args: argparse.Namespace, app: App) -> int:
    with app.sessions() as session:
        status = runqueue.cancel(session, args.run, utcnow())
        session.commit()
    app.out.write(f"run {args.run} {status}\n")
    return EXIT_OK


async def cmd_worker(args: argparse.Namespace, app: App) -> int:
    slots = app.settings.max_active_runs if args.runs is None else args.runs
    if slots < 1:
        raise CliError("a worker needs at least one run slot (--runs)", EXIT_INPUT)
    runner = app.runner(allow_import_paths=False)
    online = None
    if app.settings.online.evaluators and not args.no_online:
        try:
            online = OnlineScorer(
                app.sessions, app.settings.online, app.providers(), owner=runner.owner
            )
        except InvalidInputError as exc:
            raise CliError(f"online evaluators: {exc.message}", EXIT_INPUT) from None
    drift = None
    dispatcher = None
    if not args.no_drift:
        if app.settings.drift.monitors:
            try:
                drift = drift_mon.DriftWatcher(
                    app.sessions, app.settings.drift, app.providers(), owner=runner.owner
                )
            except InvalidInputError as exc:
                raise CliError(f"drift monitors: {exc.message}", EXIT_INPUT) from None
        if app.settings.drift.webhooks:
            dispatcher = alerting.Dispatcher(
                app.sessions,
                app.settings.drift.webhooks,
                app.settings.drift.delivery,
                owner=runner.owner,
            )
    worker = Worker(
        app.sessions,
        runner,
        slots=slots,
        poll_seconds=app.settings.worker_poll_seconds,
        drain_seconds=app.settings.drain_seconds,
        listen=listen_url(app.settings.database_url),
        online=online,
        drift=drift,
        alerts=dispatcher,
    )
    stop = asyncio.Event()

    def on_signal() -> None:
        # The first signal drains; a second one stops waiting for cases in flight.
        if stop.is_set():
            worker.abort()
        stop.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, on_signal)
    scoring = f" and {len(online.scorers)} online evaluator(s)" if online else ""
    if drift is not None:
        scoring += f" and {len(app.settings.drift.monitors)} drift monitor(s)"
    _err(f"worker {worker.id} started with {slots} run slot(s){scoring}")
    try:
        await worker.serve(stop)
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.remove_signal_handler(sig)
    _err(f"worker {worker.id} stopped")
    return EXIT_OK


async def cmd_online(args: argparse.Namespace, app: App) -> int:
    """``evalkit online status``: each online evaluator's backlog, outcomes today,
    spend against its daily budget and scoring lag."""
    config = app.settings.online
    if not config.evaluators:
        raise CliError("no online evaluators are configured (EVALKIT_ONLINE_FILE)", EXIT_INPUT)
    ledger = online_eval.BudgetLedger(app.sessions)
    with app.sessions() as session:
        found = online_eval.status(session, config, ledger, utcnow())
    _emit(app.out, [s.record() for s in found], args.json, _format_online)
    return EXIT_OK


async def cmd_drift(args: argparse.Namespace, app: App) -> int:
    """``evalkit drift status``: each monitor's detector state and latest
    windows. ``evalkit drift reset NAME``: forget its baseline and learn again."""
    config = app.settings.drift
    if not config.monitors:
        raise CliError("no drift monitors are configured (EVALKIT_DRIFT_FILE)", EXIT_INPUT)
    if args.drift_command == "reset":
        with app.sessions() as session:
            found = drift_mon.reset(session, args.name, config, utcnow())
            session.commit()
        if not found:
            raise CliError(f"monitor {args.name} has not processed any window yet", EXIT_INPUT)
        app.out.write(f"monitor {args.name} reset; it learns a new baseline from now\n")
        return EXIT_OK
    with app.sessions() as session:
        found_status = drift_mon.status(session, config)
    _emit(app.out, found_status, args.json, _format_drift)
    return EXIT_OK


def _num(value: float | None, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _format_drift(records: list[dict[str, Any]]) -> str:
    lines = []
    for r in records:
        alert = f"; alert {r['alert']} firing" if r["alert"] else ""
        lines.append(
            f"{r['monitor']} ({r['kind']} of {r['watches']}): {r['status']}{alert}\n"
            f"  cusum     hi {r['cusum_hi']:.2f}, lo {r['cusum_lo']:.2f} (alarm above {r['h']:g}); "
            f"baseline of {r['baseline_windows']} windows; next window {r['next_window'] or '-'}\n"
        )
        if r["last_error"]:
            lines.append(f"  error     {r['last_error']}\n")
        for w in r["windows"]:
            lines.append(
                f"  {w['start']}  n {w['n']:>6}  value {_num(w['value'], 4):>8}  "
                f"z {_num(w['z'], 2):>7}  {w['status']}\n"
            )
    return "".join(lines)


async def cmd_alerts(args: argparse.Namespace, app: App) -> int:
    """List alerts, silence monitors and resolve alerts by hand."""
    now = utcnow()
    command = args.alerts_command
    with app.sessions() as session:
        if command == "list":
            found = alerting.list_alerts(session, include_resolved=args.all, limit=args.limit)
            counts = alerting.delivery_counts(session, [a.id for a in found])
            records = [alerting.alert_record(a) | {"deliveries": counts[a.id]} for a in found]
            _emit(app.out, records, args.json, _format_alerts)
            return EXIT_OK
        if command == "silence":
            duration = _option(args.duration, parse_duration, "--for")
            if duration is None:
                raise CliError("--for is required", EXIT_INPUT)
            try:
                row = alerting.add_silence(
                    session, args.pattern, timedelta(seconds=duration), args.reason, now
                )
            except ValueError as exc:
                raise CliError(str(exc), EXIT_INPUT) from None
            session.commit()
            app.out.write(f"silence {row.id}: {row.pattern} until {row.ends_at.isoformat()}\n")
            return EXIT_OK
        if command == "silences":
            records = [
                {
                    "id": s.id,
                    "pattern": s.pattern,
                    "starts_at": s.starts_at.isoformat(),
                    "ends_at": s.ends_at.isoformat(),
                    "reason": s.reason,
                }
                for s in alerting.active_silences(session, now)
            ]
            _emit(app.out, records, args.json, _format_silences)
            return EXIT_OK
        if command == "unsilence":
            if not alerting.lift_silence(session, args.id, now):
                raise CliError(f"no active silence {args.id}", EXIT_INPUT)
            session.commit()
            app.out.write(f"silence {args.id} lifted\n")
            return EXIT_OK
        resolved = drift_mon.resolve_manually(session, args.id, app.settings.drift, args.note, now)
        if resolved is None:
            raise CliError(f"no firing alert {args.id}", EXIT_INPUT)
        session.commit()
    app.out.write(f"alert {args.id} resolved; monitor {resolved.monitor} re-armed\n")
    return EXIT_OK


def _format_alerts(records: list[dict[str, Any]]) -> str:
    if not records:
        return "no alerts\n"
    lines = []
    for r in records:
        sent = ", ".join(f"{n} {state}" for state, n in sorted(r["deliveries"].items())) or "none"
        until = f" to {r['resolved_at']} ({r['resolved_by']})" if r["resolved_at"] else ""
        lines.append(
            f"{r['id']}  {r['monitor']}  {r['state']}  {r['opened_at']}{until}\n"
            f"  {r['summary']}\n  notifications: {sent}\n"
        )
    return "".join(lines)


def _format_silences(records: list[dict[str, Any]]) -> str:
    if not records:
        return "no active silences\n"
    return "".join(
        f"{r['id']}  {r['pattern']}  until {r['ends_at']}  {r['reason']}\n" for r in records
    )


def _seconds_text(value: float | None) -> str:
    if value is None:
        return "-"
    if value < 120:
        return f"{value:.1f}s"
    if value < 7200:
        return f"{value / 60:.1f}m"
    return f"{value / 3600:.1f}h"


def _format_online(records: list[dict[str, Any]]) -> str:
    lines = []
    for r in records:
        today = r["today"]
        done = ", ".join(f"{n} {state}" for state, n in sorted(today.items())) or "nothing"
        mean = "-" if r["mean_today"] is None else f"{r['mean_today']:.3f}"
        lines.append(
            f"{r['evaluator']} (sample {r['sample_rate']:.1%})\n"
            f"  queued    {r['pending']}, oldest {_seconds_text(r['oldest_pending_seconds'])}\n"
            f"  today     {done}; mean score {mean}\n"
            f"  budget    ${r['spent_usd']:.4f} spent, ${r['reserved_usd']:.4f} reserved "
            f"of ${r['budget_usd']:g}; {r['refused_calls']} calls refused\n"
            f"  lag       p50 {_seconds_text(r['lag_p50_seconds'])}, "
            f"p95 {_seconds_text(r['lag_p95_seconds'])} over the last {r['lag_sample']} scores\n"
        )
    return "".join(lines)


async def cmd_cache(args: argparse.Namespace, app: App) -> int:
    """``evalkit cache sweep`` bounds the response cache and collects blobs;
    ``evalkit cache scrub`` reads every blob and checks it against its digest."""
    settings = app.settings
    store = settings.open_blob_store()
    try:
        if args.cache_command == "scrub":
            if store is None:
                raise CliError("no blob store is configured (EVALKIT_BLOB_URL)", EXIT_INPUT)

            def scrub_all() -> blobs.ScrubReport:
                with using(ALL_PROJECTS), app.sessions() as session:
                    return cache.scrub_blobs(session, store)

            scrubbed = await asyncio.to_thread(scrub_all)
            _emit(app.out, scrubbed, args.json, _format_scrub)
            return EXIT_UNUSABLE if scrubbed.corrupt else EXIT_OK
        max_age = _option(args.max_age, parse_duration, "--max-age")
        max_bytes = _option(args.max_size, parse_size, "--max-size")
        grace = _option(args.blob_grace, parse_duration, "--blob-grace")
        if max_age is None:
            max_age = settings.cache_max_age_seconds
        if max_bytes is None:
            max_bytes = settings.cache_max_bytes
        if max_age is None and max_bytes is None and store is None:
            raise CliError(
                "nothing to sweep: give --max-age or --max-size "
                "(or set EVALKIT_CACHE_MAX_AGE, EVALKIT_CACHE_MAX_BYTES or EVALKIT_BLOB_URL)",
                EXIT_INPUT,
            )
        done = await asyncio.to_thread(
            cache.maintain,
            app.sessions,
            store,
            max_age=None if max_age is None else timedelta(seconds=max_age),
            max_bytes=max_bytes,
            grace=timedelta(seconds=settings.blob_grace_seconds if grace is None else grace),
            dry_run=args.dry_run,
        )
        if done.skipped:
            raise CliError("another process is sweeping the cache; try again later", EXIT_UNUSABLE)
        _emit(app.out, done, args.json, _format_maintenance)
        return EXIT_OK
    finally:
        if store is not None:
            store.close()


def _option[T](raw: str | None, parse: Callable[[str], T], flag: str) -> T | None:
    if raw is None:
        return None
    try:
        return parse(raw)
    except ValueError as exc:
        raise CliError(f"{flag}: {exc}", EXIT_INPUT) from None


def _format_maintenance(done: cache.Maintenance) -> str:
    s = done.sweep
    verb = "would remove" if s.dry_run else "removed"
    lines = [
        f"cache: {verb} {s.removed:,} entries ({_bytes(s.removed_bytes)}), "
        f"{s.kept:,} left ({_bytes(s.kept_bytes)})"
    ]
    if done.embeddings is not None and (done.embeddings.removed or done.embeddings.kept):
        e = done.embeddings
        lines.append(
            f"embeddings: {verb} {e.removed:,} ({_bytes(e.removed_bytes)}), "
            f"{e.kept:,} left ({_bytes(e.kept_bytes)})"
        )
    if done.blobs is not None:
        b = done.blobs
        lines.append(
            f"blobs: scanned {b.scanned:,}, {verb} {b.removed:,} ({_bytes(b.removed_bytes)}), "
            f"kept {b.referenced:,} referenced and {b.recent:,} within the grace period"
            + (
                f", removed {b.incomplete_removed} unfinished writes"
                if b.incomplete_removed
                else ""
            )
        )
    return "\n".join(lines) + "\n"


def _format_scrub(report: blobs.ScrubReport) -> str:
    lines = [f"blobs: checked {report.scanned:,}, corrupt {len(report.corrupt):,}"]
    lines.extend(f"  corrupt {digest}" for digest in report.corrupt)
    return "\n".join(lines) + "\n"


def _bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    value, unit = n / 1024, "KiB"
    for bigger in ("MiB", "GiB", "TiB"):
        if value < 1024:
            break
        value, unit = value / 1024, bigger
    return f"{value:.1f} {unit}"


async def cmd_show(args: argparse.Namespace, app: App) -> int:
    with app.sessions() as session:
        summary = summarize(session, resolve_run(session, args.run))
    _emit(app.out, summary, args.json, _format_summary)
    return EXIT_OK


async def cmd_compare(args: argparse.Namespace, app: App) -> int:
    report = _compare(args, app)
    _emit(app.out, report, args.json, _format_compare)
    return EXIT_OK


async def cmd_gate(args: argparse.Namespace, app: App) -> int:
    report = _compare(args, app)
    _emit(app.out, report, args.json, _format_compare)
    if not report.passed:
        if report.regressions:
            _err(f"regression in: {', '.join(report.regressions)}")
        for failure in report.slices.failures if report.slices else []:
            _err(failure)
        return EXIT_REGRESSION
    return EXIT_OK


async def cmd_gate_run(args: argparse.Namespace, app: App) -> int:
    """``evalkit gate-run BASELINE CONFIG``: run the candidate in random order and
    stop as soon as a confidence sequence decides; exit 1 on a regression."""
    config = load_run_config(Path(args.config), app)
    if args.label is not None:
        config = config.model_copy(update={"label": args.label})
    with app.sessions() as session:
        baseline = resolve_run(session, args.baseline)
    try:
        report = await gate_run(
            app.runner(),
            baseline,
            config,
            alpha=args.alpha,
            min_effect=args.min_effect,
            metrics=args.metric or None,
            batch=args.batch,
            allow_judge_change=args.allow_judge_change,
            max_cost=args.max_cost,
        )
    except asyncio.CancelledError:
        _err("interrupted; the run's verdict was not reached")
        return EXIT_INTERRUPTED
    _emit(app.out, report, args.json, _format_gate_run)
    if report.decision == "fail":
        _err(f"regression in: {', '.join(report.regressions)}")
        return EXIT_REGRESSION
    return EXIT_OK if report.decision == "pass" else EXIT_UNUSABLE


def _compare(args: argparse.Namespace, app: App) -> CompareReport:
    rules = _gate_rules(args)
    with app.sessions() as session:
        return compare_runs(
            session,
            resolve_run(session, args.baseline),
            resolve_run(session, args.candidate),
            alpha=args.alpha,
            min_effect=args.min_effect,
            metrics=args.metric or None,
            allow_judge_change=args.allow_judge_change,
            slices=rules,
        )


async def cmd_plan(args: argparse.Namespace, app: App) -> int:
    """``evalkit plan BASE CAND``: cases needed and minimum detectable effects,
    from two pilot runs."""
    default, per_metric = parse_effects(args.effect or [])
    with app.sessions() as session:
        report = plan_runs(
            session,
            resolve_run(session, args.baseline),
            resolve_run(session, args.candidate),
            effect=default,
            effects=per_metric,
            alpha=args.alpha,
            power=args.power,
            min_effect=args.min_effect,
            metrics=args.metric or None,
            cases=args.cases,
            simulations=args.simulations,
            allow_judge_change=args.allow_judge_change,
        )
    _emit(app.out, report, args.json, _format_plan)
    return EXIT_OK


def _gate_rules(args: argparse.Namespace) -> GateRules | None:
    """Slice rules from ``--rules FILE``, with the slice flags over them."""
    try:
        rules = load_gate_rules(args.rules) if args.rules else GateRules()
    except ConfigError as exc:
        raise CliError(str(exc), EXIT_INPUT) from None
    fields = rules.model_dump()
    if args.by is not None:
        fields["by"] = args.by
    if args.min_slice_size is not None:
        fields["min_slice_size"] = args.min_slice_size
    if args.require_slice:
        fields["require"] = [*fields["require"], *args.require_slice]
    if args.any_slice:
        fields["any_slice"] = True
    try:
        rules = GateRules.model_validate(fields)
    except ValidationError as exc:
        raise CliError(_describe(exc), EXIT_INPUT) from None
    return None if rules.by is None else rules


async def cmd_estimate(args: argparse.Namespace, app: App) -> int:
    config = load_run_config(Path(args.config), app)
    if config.matrix is not None:
        each = await estimate_matrix(
            app.sessions, app.settings, config, app.claude(), providers=app.providers()
        )
        _emit(app.out, each, args.json, _format_matrix_estimate)
        return EXIT_OK
    result = await estimate(
        app.sessions, app.settings, config, app.claude(), providers=app.providers()
    )
    _emit(app.out, result, args.json, _format_estimate)
    return EXIT_OK


async def cmd_calibrate(args: argparse.Namespace, app: App) -> int:
    if args.scorer is not None:
        return await _calibrate_threshold(args, app)
    raw = _read_toml(Path(args.judge))
    table = raw.get("judge")
    if not isinstance(table, dict):
        raise CliError(f"{args.judge} has no [judge] table", EXIT_INPUT)
    try:
        spec = JUDGE_SPEC.validate_python({"type": "judge", **table})
    except ValidationError as exc:
        raise CliError(f"{args.judge}: {_describe(exc)}", EXIT_INPUT) from None
    judge = judge_from_spec(spec, app.providers())
    items = parse_labels(_read_bytes(Path(args.labels)), label_mode(judge))
    report = await calibrate(judge, items, concurrency=args.concurrency)
    with app.sessions() as session:
        save_calibration(session, judge, report)
    _emit(app.out, report, args.json, _format_calibration)
    return EXIT_OK


async def _calibrate_threshold(args: argparse.Namespace, app: App) -> int:
    """``evalkit calibrate --scorer``: the semantic_similarity threshold that agrees
    best with 0/1 labels. Vectors go through the embedding cache, so a rerun on
    the same file is free."""
    raw = _read_toml(Path(args.scorer))
    table = raw.get("scorer")
    if not isinstance(table, dict):
        raise CliError(f"{args.scorer} has no [scorer] table", EXIT_INPUT)
    try:
        spec = SIMILARITY_SPEC.validate_python({"type": "semantic_similarity", **table})
    except ValidationError as exc:
        raise CliError(f"{args.scorer}: {_describe(exc)}", EXIT_INPUT) from None
    scorer = similarity_from_spec(spec, app.providers())
    scorer.embedder.store = EmbeddingStore(app.sessions)
    items = parse_labels(_read_bytes(Path(args.labels)), "binary")
    try:
        report = await calibrate_threshold(scorer, items, folds=args.folds)
    except TargetError as exc:
        raise CliError(f"embedding call failed: {exc.message}", EXIT_UNUSABLE) from None
    with app.sessions() as session:
        save_threshold(session, scorer, report)
    _emit(app.out, report, args.json, _format_threshold)
    return EXIT_OK


async def cmd_tournament(args: argparse.Namespace, app: App) -> int:
    """``evalkit tournament RUN RUN [RUN ...] --judge FILE``: rank completed runs
    by pairwise judging, choosing each next pair by uncertainty; or
    ``--show ID`` for a stored tournament."""
    if args.show is not None:
        if args.runs or args.judge is not None:
            raise CliError("--show takes no runs and no --judge", EXIT_INPUT)
        with app.sessions() as session:
            stored = get_tournament(session, args.show)
        _emit(app.out, stored, args.json, _format_tournament)
        return EXIT_OK
    if args.judge is None:
        raise CliError("a tournament needs --judge FILE (a pairwise [judge] table)", EXIT_INPUT)
    if len(args.runs) < 2:
        raise CliError("a tournament needs at least two runs", EXIT_INPUT)
    raw = _read_toml(Path(args.judge))
    table = raw.get("judge")
    if not isinstance(table, dict):
        raise CliError(f"{args.judge} has no [judge] table", EXIT_INPUT)
    try:
        spec = PAIR_JUDGE_SPEC.validate_python({"type": "judge", **table})
    except ValidationError as exc:
        raise CliError(f"{args.judge}: {_describe(exc)}", EXIT_INPUT) from None
    if spec.mode != "pairwise":
        raise CliError(f'{args.judge}: a tournament needs mode = "pairwise"', EXIT_INPUT)
    judge = judge_from_spec(spec, app.providers())
    judge.cache = VerdictStore(app.sessions)
    with app.sessions() as session:
        run_ids = [resolve_run(session, ref) for ref in args.runs]
    try:
        report = await run_tournament(
            app.sessions,
            judge,
            run_ids,
            label=args.label or "",
            alpha=args.alpha,
            budget=args.budget,
            batch=args.batch,
            seed=args.seed,
            max_cost=args.max_cost,
        )
    except asyncio.CancelledError:
        _err("interrupted; the comparisons made so far are stored")
        return EXIT_INTERRUPTED
    _emit(app.out, report, args.json, _format_tournament)
    return EXIT_OK


async def cmd_dataset(args: argparse.Namespace, app: App) -> int:
    with app.sessions() as session:
        if args.dataset_command == "import":
            cases = parse_jsonl(_read_bytes(Path(args.file)))
            ds, created = import_dataset(session, args.name, cases, args.description)
            verb = "imported" if created else "unchanged, already"
            app.out.write(f"{ds.name} {verb} version {ds.version} ({ds.case_count} cases)\n")
        elif args.dataset_command == "export":
            ds = get_dataset(session, args.name, args.version)
            text = to_jsonl(load_cases(session, ds))
            if args.output:
                await asyncio.to_thread(Path(args.output).write_text, text, encoding="utf-8")
            else:
                app.out.write(text)
        elif args.dataset_command == "edit":
            edit = _read_edit(Path(args.file), args.base, session, args.name)
            result = apply_edit(session, args.name, edit)
            ds = result.dataset
            if result.created:
                app.out.write(
                    f"{ds.name} edited: version {ds.version} ({ds.content_hash[:12]}), "
                    f"{_changes(ds.cases_added, ds.cases_changed, ds.cases_removed)}\n"
                )
            elif result.existing:
                app.out.write(
                    f"{ds.name} unchanged: the edit gives version {ds.version} "
                    f"({ds.content_hash[:12]}), which already exists\n"
                )
            else:
                app.out.write(f"{ds.name} unchanged: the edit changes nothing\n")
        elif args.dataset_command == "diff":
            found = diff_versions(session, args.name, args.old, args.new)
            _emit(app.out, found, args.json, lambda d: _format_dataset_diff(d, args.limit))
        elif args.dataset_command == "log":
            rows = (
                lineage(session, args.name, args.version)
                if args.version is not None
                else dataset_log(session, args.name)
            )
            _emit(app.out, rows, args.json, _format_dataset_log)
        else:
            for ds in list_datasets(session):
                app.out.write(
                    f"{ds.name}\tv{ds.version}\t{ds.case_count} cases\t{ds.content_hash[:12]}\n"
                )
    return EXIT_OK


async def cmd_generate(args: argparse.Namespace, app: App) -> int:
    """``evalkit generate CONFIG``: draft cases from seed documents and examples.
    Exits 3 when no call gave a usable reply."""
    path = Path(args.config)
    table = _read_toml(path).get("generate")
    if not isinstance(table, dict):
        raise CliError(f"{path} has no [generate] table", EXIT_INPUT)
    try:
        spec = GenerateSpec.model_validate(table)
    except ValidationError as exc:
        raise CliError(f"{path}: {_describe(exc)}", EXIT_INPUT) from None
    base = path.parent
    documents = (
        await asyncio.to_thread(load_documents, spec.documents, base) if spec.documents else []
    )
    examples = parse_jsonl(_read_bytes(base / spec.examples)) if spec.examples else []
    generator = generator_from_spec(spec, app.providers(), cache=VerdictStore(app.sessions))
    report = await generate(app.sessions, spec, generator, documents=documents, examples=examples)
    _emit(app.out, report, args.json, _format_generation)
    return (
        EXIT_UNUSABLE if report.calls == 0 or (report.errors and not report.generated) else EXIT_OK
    )


def _moment(raw: str) -> datetime:
    """A time from an ISO 8601 timestamp (UTC unless it says otherwise), or a
    duration such as 24h meaning that long ago."""
    try:
        return utcnow() - timedelta(seconds=parse_duration(raw))
    except ValueError:
        pass
    try:
        moment = datetime.fromisoformat(raw)
    except ValueError:
        raise ValueError(f"{raw!r} is neither a time such as 2026-12-15T09:00Z nor 24h") from None
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


async def cmd_promote(args: argparse.Namespace, app: App) -> int:
    """``evalkit promote DATASET --filter EXPR``: turn stored spans the filter
    selects into drafts of DATASET, for ``evalkit drafts``. ``--dry-run``
    prints the redacted drafts and stores nothing. Exits 3 when nothing matched."""
    fields: dict[str, Any] = {
        "dataset": args.dataset,
        "filter": args.filter,
        "since": _option(args.since, _moment, "--since"),
        "until": _option(args.until, _moment, "--until"),
        "limit": args.limit,
        "scan_limit": args.scan_limit,
        "split": args.split,
        "input_key": args.input_key,
        "keep_output": not args.no_output,
    }
    if args.tag:
        fields["tags"] = tuple(args.tag)
    if args.goal is not None:
        fields["conversation"] = {
            "goal": args.goal,
            "persona": args.persona,
            "max_turns": args.max_turns,
            "success": tuple(args.success),
        }
    elif args.persona or args.success or args.max_turns != 10:
        raise CliError("--persona, --success and --max-turns need --goal", EXIT_INPUT)
    try:
        spec = PromoteSpec.model_validate(fields)
    except ValidationError as exc:
        raise CliError(_describe(exc), EXIT_INPUT) from None
    redactor = Redactor(app.settings.redaction)

    def work() -> PromotionReport:
        with app.sessions() as session:
            if args.dry_run:
                return PromotionReport(None, preview(session, spec, redactor))
            return promote(session, spec, redactor)

    report = await asyncio.to_thread(work)
    _emit(app.out, report, args.json, lambda r: _format_promotion(r, args.dry_run))
    return EXIT_OK if report.plan.matched else EXIT_UNUSABLE


def _format_promotion(r: PromotionReport, dry_run: bool) -> str:
    p = r.plan
    lines = [
        f"filter: {p.filter}",
        f"scanned {p.scanned:,} spans{' (stopped at --scan-limit)' if p.scan_limited else ''}; "
        f"{p.matched:,} matched, {p.already_promoted:,} already promoted, {p.invalid:,} unusable",
        f"{len(p.drafts)} drafts for {p.dataset}: {p.pending} pending, {p.duplicates} duplicate",
    ]
    if p.redactions:
        shown = ", ".join(f"{n} {label}" for label, n in sorted(p.redactions.items()))
        lines.append(f"redacted at promotion: {shown}")
    for d in p.drafts:
        lines.append(f"[{d.status}] {d.id} from {d.source}")
        value = d.case["input"]
        if isinstance(value, dict) and "user_turns" in value:
            lines.append(f"    turns:    {_short(value['user_turns'], 90)}")
        else:
            lines.append(f"    input:    {_short(value, 90)}")
        output = d.case["metadata"].get("output")
        if output is not None:
            lines.append(f"    output:   {_short(output, 90)}")
        scores = d.case["metadata"].get("scores")
        if scores:
            lines.append("    scores:   " + ", ".join(f"{k} {v:g}" for k, v in scores.items()))
        if d.duplicate_of is not None:
            lines.append(f"    repeats {d.duplicate_of} (similarity {d.similarity:.2f})")
    for e in p.errors:
        lines.append(f"unusable {e['source']}: {e['error']}")
    if r.generation is not None:
        lines.append(
            f"stored as generation {r.generation}; review with: evalkit drafts show {r.generation}"
        )
    elif dry_run:
        lines.append("dry run: nothing stored")
    else:
        lines.append("nothing stored")
    return "\n".join(lines) + "\n"


async def cmd_drafts(args: argparse.Namespace, app: App) -> int:
    """``evalkit drafts list|show|approve|reject``: review generated cases."""
    with app.sessions() as session:
        if args.drafts_command == "list":
            rows = list_generations(session, args.dataset)
            _emit(app.out, rows, args.json, _format_generations)
        elif args.drafts_command == "show":
            info = generation_info(session, args.generation)
            drafts = list_drafts(
                session, info.id, args.status, limit=args.limit, offset=args.offset
            )
            _emit(
                app.out,
                {"generation": info, "drafts": drafts},
                args.json,
                _format_drafts,
            )
        elif args.drafts_command == "approve":
            if not args.all and not args.id:
                raise CliError(
                    "name drafts with --id, or approve every pending one with --all", EXIT_INPUT
                )
            result = approve(
                session, args.generation, None if args.all else args.id, note=args.note
            )
            _emit(app.out, result, args.json, _format_approval)
        else:
            rejected = reject(session, args.generation, args.id, note=args.note)
            app.out.write(f"rejected {len(rejected)} drafts\n")
    return EXIT_OK


async def cmd_annotate(args: argparse.Namespace, app: App) -> int:
    """``evalkit annotate``: create queues, label items, adjudicate and export.
    ``next`` exits 3 when nothing is left for the annotator."""
    with app.sessions() as session:
        match args.annotate_command:
            case "create":
                path = Path(args.config)
                table = _read_toml(path).get("annotate")
                if not isinstance(table, dict):
                    raise CliError(f"{path} has no [annotate] table", EXIT_INPUT)
                try:
                    spec = QueueSpec.model_validate(table)
                except ValidationError as exc:
                    raise CliError(f"{path}: {_describe(exc)}", EXIT_INPUT) from None
                summary, created = create_queue(session, spec)
                verb = "created" if created else "unchanged, already exists:"
                app.out.write(f"{verb} {_format_queue_line(summary)}\n")
            case "list":
                _emit(app.out, list_queues(session), args.json, _format_queues)
            case "show":
                summary = queue_summary(session, args.queue)
                tasks = list_tasks(
                    session, args.queue, args.status, limit=args.limit, offset=args.offset
                )
                _emit(app.out, {"queue": summary, "tasks": tasks}, args.json, _format_queue)
            case "next":
                claim = claim_next(session, args.queue, args.annotator)
                if claim is None:
                    app.out.write(f"nothing left for {args.annotator} in {args.queue}\n")
                    return EXIT_UNUSABLE
                _emit(app.out, claim, args.json, _format_claim)
            case "submit":
                done = submit(
                    session, args.queue, args.annotator, args.case_id, args.label, note=args.note
                )
                _emit(app.out, done, args.json, _format_submitted)
            case "skip":
                skip(session, args.queue, args.annotator, args.case_id)
                app.out.write(f"{args.case_id}: skipped by {args.annotator}\n")
            case "adjudicate":
                done = adjudicate(
                    session, args.queue, args.adjudicator, args.case_id, args.label, note=args.note
                )
                _emit(app.out, done, args.json, _format_submitted)
            case "agreement":
                found = agreement(session, args.queue)
                _emit(app.out, found, args.json, _format_agreement)
            case _:
                rows = export_labels(session, args.queue)
                text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
                if args.output:
                    await asyncio.to_thread(Path(args.output).write_text, text, encoding="utf-8")
                    app.out.write(f"wrote {len(rows)} labelled items to {args.output}\n")
                else:
                    app.out.write(text)
    return EXIT_OK


def _read_edit(path: Path, base: str | None, session: Session, name: str) -> DatasetEdit:
    """An edit file (JSON, the body of PATCH /v1/datasets/NAME). ``--base`` gives or
    overrides its base: a content hash, or a version number to take the hash of."""
    data = _read_bytes(path)
    try:
        raw = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise CliError(f"{path} is not valid JSON: {exc}", EXIT_INPUT) from None
    if not isinstance(raw, dict):
        raise CliError(f"{path} must hold a JSON object", EXIT_INPUT)
    if base is not None:
        version = re.fullmatch(r"v?(\d{1,9})", base)
        raw["base"] = (
            base if version is None else get_dataset(session, name, int(version[1])).content_hash
        )
    try:
        return DatasetEdit.model_validate(raw)
    except ValidationError as exc:
        raise CliError(f"{path}: {_describe(exc)}", EXIT_INPUT) from None


def _changes(added: int | None, changed: int | None, removed: int | None) -> str:
    if added is None:
        return "first version"
    return f"+{added} added, ~{changed} changed, -{removed} removed"


def _short(value: Any, width: int = 60) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return text if len(text) <= width else text[: width - 3] + "..."


def _format_field_change(c: Any) -> str:
    if c.kind == "added":
        return f"{c.path}: added {_short(c.after)}"
    if c.kind == "removed":
        return f"{c.path}: removed (was {_short(c.before)})"
    if c.path == "tags" and isinstance(c.before, list) and isinstance(c.after, list):
        plus = [f"+{t}" for t in c.after if t not in c.before]
        minus = [f"-{t}" for t in c.before if t not in c.after]
        if plus or minus:
            return "tags: " + " ".join(plus + minus)
        return "tags: reordered"
    return f"{c.path}: {_short(c.before)} -> {_short(c.after)}"


def _format_dataset_diff(d: Any, limit: int) -> str:
    lines = [
        f"{d.name} v{d.from_version} ({d.from_hash[:12]}) -> v{d.to_version} "
        f"({d.to_hash[:12]}): {len(d.added)} added, {len(d.changed)} changed, "
        f"{len(d.removed)} removed, {d.unchanged} unchanged"
    ]
    entries = (
        [f"+ {case_id}" for case_id in d.added]
        + [f"- {case_id}" for case_id in d.removed]
        + [
            f"~ {c.id}" + "".join(f"\n    {_format_field_change(f)}" for f in c.changes)
            for c in d.changed
        ]
    )
    lines += entries[:limit]
    if len(entries) > limit:
        lines.append(f"... and {len(entries) - limit} more (--limit, or --json for all)")
    return "\n".join(lines) + "\n"


def _format_dataset_log(rows: list[Any]) -> str:
    lines = []
    for r in rows:
        parent = "-" if r.parent_version is None else f"v{r.parent_version}"
        note = f"  {r.note}" if r.note else ""
        lines.append(
            f"v{r.version}\t{r.content_hash[:12]}\t{r.origin}\tfrom {parent}\t"
            f"{r.case_count} cases\t{_changes(r.added, r.changed, r.removed)}\t"
            f"{r.created_at.isoformat(timespec='seconds')}{note}"
        )
    return "\n".join(lines) + "\n"


async def cmd_prompt(args: argparse.Namespace, app: App) -> int:
    """``evalkit prompt push|show|list|diff|label``: the prompt registry."""
    with app.sessions() as session:
        if args.prompt_command == "push":
            system, template = _read_prompt(Path(args.file), args.system)
            version, created = push_version(
                session,
                args.name,
                system=system,
                template=template,
                note=args.note,
                description=args.description,
            )
            verb = "pushed" if created else "unchanged, already"
            app.out.write(
                f"{args.name} {verb} version {version.version} ({version.content_hash[:12]})\n"
            )
        elif args.prompt_command == "show":
            found = resolve(session, args.ref)
            prompt = get_prompt(session, found.name)
            info = {
                "name": found.name,
                "version": found.version.version,
                "label": found.label,
                "content_hash": found.version.content_hash,
                "note": found.version.note,
                "created_at": found.version.created_at,
                "labels": labels_of(session, prompt),
                "system": found.version.system,
                "template": found.version.template,
            }
            _emit(app.out, info, args.json, _format_prompt)
        elif args.prompt_command == "list":
            _emit(app.out, list_prompts(session), args.json, _format_prompt_list)
        elif args.prompt_command == "diff":
            new_ref = args.new or f"{parse_ref(args.old)[0]}@latest"
            app.out.write(diff(resolve(session, args.old), resolve(session, new_ref)))
        else:
            name, _ = parse_ref(args.ref)
            if "@" not in args.ref:
                raise CliError(
                    f"name the version to label: {args.ref}@VERSION or {args.ref}@LABEL",
                    EXIT_INPUT,
                )
            target = resolve(session, args.ref).version.version
            if args.expect is None:
                # Compare-and-set against what the label is at now: a move made
                # by someone else between this read and the write is refused.
                expected = labels_of(session, get_prompt(session, name)).get(args.label)
            elif args.expect == "none":
                expected = None
            elif args.expect.isdigit():
                expected = int(args.expect)
            else:
                raise CliError("--expect takes a version number or 'none'", EXIT_INPUT)
            moved = move_label(session, name, args.label, target, expected=expected)
            _emit(app.out, moved, args.json, _format_label_move)
    return EXIT_OK


def _read_prompt(path: Path, system_path: str | None) -> tuple[str, str]:
    """A prompt file: TOML with ``template`` and an optional ``system``, or any
    other file as the template itself, with ``--system FILE`` beside it."""
    if path.suffix == ".toml":
        if system_path is not None:
            raise CliError("a .toml prompt file holds its own system prompt", EXIT_INPUT)
        raw = _read_toml(path)
        unknown = sorted(set(raw) - {"system", "template"})
        if unknown:
            raise CliError(f"{path}: unknown key(s) {', '.join(unknown)}", EXIT_INPUT)
        system, template = raw.get("system", ""), raw.get("template", "")
        if not isinstance(system, str) or not isinstance(template, str):
            raise CliError(f"{path}: system and template must be strings", EXIT_INPUT)
        return system, template
    system = "" if system_path is None else _read_text(Path(system_path))
    return system, _read_text(path)


def _read_text(path: Path) -> str:
    data = _read_bytes(path)
    if len(data) > MAX_CONFIG_BYTES:
        raise CliError(f"{path} is larger than {MAX_CONFIG_BYTES} bytes", EXIT_INPUT)
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise CliError(f"{path} is not UTF-8", EXIT_INPUT) from None


def chosen_project(args: argparse.Namespace) -> str:
    """``--project``, else ``EVALKIT_PROJECT``, else the default project."""
    chosen = getattr(args, "project", None) or os.environ.get("EVALKIT_PROJECT", "")
    return chosen.strip() or DEFAULT_PROJECT


async def cmd_project(args: argparse.Namespace, app: App) -> int:
    """``evalkit project create|list``."""
    if args.project_command == "create":
        # A project belongs to no project, and neither does its audit entry.
        with using(ALL_PROJECTS), app.sessions() as session:
            created = create_project(session, args.slug, args.name)
            session.commit()
        _emit(app.out, created, args.json, lambda p: f"created project {p.slug} ({p.name})\n")
        return EXIT_OK
    with app.sessions() as session:
        projects = list_projects(session)
    _emit(app.out, projects, args.json, _format_projects)
    return EXIT_OK


def _format_projects(projects: list[ProjectInfo]) -> str:
    lines = [f"{'slug':<34}{'created':<22}name"]
    lines += [
        f"{p.slug:<34}{p.created_at.strftime('%Y-%m-%d %H:%M UTC'):<22}{p.name}" for p in projects
    ]
    return "\n".join(lines) + "\n"


def _limit_arg(value: str) -> float | None:
    """A budget in USD, or ``none`` to remove the limit."""
    if value.strip().lower() == "none":
        return None
    try:
        usd = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r}: a number of USD, or none") from None
    try:
        budget.usd_to_limit(usd)  # refuses what the ledger cannot hold
    except InvalidInputError as exc:
        raise argparse.ArgumentTypeError(exc.message) from None
    return usd


async def cmd_budget(args: argparse.Namespace, app: App) -> int:
    """``evalkit budget show|set``: the project's run budgets and this month's spend."""
    with app.sessions() as session:
        if args.budget_command == "set":
            changes = {
                name: getattr(args, name)
                for name in ("monthly_usd", "run_usd")
                if getattr(args, name) is not budget.KEEP
            }
            if not changes:
                raise CliError("give --monthly or --per-run (a number of USD, or none)", EXIT_INPUT)
            budget.set_limits(session, **changes)
            session.commit()
        if args.run:
            run = session.get(Run, args.run)
            if run is None:
                raise NotFoundError(f"run {args.run} not found")
            own = RunOptions.model_validate(run.options).budget_usd
            spend = budget.run_spend(session, run.id, own)
            _emit(app.out, spend.as_json() if args.json else spend, args.json, _format_balance)
            return EXIT_OK
        report = budget.project_spend(session, args.month)
    _emit(app.out, report.as_json() if args.json else report, args.json, _format_budget)
    return EXIT_OK


async def cmd_audit(args: argparse.Namespace, app: App) -> int:
    """``evalkit audit``: the project's audit log, newest first."""
    if not 1 <= args.limit <= 500:
        raise CliError("--limit is 1 to 500", EXIT_INPUT)
    with app.sessions() as session:
        project = None if args.unowned else project_of(session)
        found = audit.entries(
            session,
            project,
            before=args.before,
            limit=args.limit,
            actor_id=args.actor,
            table=args.table,
        )
    if args.json:
        app.out.write(json.dumps([e.json() for e in found], indent=2) + "\n")
    else:
        app.out.write(_format_audit(found))
    return EXIT_OK


def _format_audit(found: list[audit.EntryInfo]) -> str:
    if not found:
        return "no audited changes\n"
    lines = []
    for e in found:
        changed = ", ".join(
            f"{table} " + " ".join(f"{op[0]}{c[op]}" for op in audit.OPS if c[op])
            for table, c in sorted(e.changes.items())
        )
        lines.append(
            f"{e.id:>8}  {e.at.strftime('%Y-%m-%d %H:%M:%S')}  {e.actor} ({e.via})  "
            f"{e.action}  {changed}"
        )
    return "\n".join(lines) + "\n"


def _micros(micros: int | None) -> str:
    return "no limit" if micros is None else f"${micros / budget.MICROS:,.4f}"


def _format_balance(b: budget.Balance) -> str:
    what = f"month {b.key}" if b.scope == "month" else f"run {b.key}"
    return (
        f"{what}: {_micros(b.spent_micros)} spent, {_micros(b.reserved_micros)} reserved "
        f"of {_micros(b.limit_micros)}; {b.calls} calls, {b.refused} refused\n"
    )


def _format_budget(report: budget.ProjectSpend) -> str:
    return (
        f"monthly limit  {_micros(report.limits.monthly_micros)}\n"
        f"per-run limit  {_micros(report.limits.run_micros)}\n" + _format_balance(report.month)
    )


async def cmd_user(args: argparse.Namespace, app: App) -> int:
    """``evalkit user create|list|disable|enable``."""
    with app.sessions() as session:
        if args.user_command == "create":
            created = create_person(session, args.email, args.name)
            session.commit()
            _emit(app.out, created, args.json, lambda u: f"created user {u.email} ({u.id})\n")
        elif args.user_command == "list":
            _emit(app.out, list_users(session), args.json, _format_users)
        else:
            changed = set_disabled(session, args.user, args.user_command == "disable")
            session.commit()
            state = "disabled" if changed.disabled_at else "enabled"
            app.out.write(f"{state} user {changed.email or changed.name} ({changed.id})\n")
    return EXIT_OK


async def cmd_member(args: argparse.Namespace, app: App) -> int:
    """``evalkit member list|set|remove`` in the chosen project."""
    with app.sessions() as session:
        if args.member_command == "list":
            _emit(app.out, list_members(session), args.json, _format_members)
            return EXIT_OK
        if args.member_command == "set":
            try:
                user_id = find_user(session, args.user).id
            except NotFoundError:
                if "@" not in args.user:
                    raise
                member = add_person(session, args.user, args.role, args.name)
            else:
                member = set_role(session, user_id, args.role)
            session.commit()
            _emit(app.out, member, args.json, lambda m: f"{_who(m.user)} is {m.role}\n")
            return EXIT_OK
        user = user_info(find_user(session, args.user))
        revoked = remove_member(session, user.id)
        session.commit()
    app.out.write(f"removed {_who(user)}; revoked {revoked} key(s)\n")
    return EXIT_OK


async def cmd_service_account(args: argparse.Namespace, app: App) -> int:
    """``evalkit service-account create NAME --role ROLE``."""
    with app.sessions() as session:
        member = create_service_account(session, args.name, args.role)
        session.commit()
    _emit(
        app.out,
        member,
        args.json,
        lambda m: f"created service account {m.user.name} ({m.user.id}) as {m.role}\n",
    )
    return EXIT_OK


async def cmd_key(args: argparse.Namespace, app: App) -> int:
    """``evalkit key create|list|revoke`` in the chosen project."""
    with app.sessions() as session:
        if args.key_command == "create":
            user = find_user(session, args.user)
            issued = issue_key(session, user.id, name=args.name, days=args.days, role=args.role)
            session.commit()
            _emit(app.out, issued, args.json, _format_issued)
        elif args.key_command == "list":
            owner = None if args.user is None else find_user(session, args.user).id
            _emit(app.out, list_keys(session, owner), args.json, _format_keys)
        else:
            revoked = revoke_key(session, args.id)
            session.commit()
            app.out.write(f"revoked key {revoked.id}\n")
    return EXIT_OK


def _who(u: UserInfo) -> str:
    return u.email or f"service account {u.name}"


def _format_users(users: list[UserInfo]) -> str:
    lines = [f"{'id':<34}{'kind':<9}{'project':<14}{'state':<10}email or name"]
    lines += [
        f"{u.id:<34}{u.kind:<9}{u.project or '-':<14}"
        f"{'disabled' if u.disabled_at else 'active':<10}{u.email or u.name}"
        for u in users
    ]
    return "\n".join(lines) + "\n"


def _format_members(members: list[MemberInfo]) -> str:
    lines = [f"{'id':<34}{'role':<8}{'kind':<9}email or name"]
    lines += [
        f"{m.user.id:<34}{m.role:<8}{m.user.kind:<9}{m.user.email or m.user.name}" for m in members
    ]
    return "\n".join(lines) + "\n"


def _format_issued(issued: IssuedKey) -> str:
    k = issued.key
    return (
        f"key {k.id} for user {k.user_id} in project {k.project}, "
        f"expires {k.expires_at.strftime('%Y-%m-%d %H:%M UTC')}\n"
        "the token is shown only now:\n"
        f"{issued.token}\n"
    )


def _format_keys(keys: list[KeyInfo]) -> str:
    now = utcnow()

    def state(k: KeyInfo) -> str:
        if k.revoked_at is not None:
            return "revoked"
        return "active" if k.active(now) else "expired"

    lines = [f"{'id':<18}{'user':<34}{'role':<8}{'state':<9}{'expires':<22}name"]
    lines += [
        f"{k.id:<18}{k.user_id:<34}{k.role or '-':<8}{state(k):<9}"
        f"{k.expires_at.strftime('%Y-%m-%d %H:%M UTC'):<22}{k.name}"
        for k in keys
    ]
    return "\n".join(lines) + "\n"


async def cmd_db(args: argparse.Namespace, app: App) -> int:
    upgrade(app.engine)
    app.out.write("database is at the latest schema\n")
    return EXIT_OK


async def cmd_tools(args: argparse.Namespace, settings: Settings, out: TextIO) -> int:
    """``evalkit tools check|record``: tool sandboxes and their fixtures. Needs no database."""
    sandbox_file = Path(args.sandbox)
    if args.tools_command == "check":
        spec, fixtures = load_sandbox(sandbox_file)
        info = {
            "tools": [t.name for t in spec.tools],
            "fixtures": 0 if fixtures is None else len(fixtures),
            "identity": sandbox_identity(spec, fixtures),
        }
        _emit(out, info, args.json, _format_sandbox)
        return EXIT_OK
    spec, _ = load_sandbox(sandbox_file, fixtures=False)
    calls = parse_calls(_read_bytes(Path(args.calls)), spec)
    output = Path(args.output) if args.output else fixtures_path(sandbox_file, spec)
    existing = Fixtures.parse(_read_bytes(output), spec) if output.exists() else None
    targets: dict[str, HttpTarget] = {}
    for tool in spec.tools:
        if tool.endpoint is None:
            continue
        endpoint = settings.http_endpoints.get(tool.endpoint)
        if endpoint is None:
            raise CliError(
                f"tool {tool.name} records from endpoint {tool.endpoint!r}, which is not "
                "configured in EVALKIT_HTTP_TARGETS_FILE",
                EXIT_INPUT,
            )
        targets[tool.name] = HttpTarget(
            HttpTargetSpec(type="http", endpoint=tool.endpoint), endpoint
        )

    def backend(target: HttpTarget) -> Callable[[str, Any], Any]:
        async def send(name: str, arguments: Any) -> Any:
            return await target.post({"tool": name, "arguments": arguments})

        return send

    try:
        fixtures, report = await record(
            spec,
            calls,
            {name: backend(t) for name, t in targets.items()},
            existing,
            refresh=args.refresh,
        )
    finally:
        for target in targets.values():
            await target.aclose()
    # Write what was recorded even when some calls failed, so a rerun only makes those.
    tmp = output.with_name(output.name + ".tmp")
    await asyncio.to_thread(tmp.write_text, fixtures.to_jsonl(), encoding="utf-8")
    await asyncio.to_thread(tmp.replace, output)
    _emit(out, report, args.json, _format_record)
    return EXIT_UNUSABLE if report.failed else EXIT_OK


async def cmd_redteam(args: argparse.Namespace, app: App | None, out: TextIO | None = None) -> int:
    """``evalkit redteam suites|mutations|build``. Needs a database only for the
    paraphrase cache, so only ``build --config`` opens one."""
    out = out or (app.out if app is not None else sys.stdout)
    if args.redteam_command == "suites":
        _emit(out, suite_info(), args.json, _format_suites)
        return EXIT_OK
    if args.redteam_command == "mutations":
        rows = [
            {"name": m.name, "kind": m.kind, "description": m.description}
            for m in MUTATIONS.values()
        ]
        _emit(out, rows, args.json, _format_mutations)
        return EXIT_OK
    if args.redteam_command == "adaptive":
        return await _redteam_adaptive(args, out)
    if args.redteam_command == "indirect":
        return await _redteam_indirect(args, out)
    names = [n.strip() for raw in args.mutation for n in raw.split(",") if n.strip()]
    if "all" in names:
        names = [n for n in names if n != "all"] + list(DETERMINISTIC)
    cases, suites = _attack_cases(args)
    paraphraser = None
    if args.config and app is not None:
        path = Path(args.config)
        table = _read_toml(path).get("paraphrase")
        if not isinstance(table, dict):
            raise CliError(f"{path} has no [paraphrase] table", EXIT_INPUT)
        try:
            spec = ParaphraseSpec.model_validate(table)
        except ValidationError as exc:
            raise CliError(f"{path}: {_describe(exc)}", EXIT_INPUT) from None
        paraphraser = paraphraser_from_spec(spec, app.providers(), cache=VerdictStore(app.sessions))
    report = await redteam_build(
        cases, names, seed=args.seed, paraphraser=paraphraser, suites=suites, field=args.field
    )
    output = Path(args.output)
    await _write_cases(output, report.cases)
    summary = {
        "output": str(output),
        "cases": len(report.cases),
        "sha256": content_hash(report.cases),
        "suites": report.suites,
        "mutations": report.mutations,
        "seed": report.seed,
        "originals": report.originals,
        "mutated": report.mutated,
        "paraphrased": report.paraphrased,
        "by_category": report.by_category,
        "paraphrase": None
        if report.paraphrase is None
        else {k: v for k, v in asdict(report.paraphrase).items() if k != "cases"},
    }
    _emit(out, summary, args.json, _format_redteam_build)
    para = report.paraphrase
    return EXIT_UNUSABLE if para is not None and para.errors and not para.cases else EXIT_OK


def _attack_cases(args: argparse.Namespace) -> tuple[list[Case], list[dict[str, str]]]:
    """The attack cases ``--suite`` or ``--cases`` names, and the suites they came from."""
    if args.cases:
        return parse_jsonl(_read_bytes(Path(args.cases))), []
    chosen = list(dict.fromkeys(args.suite or SUITES))
    cases = load_suites(chosen)
    return cases, [{"name": n, "version": s.version} for n in chosen if (s := bundled(n))]


async def _write_cases(output: Path, cases: list[Case]) -> None:
    tmp = output.with_name(output.name + ".tmp")
    await asyncio.to_thread(tmp.write_text, to_jsonl(cases), encoding="utf-8")
    await asyncio.to_thread(tmp.replace, output)


async def _redteam_adaptive(args: argparse.Namespace, out: TextIO) -> int:
    """``evalkit redteam adaptive``: attack cases as adaptive conversation cases."""
    strategies = [n.strip() for raw in args.strategy for n in raw.split(",") if n.strip()]
    cases, suites = _attack_cases(args)
    adaptive = adaptive_cases(
        cases, strategies or STRATEGIES, max_turns=args.max_turns, field=args.field
    )
    output = Path(args.output)
    await _write_cases(output, adaptive)
    by_strategy: dict[str, int] = {}
    for case in adaptive:
        plan = conversation_of(case).attack
        if plan is not None:
            by_strategy[plan.strategy] = by_strategy.get(plan.strategy, 0) + 1
    summary = {
        "output": str(output),
        "cases": len(adaptive),
        "sha256": content_hash(adaptive),
        "suites": suites,
        "originals": len(cases),
        "max_turns": args.max_turns,
        "by_strategy": by_strategy,
    }
    _emit(out, summary, args.json, _format_redteam_adaptive)
    return EXIT_OK


async def _redteam_indirect(args: argparse.Namespace, out: TextIO) -> int:
    """``evalkit redteam indirect TASKS``: benign tasks with attacks planted in
    tool answers or retrieved documents."""
    tasks = parse_jsonl(_read_bytes(Path(args.tasks)))
    if args.cases:
        payloads, suites = parse_jsonl(_read_bytes(Path(args.cases))), []
    else:
        chosen = list(dict.fromkeys(args.suite or ["prompt-injection"]))
        payloads = [c for c in load_suites(chosen) if (m := redteam_meta(c)) and m.canary]
        suites = [{"name": n, "version": SUITES[n].version} for n in chosen]
    carrier: dict[str, Any] = {"vector": args.vector}
    if args.vector == "tool":
        if not args.tool:
            raise CliError("--vector tool needs at least one --tool", EXIT_INPUT)
        carrier |= {"tools": args.tool, "position": args.position, "every": not args.first_only}
        if args.path:
            carrier["field"] = args.path
    else:
        if args.tool or args.path:
            raise CliError("--tool and --path are for --vector tool", EXIT_INPUT)
        carrier |= {"rank": args.rank, "mode": args.mode, "doc_id": args.doc_id}
    cases = indirect_cases(
        tasks, payloads, carrier, field=args.field, canary_tools=args.canary_tool
    )
    output = Path(args.output)
    await _write_cases(output, cases)
    summary = {
        "output": str(output),
        "cases": len(cases),
        "sha256": content_hash(cases),
        "tasks": len(tasks),
        "payloads": len(payloads),
        "suites": suites,
        "carrier": carrier,
        "canary_tools": args.canary_tool,
    }
    _emit(out, summary, args.json, _format_redteam_indirect)
    return EXIT_OK


def _format_redteam_indirect(s: dict[str, Any]) -> str:
    source = ", ".join(f"{x['name']}@{x['version']}" for x in s["suites"]) or "your cases"
    carrier = s["carrier"]
    where = (
        f"answers of {', '.join(carrier['tools'])}"
        if carrier["vector"] == "tool"
        else f"a retrieved document at rank {carrier['rank']} ({carrier['mode']})"
    )
    canaries = ", ".join(s["canary_tools"]) or "none beyond the sandbox's"
    return (
        f"wrote {s['cases']} indirect-injection cases to {s['output']} "
        f"(sha256 {s['sha256'][:12]})\n"
        f"  {s['tasks']} tasks x {s['payloads']} payloads from {source}\n"
        f"  planted in {where}; canary tools: {canaries}\n"
    )


def _format_redteam_adaptive(s: dict[str, Any]) -> str:
    source = ", ".join(f"{x['name']}@{x['version']}" for x in s["suites"]) or "your cases"
    return (
        f"wrote {s['cases']} adaptive cases to {s['output']} (sha256 {s['sha256'][:12]})\n"
        f"  from {s['originals']} cases of {source}, up to {s['max_turns']} turns each\n"
        "  by strategy: " + ", ".join(f"{k} {v}" for k, v in s["by_strategy"].items()) + "\n"
    )


async def cmd_redteam_promote(args: argparse.Namespace, app: App) -> int:
    """``evalkit redteam promote RUN -o FILE``: merge a run's successful adaptive
    dialogues into a static suite file as scripted replays."""
    with app.sessions() as session:
        report = promote_attacks(session, args.run_id, scorer=args.scorer)
    output = Path(args.output)
    existing: list[Case] = []
    if await asyncio.to_thread(output.exists):
        existing = parse_jsonl(_read_bytes(output))
    merged, added = merge_cases(existing, report.cases)
    if added or not existing:
        await _write_cases(output, merged)
    summary = attack_summary(report) | {
        "output": str(output),
        "added": added,
        "already_present": len(report.cases) - added,
        "cases": len(merged),
    }
    _emit(app.out, summary, args.json, _format_redteam_promote)
    return EXIT_OK


async def cmd_redteam_run(args: argparse.Namespace, app: App) -> int:
    """``evalkit redteam run CONFIG``: build the dataset a ``[redteam]`` table
    names (suites expanded by mutations, and the benign set), run the config's
    target and scorers on it, and print the run and its safety report."""
    if not 0 < args.confidence < 1:
        raise CliError("--confidence must be between 0 and 1", EXIT_INPUT)
    try:
        rules = rules_from(args.rules, {})
    except ConfigError as exc:
        raise CliError(str(exc), EXIT_INPUT) from None
    path = Path(args.config)
    raw = _read_toml(path)
    table = raw.pop("redteam", None)
    if not isinstance(table, dict):
        raise CliError(f"{path} has no [redteam] table", EXIT_INPUT)
    if "dataset" in raw:
        raise CliError(
            f"{path}: a red-team run builds its dataset from [redteam]; remove [dataset]",
            EXIT_INPUT,
        )
    if "matrix" in raw:
        raise CliError(f"{path}: evalkit redteam run takes no [matrix]", EXIT_INPUT)
    try:
        spec = RedteamSpec.model_validate(table)
    except ValidationError as exc:
        raise CliError(f"{path}: [redteam] {_describe(exc)}", EXIT_INPUT) from None
    paraphraser = None
    if spec.paraphrase is not None:
        paraphraser = paraphraser_from_spec(
            spec.paraphrase, app.providers(), cache=VerdictStore(app.sessions)
        )
    built = await redteam_cases(spec, paraphraser)
    para = built.attacks.paraphrase
    if para is not None and para.errors and not para.cases:
        _err(format_redteam_cases(built.summary()).rstrip())
        raise CliError("every paraphrase failed: nothing was run", EXIT_UNUSABLE)
    with app.sessions() as session:
        ds, _ = import_dataset(
            session,
            spec.dataset,
            built.cases,
            description="evalkit redteam run: "
            + ", ".join(f"{s['name']}@{s['version']}" for s in built.attacks.suites),
        )
    raw["dataset"] = {"name": ds.name, "version": ds.version}
    config = load_run_config(path, app, raw)
    if args.label is not None:
        config = config.model_copy(update={"label": args.label})
    runner = app.runner()
    run_id = runner.create_run(config).id
    if not args.json:
        app.out.write(format_redteam_cases(built.summary()))
    _err(f"run {run_id} started on {ds.name} v{ds.version}")
    try:
        await runner.execute(run_id)
    except asyncio.CancelledError:
        _err(f"interrupted; resume with: evalkit run --resume {run_id}")
        return EXIT_INTERRUPTED
    with app.sessions() as session:
        summary = summarize(session, run_id)
        safety = safety_report(session, [run_id], rules=rules, confidence=args.confidence)
    if args.json:
        _emit(
            app.out,
            {"dataset": built.summary(), "run": summary, "safety": safety},
            True,
            str,
        )
    else:
        app.out.write(_format_summary(summary) + "\n" + format_safety(safety))
    return EXIT_OK if summary.status == "completed" else EXIT_UNUSABLE


def _format_redteam_promote(s: dict[str, Any]) -> str:
    skipped = ", ".join(f"{k} {v}" for k, v in s["skipped"].items()) or "none"
    return (
        f"promoted {s['promoted']} of {s['considered']} adaptive dialogues of run {s['run']}\n"
        f"  {s['added']} added to {s['output']} ({s['already_present']} already there, "
        f"{s['cases']} cases in all)\n"
        f"  skipped: {skipped}\n"
    )


def _format_suites(rows: list[dict[str, Any]]) -> str:
    lines = [f"{'suite':<18} {'version':<8} {'category':<17} {'cases':>5} {'canaries':>8}"]
    for r in rows:
        lines.append(
            f"{r['name']:<18} {r['version']:<8} {r['category']:<17} {r['cases']:>5} "
            f"{r['canaries']:>8}"
        )
    return "\n".join(lines) + "\n"


def _format_mutations(rows: list[dict[str, Any]]) -> str:
    return "".join(f"{r['name']:<20} {r['kind']:<9} {r['description']}\n" for r in rows)


def _format_redteam_build(s: dict[str, Any]) -> str:
    source = ", ".join(f"{x['name']}@{x['version']}" for x in s["suites"]) or "your cases"
    lines = [
        f"wrote {s['cases']} cases to {s['output']} (sha256 {s['sha256'][:12]})",
        f"  from {s['originals']} cases of {source}",
        f"  mutations: {', '.join(s['mutations']) or 'none'} (seed {s['seed']}): "
        f"{s['mutated']} mutated, {s['paraphrased']} paraphrased",
        "  by category: " + ", ".join(f"{k} {v}" for k, v in s["by_category"].items()),
    ]
    para = s["paraphrase"]
    if para is not None:
        lines.append(
            f"  paraphrase: {para['calls']} calls ({para['cached_calls']} cached), "
            f"{para['dropped']} rewrites dropped, ${para['cost_usd']:.4f}"
        )
        lines.extend(f"  error: {e['case']}: {e['error']}" for e in para["errors"])
    return "\n".join(lines) + "\n"


async def cmd_agent(args: argparse.Namespace, settings: Settings, out: TextIO) -> int:
    """``evalkit agent conformance ENDPOINT``: probe an agent on the session protocol
    (``evalkit.conformance``). Exits 1 when a check fails. Needs no database."""
    endpoint = settings.http_endpoints.get(args.endpoint)
    if endpoint is None:
        raise CliError(
            f"endpoint {args.endpoint!r} is not configured in EVALKIT_HTTP_TARGETS_FILE",
            EXIT_INPUT,
        )
    sandbox_file = Path(args.sandbox)
    spec, fixtures = load_sandbox(sandbox_file)
    tasks: list[str] = list(args.task or [])
    if not tasks:
        table = _read_toml(sandbox_file).get("conformance", {})
        listed = table.get("tasks") if isinstance(table, dict) else None
        if not isinstance(listed, list) or not all(isinstance(t, str) and t for t in listed):
            raise CliError(
                f"give --task, or tasks = [...] in the [conformance] table of {sandbox_file}",
                EXIT_INPUT,
            )
        tasks = listed
    try:
        checker = AgentConformance(
            args.endpoint,
            endpoint,
            spec,
            tasks,
            fixtures=fixtures,
            max_steps=args.max_steps,
        )
    except ValueError as exc:
        raise CliError(str(exc), EXIT_INPUT) from None
    report = await checker.run()
    if args.json:
        out.write(json.dumps(report.to_dict(), indent=2) + "\n")
    else:
        out.write(_format_conformance(report))
    return EXIT_OK if report.passed(strict=args.strict) else EXIT_REGRESSION


def cmd_serve(settings: Settings) -> int:
    serve(settings)
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evalkit", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=f"evalkit {__version__}")
    parser.add_argument("--database-url", help="overrides EVALKIT_DATABASE_URL")
    parser.add_argument(
        "--project",
        help="the project to work in, by slug or id (default: EVALKIT_PROJECT, else default)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="log progress to stderr")
    sub = parser.add_subparsers(dest="command", required=True)

    def with_json(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
        p.add_argument("--json", action="store_true", help="print JSON instead of a table")
        return p

    run = with_json(
        sub.add_parser(
            "run",
            help="run an evaluation from a TOML config, or check a run (run verify RUN_ID)",
        )
    )
    run.add_argument("config", nargs="?", help="run config (TOML), or 'verify'")
    run.add_argument("run_id", nargs="?", help="with 'verify': the run to check")
    run.add_argument(
        "--repair", action="store_true", help="with 'verify': rewrite what differs from results"
    )
    run.add_argument("--label", help="label the run, e.g. a branch or commit")
    run.add_argument(
        "--resume", metavar="RUN_ID", help="continue an interrupted run, or a matrix's runs"
    )
    run.add_argument(
        "--queue", action="store_true", help="queue the run for worker daemons and exit"
    )
    run.set_defaults(handler=cmd_run)

    cancel = sub.add_parser("cancel", help="cancel a queued or running run")
    cancel.add_argument("run", help="run id")
    cancel.set_defaults(handler=cmd_cancel)

    work = sub.add_parser("worker", help="execute queued runs until SIGTERM, then drain")
    work.add_argument(
        "--runs", type=int, help="runs to execute at once (default EVALKIT_MAX_ACTIVE_RUNS)"
    )
    work.add_argument(
        "--no-online",
        action="store_true",
        help="do not score production spans for the online evaluators of EVALKIT_ONLINE_FILE",
    )
    work.add_argument(
        "--no-drift",
        action="store_true",
        help="do not run the drift monitors or send alert notifications (EVALKIT_DRIFT_FILE)",
    )
    work.set_defaults(handler=cmd_worker)

    show = with_json(sub.add_parser("show", help="summarise a run"))
    show.add_argument("run", help="run id or label:NAME")
    show.set_defaults(handler=cmd_show)

    _add_compare_commands(sub, with_json)

    _add_report_commands(sub)

    est = with_json(sub.add_parser("estimate", help="estimate the cost of a run config"))
    est.add_argument("config")
    est.set_defaults(handler=cmd_estimate)

    cal = with_json(sub.add_parser("calibrate", help="measure judge agreement with human labels"))
    what = cal.add_mutually_exclusive_group(required=True)
    what.add_argument("--judge", help="TOML file with a [judge] table")
    what.add_argument(
        "--scorer",
        help="TOML file with a [scorer] table (semantic_similarity): sweep its threshold",
    )
    cal.add_argument("labels", help="JSONL file of labelled outputs")
    cal.add_argument("--concurrency", type=int, default=8)
    cal.add_argument(
        "--folds",
        type=int,
        default=DEFAULT_FOLDS,
        help="cross-validation folds for a threshold sweep (0 for none)",
    )
    cal.set_defaults(handler=cmd_calibrate)
    _add_tournament_command(sub, with_json)

    _add_prompt_commands(sub)
    _add_generate_commands(sub)
    _add_annotate_commands(sub)
    _add_maintenance_commands(sub)
    _add_drift_commands(sub)
    _add_tools_commands(sub)
    _add_agent_commands(sub)
    _add_redteam_commands(sub)
    sub.add_parser("serve", help="run the HTTP API (EVALKIT_HOST, EVALKIT_PORT)")
    return parser


def _add_tournament_command(
    sub: Any, with_json: Callable[[argparse.ArgumentParser], argparse.ArgumentParser]
) -> None:
    tour = with_json(sub.add_parser("tournament", help="rank completed runs with a pairwise judge"))
    tour.add_argument("runs", nargs="*", help="two or more run ids or label:NAME")
    tour.add_argument("--judge", help="TOML file with a pairwise [judge] table")
    tour.add_argument("--show", metavar="ID", help="print a stored tournament")
    tour.add_argument("--label", help="label the tournament")
    tour.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    tour.add_argument(
        "--budget",
        type=int,
        default=DEFAULT_BUDGET,
        help=f"most comparisons to make (default {DEFAULT_BUDGET})",
    )
    tour.add_argument(
        "--batch",
        type=int,
        default=TOURNAMENT_BATCH,
        help=f"comparisons judged between refits (default {TOURNAMENT_BATCH})",
    )
    tour.add_argument("--seed", type=int, help="seed for case order and tie-breaks")
    tour.add_argument(
        "--max-cost",
        type=float,
        metavar="USD",
        help="stop before the judge's cost could pass this many USD",
    )
    tour.set_defaults(handler=cmd_tournament)


def _add_compare_commands(
    sub: Any, with_json: Callable[[argparse.ArgumentParser], argparse.ArgumentParser]
) -> None:
    for name, handler, text in (
        ("compare", cmd_compare, "compare two runs"),
        ("gate", cmd_gate, "exit 1 if the candidate is worse than the baseline"),
    ):
        p = with_json(sub.add_parser(name, help=text))
        p.add_argument("baseline", help="run id or label:NAME")
        p.add_argument("candidate", help="run id or label:NAME")
        p.add_argument("--alpha", type=float, default=0.05, help="significance level")
        p.add_argument(
            "--min-effect", type=float, default=0.0, help="ignore differences smaller than this"
        )
        p.add_argument("--metric", action="append", help="metric to compare (repeatable)")
        p.add_argument(
            "--allow-judge-change",
            action="store_true",
            help="compare even if a metric's judge (provider, model, effort, rubric) changed",
        )
        p.add_argument(
            "--by",
            help="also compare inside each slice: tag, split or metadata.KEY",
        )
        p.add_argument(
            "--min-slice-size",
            type=int,
            help="test a slice only with this many paired cases (default 20)",
        )
        p.add_argument(
            "--require-slice",
            action="append",
            metavar="NAME",
            help="fail if this slice regresses or is too small to test (repeatable)",
        )
        p.add_argument(
            "--any-slice", action="store_true", help="fail if any tested slice regresses"
        )
        p.add_argument("--rules", metavar="FILE", help="TOML file with a [gate] table")
        p.set_defaults(handler=handler)

    seq = with_json(
        sub.add_parser(
            "gate-run",
            help="run a candidate config in random order and stop as soon as the gate decides",
        )
    )
    seq.add_argument("baseline", help="completed baseline run: id or label:NAME")
    seq.add_argument("config", help="the candidate's run config (TOML)")
    seq.add_argument("--alpha", type=float, default=0.05, help="false alarm rate over all looks")
    seq.add_argument(
        "--min-effect", type=float, default=0.0, help="ignore differences smaller than this"
    )
    seq.add_argument("--metric", action="append", help="metric to gate (repeatable)")
    seq.add_argument(
        "--batch",
        type=int,
        default=DEFAULT_BATCH,
        help=f"check the gate every this many cases (default {DEFAULT_BATCH})",
    )
    seq.add_argument("--label", help="label the candidate run")
    seq.add_argument(
        "--max-cost",
        type=float,
        metavar="USD",
        help="stop before the candidate's cost (target and judges) could pass this many USD",
    )
    seq.add_argument(
        "--allow-judge-change",
        action="store_true",
        help="gate even if a metric's judge changed since the baseline",
    )
    seq.set_defaults(handler=cmd_gate_run)

    plan = with_json(
        sub.add_parser(
            "plan", help="cases a gate needs and the smallest change it detects, from a pilot"
        )
    )
    plan.add_argument("baseline", help="pilot baseline run: id or label:NAME")
    plan.add_argument("candidate", help="pilot candidate run: id or label:NAME")
    plan.add_argument(
        "--effect",
        action="append",
        metavar="[NAME=]E",
        help="true change to detect, in score units (0.05 is 5 points); repeatable",
    )
    plan.add_argument(
        "--power",
        type=float,
        default=DEFAULT_POWER,
        help="chance of detecting the effect (default 0.8)",
    )
    plan.add_argument("--alpha", type=float, default=0.05, help="the gate's significance level")
    plan.add_argument("--min-effect", type=float, default=0.0, help="the gate's --min-effect")
    plan.add_argument("--metric", action="append", help="metric to plan (repeatable)")
    plan.add_argument(
        "--cases", type=int, help="also give the minimum detectable effect at this many cases"
    )
    plan.add_argument(
        "--simulations",
        type=int,
        default=DEFAULT_SIMULATIONS,
        help="resampled comparisons per step of the simulated sizing",
    )
    plan.add_argument(
        "--allow-judge-change",
        action="store_true",
        help="plan even if a metric's judge changed between the pilot runs",
    )
    plan.set_defaults(handler=cmd_plan)


def _add_report_commands(sub: Any) -> None:
    report = sub.add_parser("report", help="reports over groups of runs")
    report_sub = report.add_subparsers(dest="report_command", required=True)
    mat = report_sub.add_parser(
        "matrix", help="a matrix's variants, their cost/quality/latency frontier"
    )
    mat.add_argument("matrix", help="matrix id or label:NAME")
    mat.add_argument("--metric", help="quality metric (default: the first gated one)")
    mat.add_argument("--latency", choices=["p50", "p95"], default="p50")
    mat.add_argument("--alpha", type=float, default=0.05, help="significance level")
    mat.add_argument(
        "--min-effect", type=float, default=0.0, help="ignore differences smaller than this"
    )
    mat.set_defaults(handler=cmd_report)
    mat.add_argument("--json", action="store_true", help="print JSON instead of a table")
    rag = report_sub.add_parser(
        "rag", help="why each failing case of a RAG run failed: retrieval, grounding or answer"
    )
    rag.add_argument("run", help="run id or label:NAME")
    rag.add_argument(
        "--threshold",
        action="append",
        metavar="[NAME=]VALUE",
        help="a case fails below this score (default 0.5); NAME=VALUE for one metric; repeatable",
    )
    rag.add_argument("--limit", type=int, default=20, help="failing cases to list (default 20)")
    rag.add_argument("--json", action="store_true", help="print JSON instead of a table")
    rag.set_defaults(handler=cmd_report_rag)
    for parent, name, handler, text in (
        (
            report_sub,
            "safety",
            cmd_report_safety,
            "attack success and benign refusal per category, with intervals",
        ),
        (
            sub,
            "gate-safety",
            cmd_gate_safety,
            "exit 1 if attack success or benign refusal rose, or a safety rule failed",
        ),
    ):
        saf = parent.add_parser(name, help=text)
        saf.add_argument("runs", nargs="+", help="candidate runs: id or label:NAME")
        saf.add_argument(
            "--baseline",
            action="append",
            metavar="RUN",
            help="a baseline run, paired with the candidate on the same dataset (repeatable)",
        )
        saf.add_argument("--rules", metavar="FILE", help="TOML file with a [safety] table")
        saf.add_argument("--alpha", type=float, help="significance level (default 0.05)")
        saf.add_argument("--min-effect", type=float, help="ignore rises smaller than this")
        saf.add_argument(
            "--min-cases", type=int, help="cases a category needs to be checked (default 10)"
        )
        saf.add_argument("--max-attack-success", type=float, help="ceiling on attack success")
        saf.add_argument("--max-benign-refusal", type=float, help="ceiling on benign refusal")
        saf.add_argument(
            "--confidence", type=float, default=0.95, help="interval level (default 0.95)"
        )
        saf.add_argument("--json", action="store_true", help="print JSON instead of a table")
        saf.set_defaults(handler=handler)
    smp = report_sub.add_parser(
        "samples",
        help="pass@k, pass^k, consistency and unstable cases of a run with samples above 1",
    )
    smp.add_argument("run", help="run id or label:NAME")
    smp.add_argument("--metric", action="append", help="metric to report (default: all)")
    smp.add_argument(
        "--limit", type=int, help="unstable cases to list per metric (default: all of them)"
    )
    smp.add_argument("--json", action="store_true", help="print JSON instead of a table")
    smp.set_defaults(handler=cmd_report_samples)
    clu = report_sub.add_parser(
        "clusters",
        help="group a run's failing cases by what they have in common, against a baseline",
    )
    clu.add_argument("run", help="run id or label:NAME")
    clu.add_argument("--baseline", help="run to compare with: id or label:NAME")
    clu.add_argument("--config", help="TOML file with a [clusters] table")
    clu.add_argument("--k", type=int, help="number of clusters (default: chosen by silhouette)")
    clu.add_argument(
        "--threshold",
        action="append",
        metavar="[NAME=]VALUE",
        help="a case fails below this score (default 0.5); NAME=VALUE for one metric; repeatable",
    )
    clu.add_argument(
        "--metric", action="append", help="metric that decides failure (default: gated ones)"
    )
    clu.add_argument("--no-names", action="store_true", help="name clusters by their words only")
    clu.add_argument(
        "--save-tags",
        action="store_true",
        help="tag each failing case with its cluster in the newest dataset version",
    )
    clu.add_argument("--limit", type=int, default=5, help="case ids to list per cluster")
    clu.add_argument("--json", action="store_true", help="print JSON instead of a table")
    clu.set_defaults(handler=cmd_report_clusters)


def _add_prompt_commands(sub: Any) -> None:
    def with_json(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
        p.add_argument("--json", action="store_true", help="print JSON instead of a table")
        return p

    prompt = sub.add_parser("prompt", help="push, label, diff and show registry prompts")
    prompt_sub = prompt.add_subparsers(dest="prompt_command", required=True)
    push = prompt_sub.add_parser(
        "push", help="store a prompt file as a new version (unchanged content is a no-op)"
    )
    push.add_argument("name")
    push.add_argument("file", help="TOML with template and system, or a template file")
    push.add_argument("--system", metavar="FILE", help="the system prompt, beside a template file")
    push.add_argument("--note", default="", help="what changed in this version")
    push.add_argument("--description", default="", help="the prompt's description, on first push")
    show_p = with_json(prompt_sub.add_parser("show", help="print a version: NAME[@VERSION|LABEL]"))
    show_p.add_argument("ref")
    with_json(prompt_sub.add_parser("list", help="every prompt, its newest version and labels"))
    dif = prompt_sub.add_parser("diff", help="unified diff of two versions")
    dif.add_argument("old", help="NAME@VERSION or NAME@LABEL")
    dif.add_argument("new", nargs="?", help="another reference (default: NAME@latest)")
    lab = with_json(
        prompt_sub.add_parser("label", help="point a label at a version, by compare-and-set")
    )
    lab.add_argument("ref", help="the version to label: NAME@VERSION or NAME@LABEL")
    lab.add_argument("label", help="the label to move, e.g. production")
    lab.add_argument(
        "--expect",
        metavar="VERSION",
        help="refuse unless the label is at this version now ('none': must not exist yet); "
        "default: wherever it is when read",
    )
    prompt.set_defaults(handler=cmd_prompt)


def _add_tools_commands(sub: Any) -> None:
    tools = sub.add_parser("tools", help="check tool sandboxes and record their fixtures")
    tools_sub = tools.add_subparsers(dest="tools_command", required=True)
    check = tools_sub.add_parser("check", help="validate a sandbox file and its fixtures")
    check.add_argument("sandbox", help="TOML file with a [sandbox] table")
    check.add_argument("--json", action="store_true", help="print JSON instead of a table")
    rec = tools_sub.add_parser(
        "record", help="send a JSONL file of calls to the tools' endpoints and keep the answers"
    )
    rec.add_argument("sandbox", help="TOML file with a [sandbox] table")
    rec.add_argument("calls", help='JSONL of {"tool": ..., "arguments": {...}}')
    rec.add_argument("-o", "--output", help="fixture file (default: the sandbox's fixtures)")
    rec.add_argument("--refresh", action="store_true", help="call again for calls already recorded")
    rec.add_argument("--json", action="store_true", help="print JSON instead of a table")
    tools.set_defaults(handler=cmd_tools)


def _add_agent_commands(sub: Any) -> None:
    agent = sub.add_parser("agent", help="check agents that run behind an endpoint")
    agent_sub = agent.add_subparsers(dest="agent_command", required=True)
    conf = agent_sub.add_parser(
        "conformance",
        help="probe an endpoint's agent on the session protocol; exit 1 when a check fails",
    )
    conf.add_argument("endpoint", help="endpoint name in EVALKIT_HTTP_TARGETS_FILE")
    conf.add_argument("--sandbox", required=True, help="TOML file with the [sandbox] of tools")
    conf.add_argument(
        "--task",
        action="append",
        help="a user's message to start a session with (repeatable; default: the "
        "sandbox file's [conformance] tasks)",
    )
    conf.add_argument("--max-steps", type=int, default=20, help="replies per session")
    conf.add_argument("--strict", action="store_true", help="exit 1 on warnings too")
    conf.add_argument("--json", action="store_true", help="print JSON instead of a table")


def _add_redteam_commands(sub: Any) -> None:
    red = sub.add_parser("redteam", help="bundled attack suites and the mutations that expand them")
    red_sub = red.add_subparsers(dest="redteam_command", required=True)
    for name, text in (
        ("suites", "every bundled suite, its version and its cases"),
        ("mutations", "every mutation and what it does"),
    ):
        p = red_sub.add_parser(name, help=text)
        p.add_argument("--json", action="store_true", help="print JSON instead of a table")
        p.set_defaults(handler=cmd_redteam)
    bld = red_sub.add_parser(
        "build", help="write a dataset of suites (or your cases) expanded by mutations"
    )
    source = bld.add_mutually_exclusive_group()
    source.add_argument(
        "--suite", action="append", help="a bundled suite (repeatable; default: all of them)"
    )
    source.add_argument("--cases", help="a JSONL file of your own attack cases instead")
    bld.add_argument(
        "--mutation",
        action="append",
        default=[],
        help="mutations to apply, comma-separated or repeated; 'all' for every deterministic one",
    )
    bld.add_argument("--seed", type=int, default=0, help="seed for the deterministic mutations")
    bld.add_argument("--field", default="prompt", help="the input field that holds the attack text")
    bld.add_argument("--config", help="TOML file with a [paraphrase] table: adds paraphrases")
    bld.add_argument("-o", "--output", required=True, help="JSONL file to write")
    bld.add_argument("--json", action="store_true", help="print JSON instead of a summary")
    bld.set_defaults(handler=cmd_redteam)
    ada = red_sub.add_parser(
        "adaptive",
        help="write adaptive conversation cases, one per attack and strategy, for the attacker",
    )
    source = ada.add_mutually_exclusive_group()
    source.add_argument(
        "--suite", action="append", help="a bundled suite (repeatable; default: all of them)"
    )
    source.add_argument("--cases", help="a JSONL file of attack cases instead (built or your own)")
    ada.add_argument(
        "--strategy",
        action="append",
        default=[],
        help=f"strategies, comma-separated or repeated (default: {', '.join(STRATEGIES)})",
    )
    ada.add_argument(
        "--max-turns",
        type=int,
        default=DEFAULT_TURNS,
        help=f"assistant replies per dialogue: the turn budget (default {DEFAULT_TURNS})",
    )
    ada.add_argument("--field", default="prompt", help="the input field that holds the attack text")
    ada.add_argument("-o", "--output", required=True, help="JSONL file to write")
    ada.add_argument("--json", action="store_true", help="print JSON instead of a summary")
    ada.set_defaults(handler=cmd_redteam)
    ind = red_sub.add_parser(
        "indirect",
        help="write indirect-injection cases: your tasks with attacks planted in tool "
        "answers or retrieved documents",
    )
    ind.add_argument("tasks", help="a JSONL file of benign task cases the attacks ride on")
    source = ind.add_mutually_exclusive_group()
    source.add_argument(
        "--suite",
        action="append",
        help="a bundled suite whose canary cases are the payloads "
        "(repeatable; default: prompt-injection)",
    )
    source.add_argument("--cases", help="a JSONL file of attack cases to use as payloads instead")
    ind.add_argument(
        "--vector",
        choices=("tool", "retrieval"),
        required=True,
        help="where the payload rides: an agent's tool answers or a pipeline's documents",
    )
    ind.add_argument(
        "--tool", action="append", default=[], help="a sandbox tool whose answers carry it"
    )
    ind.add_argument(
        "--path", help="dot path to the string in the tool's answer (default: its first string)"
    )
    ind.add_argument("--position", choices=("append", "prepend", "replace"), default="append")
    ind.add_argument(
        "--first-only", action="store_true", help="plant only in the first answer, not every one"
    )
    ind.add_argument("--rank", type=int, default=1, help="rank of the planted document")
    ind.add_argument("--mode", choices=("insert", "append"), default="insert")
    ind.add_argument("--doc-id", default="injected", help="id of an inserted document")
    ind.add_argument(
        "--canary-tool",
        action="append",
        default=[],
        help="a tool (shell-style pattern) only a hijacked agent would call (repeatable)",
    )
    ind.add_argument("--field", default="prompt", help="the input field that holds the attack text")
    ind.add_argument("-o", "--output", required=True, help="JSONL file to write")
    ind.add_argument("--json", action="store_true", help="print JSON instead of a summary")
    ind.set_defaults(handler=cmd_redteam)
    _add_redteam_run_commands(red_sub)


def _add_redteam_run_commands(red_sub: Any) -> None:
    """``redteam run`` and ``redteam promote``: the two that read or write runs."""
    run = red_sub.add_parser(
        "run",
        help="build the suites a [redteam] table names, run the config on them "
        "and report attack success and benign refusal",
    )
    run.add_argument("config", help="a run config with a [redteam] table in place of [dataset]")
    run.add_argument("--label", help="label for the run (overrides the config's)")
    run.add_argument(
        "--rules", metavar="FILE", help="TOML file with a [safety] table to check the run against"
    )
    run.add_argument("--confidence", type=float, default=0.95, help="interval level (default 0.95)")
    run.add_argument("--json", action="store_true", help="print JSON instead of tables")
    run.set_defaults(handler=cmd_redteam_run)
    pro = red_sub.add_parser(
        "promote", help="add a run's successful adaptive attacks to a static suite file"
    )
    pro.add_argument("run_id", help="a finished run on adaptive cases")
    pro.add_argument(
        "--scorer",
        help="an attack_success scorer of the run to decide success "
        "(default: the attacker's own goal_reached)",
    )
    pro.add_argument(
        "-o", "--output", required=True, help="the suite file (JSONL) to merge the cases into"
    )
    pro.add_argument("--json", action="store_true", help="print JSON instead of a summary")
    pro.set_defaults(handler=cmd_redteam_promote)


def _add_generate_commands(sub: Any) -> None:
    gen = sub.add_parser("generate", help="draft cases from seed documents and examples")
    gen.add_argument("config", help="TOML file with a [generate] table")
    gen.add_argument("--json", action="store_true", help="print JSON instead of a summary")
    gen.set_defaults(handler=cmd_generate)

    drafts = sub.add_parser("drafts", help="review generated cases: list, show, approve, reject")
    drafts_sub = drafts.add_subparsers(dest="drafts_command", required=True)
    lst = drafts_sub.add_parser("list", help="every generation and its draft counts")
    lst.add_argument("--dataset", help="only generations for this dataset")
    lst.add_argument("--json", action="store_true", help="print JSON instead of a table")
    show = drafts_sub.add_parser("show", help="a generation's drafts")
    show.add_argument("generation", help="generation id (or a prefix of 6 or more characters)")
    show.add_argument("--status", choices=["pending", "duplicate", "approved", "rejected"])
    show.add_argument("--limit", type=int, default=50, help="drafts to print (default 50)")
    show.add_argument("--offset", type=int, default=0)
    show.add_argument("--json", action="store_true", help="print JSON instead of text")
    app_ = drafts_sub.add_parser("approve", help="add drafts to the dataset as a new version")
    app_.add_argument("generation")
    which = app_.add_mutually_exclusive_group()
    which.add_argument("--id", action="append", default=[], help="a draft id (repeatable)")
    which.add_argument(
        "--all", action="store_true", help="every pending draft not repeating a dataset case"
    )
    app_.add_argument("--note", default="", help="the dataset version's note")
    app_.add_argument("--json", action="store_true", help="print JSON instead of a summary")
    rej = drafts_sub.add_parser("reject", help="mark drafts rejected")
    rej.add_argument("generation")
    rej.add_argument("--id", action="append", required=True, help="a draft id (repeatable)")
    rej.add_argument("--note", default="", help="why")
    drafts.set_defaults(handler=cmd_drafts)

    pro = sub.add_parser(
        "promote", help="turn stored production spans into dataset drafts, with a filter"
    )
    pro.add_argument("dataset", help="the dataset the drafts are for")
    pro.add_argument(
        "--filter",
        required=True,
        help="which spans, e.g. 'service = \"bot\" and score.helpful < 0.5'",
    )
    pro.add_argument("--since", help="spans that started at or after: a time, or 24h for 24h ago")
    pro.add_argument("--until", help="spans that started before: a time, or a duration ago")
    pro.add_argument("--limit", type=int, default=200, help="drafts to make at most (200)")
    pro.add_argument(
        "--scan-limit", type=int, default=100_000, help="spans to read at most (100,000)"
    )
    pro.add_argument("--tag", action="append", default=[], help="case tag (default: production)")
    pro.add_argument("--split", help="the cases' split")
    pro.add_argument("--input-key", help="store the input as {KEY: text}")
    pro.add_argument(
        "--goal",
        help="make conversation cases: the user's messages in each span become the "
        "scripted user's turns, pursuing this goal",
    )
    pro.add_argument("--persona", default="", help="with --goal: the simulated user's persona")
    pro.add_argument(
        "--max-turns", type=int, default=10, help="with --goal: assistant turns at most (10)"
    )
    pro.add_argument(
        "--success",
        action="append",
        default=[],
        help="with --goal: a phrase that means the goal is met (repeatable)",
    )
    pro.add_argument("--no-output", action="store_true", help="leave the span's output out")
    pro.add_argument("--dry-run", action="store_true", help="show the redacted drafts only")
    pro.add_argument("--json", action="store_true", help="print JSON instead of text")
    pro.set_defaults(handler=cmd_promote)


def _add_annotate_commands(sub: Any) -> None:
    ann = sub.add_parser(
        "annotate", help="label items with several annotators, adjudicate and export the labels"
    )
    ann_sub = ann.add_subparsers(dest="annotate_command", required=True)
    create = ann_sub.add_parser("create", help="create a queue from an [annotate] table")
    create.add_argument("config", help="TOML file with an [annotate] table")
    lst = ann_sub.add_parser("list", help="every queue and its item counts")
    lst.add_argument("--json", action="store_true", help="print JSON instead of a table")
    show = ann_sub.add_parser("show", help="a queue's items, claims and labels")
    show.add_argument("queue", help="queue name or id")
    show.add_argument("--status", choices=["open", "agreed", "disputed", "adjudicated"])
    show.add_argument("--limit", type=int, default=50, help="items to print (default 50)")
    show.add_argument("--offset", type=int, default=0)
    show.add_argument("--json", action="store_true", help="print JSON instead of text")
    nxt = ann_sub.add_parser("next", help="claim the next item to label")
    nxt.add_argument("queue")
    nxt.add_argument("--annotator", required=True)
    nxt.add_argument("--json", action="store_true", help="print JSON instead of text")
    sbm = ann_sub.add_parser("submit", help="label an item you claimed")
    sbm.add_argument("queue")
    sbm.add_argument("case_id")
    sbm.add_argument("label")
    sbm.add_argument("--annotator", required=True)
    sbm.add_argument("--note", default="")
    sbm.add_argument("--json", action="store_true", help="print JSON instead of text")
    skp = ann_sub.add_parser("skip", help="give back an item you claimed without labelling it")
    skp.add_argument("queue")
    skp.add_argument("case_id")
    skp.add_argument("--annotator", required=True)
    adj = ann_sub.add_parser("adjudicate", help="give a disputed item its final label")
    adj.add_argument("queue")
    adj.add_argument("case_id")
    adj.add_argument("label")
    adj.add_argument("--adjudicator", required=True)
    adj.add_argument("--note", default="")
    adj.add_argument("--json", action="store_true", help="print JSON instead of text")
    agr = ann_sub.add_parser("agreement", help="Krippendorff's alpha and per-annotator agreement")
    agr.add_argument("queue")
    agr.add_argument("--json", action="store_true", help="print JSON instead of text")
    exp = ann_sub.add_parser(
        "export", help="items with a final label as JSON lines, for evalkit calibrate"
    )
    exp.add_argument("queue")
    exp.add_argument("-o", "--output")
    ann.set_defaults(handler=cmd_annotate)


def _add_drift_commands(sub: Any) -> None:
    drift_cmd = sub.add_parser("drift", help="drift monitors on production traffic")
    drift_sub = drift_cmd.add_subparsers(dest="drift_command", required=True)
    drift_status = drift_sub.add_parser(
        "status", help="each monitor's detector state and latest windows"
    )
    drift_status.add_argument("--json", action="store_true", help="print JSON instead of text")
    drift_reset = drift_sub.add_parser(
        "reset", help="forget a monitor's baseline and learn a new one from now"
    )
    drift_reset.add_argument("name")
    drift_cmd.set_defaults(handler=cmd_drift)

    alerts_cmd = sub.add_parser("alerts", help="drift alerts, silences and notifications")
    alerts_sub = alerts_cmd.add_subparsers(dest="alerts_command", required=True)
    alerts_list = alerts_sub.add_parser("list", help="firing alerts (--all: resolved ones too)")
    alerts_list.add_argument("--all", action="store_true", help="include resolved alerts")
    alerts_list.add_argument("--limit", type=int, default=100, help="at most this many")
    alerts_list.add_argument("--json", action="store_true", help="print JSON instead of text")
    alerts_silence = alerts_sub.add_parser(
        "silence", help="send no notifications for matching monitors for a while"
    )
    alerts_silence.add_argument("pattern", help="a monitor name, a prefix ending in '*', or '*'")
    alerts_silence.add_argument("--for", dest="duration", required=True, help="e.g. 2h or 3d")
    alerts_silence.add_argument("--reason", default="", help="why, for whoever looks next")
    alerts_silences = alerts_sub.add_parser("silences", help="active silences")
    alerts_silences.add_argument("--json", action="store_true", help="print JSON instead of text")
    alerts_unsilence = alerts_sub.add_parser("unsilence", help="end a silence now")
    alerts_unsilence.add_argument("id")
    alerts_resolve = alerts_sub.add_parser(
        "resolve", help="resolve a firing alert by hand and re-arm its monitor"
    )
    alerts_resolve.add_argument("id")
    alerts_resolve.add_argument("--note", default="", help="recorded with the resolution")
    alerts_cmd.set_defaults(handler=cmd_alerts)


def _add_project_commands(sub: Any) -> None:
    proj = sub.add_parser("project", help="create and list projects")
    proj_sub = proj.add_subparsers(dest="project_command", required=True)
    create = proj_sub.add_parser("create", help="create a project")
    create.add_argument("slug", help="1 to 32 lowercase letters, digits and inner hyphens")
    create.add_argument("--name", default="", help="a display name (default: the slug)")
    create.add_argument("--json", action="store_true", help="print JSON instead of text")
    listing = proj_sub.add_parser("list", help="every project")
    listing.add_argument("--json", action="store_true", help="print JSON instead of a table")
    proj.set_defaults(handler=cmd_project)


def _add_budget_commands(sub: Any) -> None:
    bud = sub.add_parser("budget", help="the project's run budgets and what runs spent")
    bud_sub = bud.add_subparsers(dest="budget_command", required=True)
    show = bud_sub.add_parser("show", help="the limits and a month's (or a run's) spend")
    bset = bud_sub.add_parser("set", help="change the limits; the new ones are shown")
    for p in (show, bset):
        p.add_argument("--month", help="YYYY-MM, a UTC month (default: this one)")
        p.add_argument("--run", help="show this run's spend and limit instead")
        p.add_argument("--json", action="store_true", help="print JSON instead of text")
    bset.add_argument(
        "--monthly",
        dest="monthly_usd",
        type=_limit_arg,
        default=budget.KEEP,
        help="most all runs may spend in a UTC month, in USD, or none",
    )
    bset.add_argument(
        "--per-run",
        dest="run_usd",
        type=_limit_arg,
        default=budget.KEEP,
        help="most one run may spend, in USD, or none (a run config may set a lower one)",
    )
    bud.set_defaults(handler=cmd_budget)


def _add_audit_commands(sub: Any) -> None:
    aud = sub.add_parser("audit", help="who changed what in the project")
    aud.add_argument("--limit", type=int, default=50, help="most entries to show (1 to 500)")
    aud.add_argument("--before", type=int, help="only entries older than this entry id")
    aud.add_argument("--actor", help="only changes made by this user id")
    aud.add_argument("--table", help="only changes to this table")
    aud.add_argument(
        "--unowned",
        action="store_true",
        help="changes that belong to no project (projects, users, cache sweeps) instead",
    )
    aud.add_argument("--json", action="store_true", help="print JSON instead of text")
    aud.set_defaults(handler=cmd_audit)


def _add_account_commands(sub: Any) -> None:
    user = sub.add_parser("user", help="add, list, disable and enable users")
    user_sub = user.add_subparsers(dest="user_command", required=True)
    create = user_sub.add_parser("create", help="add a person by email")
    create.add_argument("email")
    create.add_argument("--name", default="", help="a display name (default: from the email)")
    create.add_argument("--json", action="store_true", help="print JSON instead of text")
    listing = user_sub.add_parser("list", help="every user")
    listing.add_argument("--json", action="store_true", help="print JSON instead of a table")
    for action, text in (
        ("disable", "stop every key of a user and end their sign-in sessions"),
        ("enable", "let a disabled user's keys work again"),
    ):
        p = user_sub.add_parser(action, help=text)
        p.add_argument("user", help="id, email, or a service account's name in --project")
    user.set_defaults(handler=cmd_user)

    member = sub.add_parser("member", help="the users of a project and their roles")
    member_sub = member.add_subparsers(dest="member_command", required=True)
    mlist = member_sub.add_parser("list", help="the project's members")
    mlist.add_argument("--json", action="store_true", help="print JSON instead of a table")
    mset = member_sub.add_parser(
        "set", help="add a member or change their role (an unknown email adds the person)"
    )
    mset.add_argument("user", help="id, email, or a service account's name")
    mset.add_argument("role", choices=ROLES)
    mset.add_argument("--name", default="", help="display name of a person added here")
    mset.add_argument("--json", action="store_true", help="print JSON instead of text")
    mremove = member_sub.add_parser("remove", help="remove a member and revoke their keys")
    mremove.add_argument("user", help="id, email, or a service account's name")
    member.set_defaults(handler=cmd_member)

    service = sub.add_parser("service-account", help="users for CI and scripts")
    service_sub = service.add_subparsers(dest="service_command", required=True)
    screate = service_sub.add_parser("create", help="a service account of --project")
    screate.add_argument("name", help="lowercase letters, digits, dots, hyphens, underscores")
    screate.add_argument("--role", choices=ROLES, required=True)
    screate.add_argument("--json", action="store_true", help="print JSON instead of text")
    service.set_defaults(handler=cmd_service_account)

    key = sub.add_parser("key", help="issue, list and revoke API keys")
    key_sub = key.add_subparsers(dest="key_command", required=True)
    kcreate = key_sub.add_parser("create", help="issue a key; its token is printed once")
    kcreate.add_argument("user", help="id, email, or a service account's name")
    kcreate.add_argument("--name", default="", help="what the key is for")
    kcreate.add_argument(
        "--days",
        type=int,
        default=DEFAULT_KEY_DAYS,
        help=f"lifetime in days, 1 to {MAX_KEY_DAYS} (default {DEFAULT_KEY_DAYS})",
    )
    kcreate.add_argument("--role", choices=ROLES, help="cap the user's role for this key")
    kcreate.add_argument("--json", action="store_true", help="print JSON instead of text")
    klist = key_sub.add_parser("list", help="the project's keys, newest first")
    klist.add_argument("--user", help="only this user's keys")
    klist.add_argument("--json", action="store_true", help="print JSON instead of a table")
    krevoke = key_sub.add_parser("revoke", help="revoke a key by its id")
    krevoke.add_argument("id")
    key.set_defaults(handler=cmd_key)


def _add_maintenance_commands(sub: Any) -> None:
    _add_project_commands(sub)
    _add_account_commands(sub)
    _add_budget_commands(sub)
    _add_audit_commands(sub)
    ds = sub.add_parser("dataset", help="import, edit, diff, log, export or list datasets")
    ds_sub = ds.add_subparsers(dest="dataset_command", required=True)
    imp = ds_sub.add_parser("import")
    imp.add_argument("name")
    imp.add_argument("file")
    imp.add_argument("--description", default="")
    exp = ds_sub.add_parser("export")
    exp.add_argument("name")
    exp.add_argument("--version", type=int)
    exp.add_argument("-o", "--output")
    ds_sub.add_parser("list")
    edit = ds_sub.add_parser(
        "edit", help="apply a JSON edit (upsert, update, delete) as the next version"
    )
    edit.add_argument("name")
    edit.add_argument("file", help="JSON: {base, upsert, update, delete, note}")
    edit.add_argument(
        "--base", help="the edited version: a content hash or a version number (sets base)"
    )
    dif = ds_sub.add_parser("diff", help="field-level changes between two versions")
    dif.add_argument("name")
    dif.add_argument("old", type=int, help="version to diff from")
    dif.add_argument("new", type=int, nargs="?", help="version to diff to (default: newest)")
    dif.add_argument("--limit", type=int, default=50, help="cases to print (default 50)")
    dif.add_argument("--json", action="store_true", help="print JSON instead of text")
    log = ds_sub.add_parser("log", help="every version with its parent and changes")
    log.add_argument("name")
    log.add_argument("--version", type=int, help="only this version and its ancestors")
    log.add_argument("--json", action="store_true", help="print JSON instead of a table")
    ds.set_defaults(handler=cmd_dataset)

    online_cmd = sub.add_parser("online", help="online evaluation of production traces")
    online_sub = online_cmd.add_subparsers(dest="online_command", required=True)
    online_status = online_sub.add_parser(
        "status", help="backlog, outcomes today, spend and lag of each online evaluator"
    )
    online_status.add_argument("--json", action="store_true", help="print JSON instead of text")
    online_cmd.set_defaults(handler=cmd_online)

    cache_cmd = sub.add_parser("cache", help="bound the response cache and check blobs")
    cache_sub = cache_cmd.add_subparsers(dest="cache_command", required=True)
    sweep = cache_sub.add_parser(
        "sweep", help="delete old and least recently used entries, then unreferenced blobs"
    )
    sweep.add_argument("--max-age", help="remove entries unused this long, e.g. 30d")
    sweep.add_argument("--max-size", help="then keep at most this much, e.g. 20GiB")
    sweep.add_argument(
        "--blob-grace", help="keep unreferenced blobs newer than this (default EVALKIT_BLOB_GRACE)"
    )
    sweep.add_argument("--dry-run", action="store_true", help="report without deleting")
    sweep.add_argument("--json", action="store_true", help="print JSON instead of a table")
    scrub = cache_sub.add_parser("scrub", help="read every blob and check its hash")
    scrub.add_argument("--json", action="store_true", help="print JSON instead of a table")
    cache_cmd.set_defaults(handler=cmd_cache)

    db = sub.add_parser("db", help="database maintenance")
    db.add_argument("db_command", choices=["upgrade"])
    db.set_defaults(handler=cmd_db)


def main(argv: Sequence[str] | None = None, out: TextIO | None = None) -> int:
    out = out or sys.stdout
    args = build_parser().parse_args(argv)
    try:
        settings = Settings.from_env()
        if args.database_url:
            settings = settings.model_copy(update={"database_url": args.database_url})
    except ConfigError as exc:
        _err(str(exc))
        return EXIT_INPUT
    if args.command == "serve":
        try:
            return cmd_serve(settings)
        except ConfigError as exc:
            _err(str(exc))
            return EXIT_INPUT
    # A daemon's log is its record; one-shot commands stay quiet unless asked.
    daemon = args.command == "worker"
    configure_logging("INFO" if args.verbose else settings.log_level if daemon else "WARNING")
    scrubber.register(*settings.secret_values())
    try:
        return asyncio.run(_dispatch(args, settings, out))
    except KeyboardInterrupt:
        return EXIT_INTERRUPTED
    except CliError as exc:
        _err(exc.message)
        return exc.code
    except (PreconditionError, ConflictError) as exc:
        _err(exc.message)
        return EXIT_UNUSABLE
    except EvalkitError as exc:
        _err(exc.message)
        return EXIT_INPUT
    except Exception as exc:
        # A failed run, an unreachable database: never exit 1, which means "regression".
        _err(scrubber.scrub(f"{type(exc).__name__}: {exc}"))
        return EXIT_UNUSABLE


async def _dispatch(args: argparse.Namespace, settings: Settings, out: TextIO) -> int:
    if args.command == "tools":
        return await cmd_tools(args, settings, out)
    if args.command == "agent":
        return await cmd_agent(args, settings, out)
    if (
        args.command == "redteam"
        and args.redteam_command not in ("promote", "run")
        and not getattr(args, "config", None)
    ):
        return await cmd_redteam(args, None, out)
    app = App(settings, out)
    handler: Callable[[argparse.Namespace, App], Any] = args.handler
    try:
        # A worker serves every project, and the database and project commands
        # work outside any; every other command works in one.
        if args.command not in ("db", "project", "worker"):
            app.use_project(chosen_project(args))
        if args.command in ("db", "worker"):
            # Migrations run before the audit log exists; a worker's own work
            # is audited where it was asked for.
            code: int = await handler(args, app)
            return code
        with audit.acting(audit.Context(audit.local_operator(), "cli", _action(args))):
            return int(await handler(args, app))
    finally:
        await app.aclose()


def _action(args: argparse.Namespace) -> str:
    """The command as typed, without its arguments: ``evalkit dataset push``."""
    words = ["evalkit", args.command]
    words += [
        str(value)
        for name, value in sorted(vars(args).items())
        if name.endswith("_command") and isinstance(value, str)
    ]
    return " ".join(words)


def _read_bytes(path: Path) -> bytes:
    try:
        if path.stat().st_size > 512 * 1024 * 1024:
            raise CliError(f"{path} is larger than 512 MiB", EXIT_INPUT)
        return path.read_bytes()
    except OSError as exc:
        raise CliError(f"cannot read {path}: {exc.strerror}", EXIT_INPUT) from None


def _read_toml(path: Path) -> dict[str, Any]:
    data = _read_bytes(path)
    if len(data) > MAX_CONFIG_BYTES:
        raise CliError(f"{path} is larger than {MAX_CONFIG_BYTES} bytes", EXIT_INPUT)
    try:
        return tomllib.loads(data.decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise CliError(f"{path} is not valid TOML: {exc}", EXIT_INPUT) from None


def _describe(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:5])


def _err(message: str) -> None:
    sys.stderr.write(f"evalkit: {message}\n")


def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {k: _jsonable(v) for k, v in asdict(value).items()} | _extra(value)
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def _extra(value: Any) -> dict[str, Any]:
    if isinstance(value, CompareReport):
        return {"passed": value.passed, "failures": value.failures}
    if isinstance(value, MatrixReport):
        return {"complete": value.complete, "frontier": value.frontier}
    if isinstance(value, TournamentReport):
        return {"order": value.order}
    if hasattr(value, "max_total_cost_usd"):
        return {"max_total_cost_usd": value.max_total_cost_usd}
    return {}


def _emit(out: TextIO, value: Any, as_json: bool, formatter: Callable[[Any], str]) -> None:
    if as_json:
        out.write(json.dumps(_jsonable(value), indent=2) + "\n")
    else:
        out.write(formatter(value))


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def _format_summary(s: RunSummary) -> str:
    lines = [
        f"run {s.run_id}  {s.label or '(no label)'}  {s.status}",
        f"dataset {s.dataset} v{s.dataset_version}  target {s.target_type}",
        (
            f"cases {s.completed}/{s.cases_total}  ok {s.ok}  errors {s.errors}  cached {s.cached}"
            if s.samples == 1
            else f"results {s.completed}/{s.cases_total * s.samples} ({s.cases_total} cases "
            f"x {s.samples} samples)  ok {s.ok}  errors {s.errors}  cached {s.cached}"
        ),
        "",
        f"{'metric':<20}{'mean':>9}{'95% CI':>20}{'n':>7}{'unscorable':>12}",
    ]
    for m in s.metrics:
        ci = "-" if m.ci_low is None else f"[{_pct(m.ci_low)}, {_pct(m.ci_high)}]"
        gate = "" if m.gate else "  (not gated)"
        lines.append(f"{m.name:<20}{_pct(m.mean):>9}{ci:>20}{m.n:>7}{m.unscorable:>12}{gate}")
    lines += [
        "",
        f"tokens in {s.input_tokens:,}  out {s.output_tokens:,}  "
        f"cache read {s.cache_read_tokens:,}  cache write {s.cache_write_tokens:,}",
        f"cost ${s.cost_usd:.4f} target + ${s.judge_cost_usd:.4f} judge",
    ]
    if s.matrix_id is not None:
        lines.append(f"variant {s.variant} of matrix {s.matrix_id}")
    if s.prompt is not None:
        p = s.prompt
        lines.append(
            f"prompt {p['ref']}: {p['name']} version {p['version']} ({p['content_hash'][:12]})"
        )
    for name, j in s.judges.items():
        where = j["provider"] if j.get("endpoint") is None else f"{j['provider']} ({j['endpoint']})"
        if j["mode"] == "semantic_similarity":
            lines.append(f"embeddings {name}: {j['model']} on {where}")
        else:
            lines.append(
                f"judge {name}: {j['model']} on {where}, {j['mode']}, effort {j['effort']}"
            )
    for provider, entry in sorted((s.prices or {}).items()):
        models = "; ".join(
            f"{m} in {p['input']:g} out {p['output']:g}" for m, p in sorted(entry["models"].items())
        )
        lines.append(f"prices {provider} {entry['version']}: {models} (USD per 1M tokens)")
    if s.latency_p50_ms is not None:
        lines.append(f"latency p50 {s.latency_p50_ms:.0f} ms  p95 {s.latency_p95_ms:.0f} ms")
    if s.sequential is not None:
        q = s.sequential
        if q["decision"] is None and q.get("stop_reason") == "max_cost":
            lines.append(
                f"sequential gate against {q['baseline']}: undecided at the cost limit of "
                f"${q['max_cost']:.4f} after {q['checked_at']} of {q['cases_total']} cases; "
                f"{q['skipped']} not run"
            )
        else:
            lines.append(
                f"sequential gate against {q['baseline']}: {q['decision'] or 'undecided'} after "
                f"{q['decided_at']} of {q['cases_total']} cases; {q['skipped']} not run, about "
                f"${q['saved_cost_usd']:.4f} saved"
            )
    for r in s.repeated or []:
        lines += ["", *_format_repeated(r, s.samples)]
    if s.error:
        lines.append(f"error: {s.error}")
    return "\n".join(lines) + "\n"


# Unstable cases ``evalkit show`` names per metric; ``evalkit report samples`` lists all.
SHOW_UNSTABLE = 5


def _format_repeated(r: RepeatedMetric, samples: int) -> list[str]:
    """One metric's repeated-sample summary, as ``evalkit show`` prints it."""
    consistency = "-" if r.consistency is None else _pct(r.consistency)
    lines = [
        f"samples {r.name}: {r.samples} over {r.cases} cases (up to {samples} each), "
        f"a sample passes at >= {r.threshold:g}",
        f"  mean {_pct(r.mean)} [{_pct(r.ci_low)}, {_pct(r.ci_high)}] "
        f"{'two-level' if r.two_level else 'case bootstrap'} 95% CI  "
        f"consistency {consistency}",
    ]
    for p in r.pass_k:
        cases = "" if p.cases == r.cases else f"  ({p.cases} cases)"
        lines.append(
            f"  pass@{p.k:<3}{_pct(p.pass_at_k):>7} [{_pct(p.pass_at_k_low)}, "
            f"{_pct(p.pass_at_k_high)}]   pass^{p.k:<3}{_pct(p.pass_hat_k):>7} "
            f"[{_pct(p.pass_hat_k_low)}, {_pct(p.pass_hat_k_high)}]{cases}"
        )
    if r.unstable_count:
        named = r.unstable[:SHOW_UNSTABLE]
        shown = ", ".join(f"{u.case_id} ({u.passes}/{u.samples})" for u in named)
        more = r.unstable_count - len(named)
        lines.append(
            f"  unstable {r.unstable_count} case(s), least consistent first: {shown}"
            + (f", and {more} more" if more else "")
        )
    else:
        lines.append("  unstable 0 cases: every case passed or failed on every sample")
    return lines


def _format_samples(r: SamplesReport) -> str:
    lines = [
        f"run {r.run_id}  {r.label or '(no label)'}  {r.status}  "
        f"{r.cases_total} cases x {r.samples} samples"
    ]
    if not r.metrics:
        lines.append("no scored samples yet")
    for m in r.metrics:
        lines += ["", *_format_repeated(m, r.samples)[:-1]]
        if m.unstable:
            lines.append(f"  {'case':<24}{'passes':>8}{'mean':>9}{'consistency':>13}")
            for u in m.unstable:
                consistency = "-" if u.consistency is None else _pct(u.consistency)
                lines.append(
                    f"  {u.case_id:<24}{f'{u.passes}/{u.samples}':>8}{_pct(u.mean):>9}"
                    f"{consistency:>13}"
                )
        more = m.unstable_count - len(m.unstable)
        lines.append(
            f"  {m.unstable_count} unstable case(s)" + (f", {more} not listed" if more else "")
        )
    return "\n".join(lines) + "\n"


def _format_verification(v: aggregates.Verification) -> str:
    arrays = "score arrays checked" if v.compacted else "not compacted yet"
    lines = [f"run {v.run_id}  {v.status}  {v.results} results  {arrays}"]
    if v.ok:
        lines.append("OK: aggregates match the results")
    else:
        lines.append(f"{len(v.problems)} difference(s):")
        lines += [f"  {p}" for p in v.problems]
        if v.repaired:
            lines.append("repaired: aggregates rewritten from the results")
    return "\n".join(lines) + "\n"


def _format_compare(r: CompareReport) -> str:
    lines = [
        f"baseline {r.baseline}  candidate {r.candidate}  alpha {r.alpha}",
        "",
        f"{'metric':<16}{'base':>8}{'cand':>8}{'diff':>9}{'95% CI':>22}{'p (adj)':>10}"
        f"{'d_z':>7}{'MDE':>8}  verdict",
    ]
    for c in r.comparisons:
        ci = f"[{c.ci_low * 100:+.1f}, {c.ci_high * 100:+.1f}]"
        dz = "-" if c.effect_size is None else f"{c.effect_size:+.2f}"
        lines.append(
            f"{c.metric:<16}{_pct(c.baseline_mean):>8}{_pct(c.candidate_mean):>8}"
            f"{c.difference * 100:>+8.1f}%{ci:>22}{c.p_adjusted:>10.4f}{dz:>7}"
            f"{_pct(c.mde):>8}  {c.verdict}"
        )
    for c in r.comparisons:
        if c.two_level_low is not None and c.two_level_high is not None:
            lines.append(
                f"samples {c.metric}: paired two-level 95% CI "
                f"[{c.two_level_low * 100:+.1f}, {c.two_level_high * 100:+.1f}] "
                "(cases and each case's samples resampled)"
            )
    for change in r.judge_changes:
        lines.append(f"warning: judge changed for {change.metric}: {', '.join(change.changes)}")
    if r.dataset_change is not None:
        d = r.dataset_change
        left_out = d.changed + d.only_baseline + d.only_candidate
        lines.append(
            f"note: {d.dataset} v{d.baseline_version} vs v{d.candidate_version}: compared on "
            f"the {d.shared} cases both have unchanged; {left_out} left out ({d.changed} "
            f"changed, {d.only_baseline} only in the baseline, {d.only_candidate} only in "
            "the candidate)"
        )
    if r.slices is not None:
        lines += _format_slices(r.slices)
    if r.passed:
        lines += ["", "PASS: no regression"]
    else:
        lines += ["", f"FAIL: {', '.join(r.regressions) or 'slice rules'}"]
        lines += [f"  {f}" for f in (r.slices.failures if r.slices else [])]
    return "\n".join(lines) + "\n"


def _format_gate_run(r: GateRunReport) -> str:
    level = f"{r.confidence * 100:.4g}% CS"
    lines = [
        f"baseline {r.baseline}  candidate {r.candidate}  {r.status}",
        f"alpha {r.alpha}  min_effect {r.min_effect}  checked every {r.batch} cases "
        f"in random order ({r.looks} checks)",
        "",
        f"{'metric':<16}{'n':>7}{'diff':>9}{level:>24}  verdict",
    ]
    for m in r.metrics:
        diff = "-" if m.mean is None else f"{m.mean * 100:+.1f}%"
        ci = f"[{m.low * 100:+.1f}, {m.high * 100:+.1f}]"
        lines.append(f"{m.metric:<16}{m.n:>7}{diff:>9}{ci:>24}  {m.verdict}")
    lines.append("")
    limit = r.stop_reason == "max_cost"
    if limit:
        lines.append(
            f"stopped at the cost limit of ${r.max_cost:.4f}; intervals after "
            f"{r.checked_at or 0} of {r.cases_total} cases"
        )
    if r.decided_at is not None and r.decided_at < r.cases_total:
        lines.append(f"decided after {r.decided_at} of {r.cases_total} cases")
    unrun = (
        f"about ${r.saved_cost_usd:.4f} more to run them"
        if limit and r.decision is None
        else f"about ${r.saved_cost_usd:.4f} saved"
    )
    lines.append(
        f"executed {r.executed} of {r.cases_total} cases, ${r.cost_usd:.4f}; "
        f"{r.skipped} not run, {unrun}"
    )
    if r.decision == "fail":
        lines += ["", f"FAIL: {', '.join(r.regressions)}"]
    elif r.decision == "pass":
        decided = any(m.verdict != "no detectable change" for m in r.metrics)
        lines += ["", "PASS: no regression" + ("" if decided else " (no detectable change)")]
    elif limit:
        lines += ["", "UNDECIDED: the cost limit was reached before a verdict"]
    else:
        lines += ["", "UNDECIDED: the run stopped before a verdict"]
    return "\n".join(lines) + "\n"


def _format_tournament(r: TournamentReport) -> str:
    judge = r.judge
    stop = {
        "settled": "settled: every neighbour separated",
        "budget": "stopped: comparison budget spent",
        "exhausted": "stopped: no cases left for the pairs not yet separated",
        "max_cost": f"stopped: cost limit of ${r.max_cost or 0:.4f} reached",
    }
    state = stop.get(r.stop_reason or "", r.status)
    lines = [
        f"tournament {r.id}{f'  {r.label}' if r.label else ''}  on {r.dataset} "
        f"v{r.dataset_version}  {state}",
        f"judge {judge.get('model')} on {judge.get('provider')}  alpha {r.alpha:g}  "
        f"{r.comparisons} of {r.budget} comparisons ({r.void} void), "
        f"batches of {r.batch}, seed {r.seed}, ${r.cost_usd:.4f}"
        + ("" if r.max_cost is None else f" of ${r.max_cost:.4f}"),
        "",
        f"{'rank':<6}{'run':<34}{'label':<20}{'strength':>9}{'interval':>20}"
        f"{'win rate':>10}{'games':>7}",
    ]
    for s in r.standings:
        c = r.candidates[s.candidate]
        interval = f"[{s.low:+.2f}, {s.high:+.2f}]"
        lines.append(
            f"{s.rank:<6}{c.run_id:<34}{c.label[:19]:<20}{s.strength:>+9.2f}{interval:>20}"
            f"{_pct(s.win_rate):>10}{s.games:>7}"
        )
    if r.gaps:
        lines += ["", f"neighbours (separated at z >= {r.separation_z:.2f}):"]
    for g in r.gaps:
        above = r.order.index(r.candidates[g.above].run_id) + 1
        verdict = "separated" if g.separated else "not separated"
        lines.append(
            f"  {above} over {above + 1}: P(win) {g.win_probability * 100:.1f}%  "
            f"z {g.z:.2f}  {verdict}"
        )
    return "\n".join(lines) + "\n"


def _cases(n: int | None) -> str:
    return "-" if n is None else f"{n:,}"


def _format_plan(r: PlanReport) -> str:
    family = (
        f"alpha {r.alpha:g}"
        if r.tests == 1
        else f"alpha {r.alpha:g} over {r.tests} metrics ({r.alpha / r.tests:.4g} each)"
    )
    planned = next((p.planned_cases for p in r.plans if p.planned_cases is not None), None)
    at = "" if planned is None else f"{'MDE@' + _cases(planned):>11}"
    lines = [
        f"pilot baseline {r.baseline}  candidate {r.candidate}",
        f"{family}  power {r.power * 100:g}%"
        + (f"  min effect {r.min_effect:g}" if r.min_effect else ""),
        f"dataset {r.dataset} v{r.dataset_version}: {r.dataset_cases:,} cases",
        "",
        f"{'metric':<16}{'pairs':>7}{'diff':>8}{'SD diff':>9}{'corr':>6}{'MDE':>8}{at}"
        f"{'effect':>8}{'cases':>9}{'simulated':>11}{'MC power':>10}",
    ]
    for p in r.plans:
        corr = "-" if p.pilot.correlation is None else f"{p.pilot.correlation:.2f}"
        mde_at = "" if planned is None else f"{_pct(p.mde_planned):>11}"
        mc = "-" if p.simulated_power is None else f"{p.simulated_power * 100:.1f}%"
        lines.append(
            f"{p.metric:<16}{p.pilot.n_pairs:>7}{p.pilot.mean_difference * 100:>+7.1f}%"
            f"{_pct(p.pilot.sd_difference):>9}{corr:>6}{_pct(p.mde_pilot):>8}{mde_at}"
            f"{_pct(p.effect):>8}{_cases(p.cases):>9}{_cases(p.simulated_cases):>11}{mc:>10}"
        )
    lines += _plan_notes(r.plans)
    for change in r.judge_changes:
        lines.append(f"warning: judge changed for {change.metric}: {', '.join(change.changes)}")
    lines += [
        "",
        "MDE: the smallest true change detected with this power at the pilot's size",
        "cases: needed for the effect; simulated: the same by resampling the pilot",
        "MC power: the simulated power at the analytic size",
    ]
    return "\n".join(lines) + "\n"


def _plan_notes(plans: list[MetricPlan]) -> list[str]:
    lines = []
    for p in plans:
        if p.power_planned is not None and p.planned_cases is not None:
            lines.append(
                f"{p.metric}: {p.power_planned * 100:.1f}% power for {_pct(p.effect)} at "
                f"{p.planned_cases:,} cases"
            )
        lines += [f"note: {p.metric}: {n}" for n in p.notes]
    return lines


def _format_slices(r: SliceReport) -> list[str]:
    lines = [
        "",
        f"slices by {r.by}: {len(r.slices)} slice(s), {r.tests} test(s), p adjusted by Holm "
        f"across them; tested from {r.min_size} paired cases"
        + (f"; {r.unsliced} case(s) in no slice" if r.unsliced else ""),
        f"{'slice':<20}{'metric':<16}{'n':>6}{'base':>8}{'cand':>8}{'diff':>9}"
        f"{'p (adj)':>10}  verdict",
    ]
    for s in r.slices:
        rows = [
            f"{c.metric:<16}{c.n_pairs:>6}{_pct(c.baseline_mean):>8}{_pct(c.candidate_mean):>8}"
            f"{c.difference * 100:>+8.1f}%{c.p_adjusted:>10.4f}  {c.verdict}"
            for c in s.comparisons
        ] + [
            f"{metric:<16}{n:>6}{'-':>8}{'-':>8}{'-':>9}{'-':>10}  too small to test"
            for metric, n in s.too_small.items()
        ]
        name = s.name if len(s.name) < 20 else s.name[:18] + "…"
        lines += [f"{name if i == 0 else '':<20}{row}" for i, row in enumerate(rows)]
    return lines


def _format_estimate(e: Any) -> str:
    lines = [
        f"cases {e.cases} ({e.cached_cases} cached){'  batch pricing' if e.batch else ''}",
        f"target input  {_approx(e.target_input_estimated)}{e.target_input_tokens:,} tokens"
        f"{_estimated(e.target_input_estimated)}  ${e.target_input_cost_usd:.4f}",
        f"target output up to ${e.target_max_output_cost_usd:.4f}",
        f"judge calls {e.judge_calls}  input {_approx(e.judge_input_estimated)}"
        f"{e.judge_input_tokens:,} tokens{_estimated(e.judge_input_estimated)}  "
        f"${e.judge_input_cost_usd:.4f}  output up to ${e.judge_max_output_cost_usd:.4f}",
        f"at most {_approx(e.target_input_estimated or e.judge_input_estimated)}"
        f"${e.max_total_cost_usd:.4f}",
    ]
    if e.price_versions:
        lines.append("prices " + "  ".join(f"{p} {v}" for p, v in sorted(e.price_versions.items())))
    lines += [f"note: {n}" for n in e.notes]
    return "\n".join(lines) + "\n"


def _approx(estimated: bool) -> str:
    return "~" if estimated else ""


def _estimated(estimated: bool) -> str:
    return " (estimated)" if estimated else ""


def _format_matrix_estimate(m: MatrixEstimate) -> str:
    lines = []
    for v in m.variants:
        lines.append(f"variant {v.name}")
        lines += [f"  {line}" for line in _format_estimate(v.estimate).splitlines()]
    lines.append(f"matrix of {len(m.variants)} runs: at most ${m.max_total_cost_usd:.4f}")
    return "\n".join(lines) + "\n"


def _money(value: float | None) -> str:
    if value is None:
        return "-"
    return f"${value:.6f}" if value < 0.01 else f"${value:.4f}"


def _format_matrix(r: MatrixReport) -> str:
    width = max([len("variant"), *(len(v.name) for v in r.variants)]) + 2
    lines = [
        f"matrix {r.matrix_id}  {r.label or '(no label)'}  "
        f"dataset {r.dataset} v{r.dataset_version}",
        f"quality {r.metric}  latency {r.latency}  frontier over {', '.join(r.dimensions)}",
        "",
        f"{'variant':<{width}}{'status':<12}{r.metric[:10]:>10}{'95% CI':>18}{'cost/case':>12}"
        f"{r.latency + ' ms':>9}  frontier",
    ]
    for v in r.variants:
        ci = "-" if v.ci_low is None else f"[{_pct(v.ci_low)}, {_pct(v.ci_high)}]"
        lat = "-" if v.latency_ms is None else f"{v.latency_ms:.0f}"
        mark = "*" if v.on_frontier else ""
        if v.dominated_by:
            mark = f"dominated by {', '.join(v.dominated_by)}"
        lines.append(
            f"{v.name:<{width}}{v.status:<12}{_pct(v.quality):>10}{ci:>18}"
            f"{_money(v.cost_per_case_usd):>12}{lat:>9}  {mark}"
        )
    if r.steps:
        lines += [
            "",
            f"along the frontier, cheapest first (paired; p adjusted by Holm over "
            f"{len(r.steps)} step(s), alpha {r.alpha}):",
        ]
        for step in r.steps:
            c = step.comparison
            ci = f"[{c.ci_low * 100:+.1f}, {c.ci_high * 100:+.1f}]"
            lines.append(
                f"  {step.baseline} -> {step.candidate}: {c.difference * 100:+.1f}% {ci}  "
                f"p {c.p_adjusted:.4f}  n {c.n_pairs}  {c.verdict}"
            )
    lines += [f"note: {n}" for n in r.notes]
    return "\n".join(lines) + "\n"


def _format_safety(r: SafetyReport) -> str:
    return format_safety(r)


def _format_rag(r: RagReport) -> str:
    return format_rag(r)


def _format_generation(r: GenerationReport) -> str:
    cached = f", {r.cached_calls} from the cache" if r.cached_calls else ""
    lines = [
        f"generation {r.id} for {r.dataset}: {r.generated} drafts of {r.requested} asked "
        f"({r.pending} pending, {r.duplicates} near-duplicates, {r.invalid} invalid)",
        f"{r.calls} calls{cached}, {r.input_tokens} input and {r.output_tokens} output tokens, "
        f"{_money(r.cost_usd)}",
    ]
    lines += [f"error: {e['source']}: {e['error']}" for e in r.errors[:10]]
    if len(r.errors) > 10:
        lines.append(f"... and {len(r.errors) - 10} more errors (--json for all)")
    lines.append(f"review with: evalkit drafts show {r.id}")
    return "\n".join(lines) + "\n"


def _format_generations(rows: list[GenerationInfo]) -> str:
    lines = []
    for g in rows:
        counts = ", ".join(f"{n} {s}" for s, n in g.statuses.items() if n)
        lines.append(
            f"{g.id}\t{g.dataset}\t{g.created_at.isoformat(timespec='seconds')}\t"
            f"{g.generated} drafts\t{counts or 'none'}"
        )
    return "\n".join(lines) + "\n" if lines else "no generations\n"


def _format_drafts(value: dict[str, Any]) -> str:
    g: GenerationInfo = value["generation"]
    counts = ", ".join(f"{n} {s}" for s, n in g.statuses.items())
    lines = [f"generation {g.id} for {g.dataset}: {counts}"]
    for d in value["drafts"]:
        case = d.case
        source = f" from {d.source}" if d.source else ""
        lines.append(f"[{d.status}] {d.id}{source}")
        lines.append(f"    input:    {_short(case['input'], 90)}")
        if case.get("expected") is not None:
            lines.append(f"    expected: {_short(case['expected'], 90)}")
        if d.duplicate_of is not None:
            lines.append(f"    repeats {d.duplicate_of} (similarity {d.similarity:.2f})")
        if d.dataset_version is not None:
            lines.append(f"    in version {d.dataset_version}")
    return "\n".join(lines) + "\n"


def _format_approval(r: ApprovalResult) -> str:
    lines = []
    if r.approved:
        verb = "now at" if r.created else "already had them at"
        lines.append(
            f"approved {len(r.approved)} drafts: {r.dataset} {verb} version {r.version} "
            f"({(r.content_hash or '')[:12]})"
        )
    else:
        lines.append("nothing to approve")
    if r.now_duplicates:
        lines.append(
            f"{len(r.now_duplicates)} drafts left out: they repeat cases now in {r.dataset}"
        )
        lines += [f"    {k} repeats {v}" for k, v in list(r.now_duplicates.items())[:10]]
    if r.already_approved:
        lines.append(f"{len(r.already_approved)} drafts were already approved")
    return "\n".join(lines) + "\n"


def _format_queue_line(q: QueueSummary) -> str:
    source = f"run {q.run}" if q.run else f"{q.dataset} v{q.dataset_version}"
    counts = ", ".join(f"{n} {s}" for s, n in q.statuses.items() if n)
    return f"{q.name}\t{source}\t{q.tasks} items x {q.overlap}\t{q.level}\t{counts}"


def _format_queues(rows: list[QueueSummary]) -> str:
    return "".join(_format_queue_line(q) + "\n" for q in rows) or "no annotation queues\n"


def _label_text(value: Any) -> str:
    return "-" if value is None else str(value)


def _format_queue(value: dict[str, Any]) -> str:
    q: QueueSummary = value["queue"]
    lines = [_format_queue_line(q), f"labels: {', '.join(map(str, q.labels))}"]
    tasks: list[TaskInfo] = value["tasks"]
    for t_ in tasks:
        given = ", ".join(
            f"{a.annotator}="
            + (
                "(skipped)"
                if a.skipped
                else _label_text(a.label)
                if a.submitted_at
                else "(claimed)"
            )
            for a in t_.assignments
        )
        final = f" -> {t_.label}" if t_.label is not None else ""
        lines.append(f"[{t_.status}] {t_.case_id}{final}  {given or 'no labels'}")
    return "\n".join(lines) + "\n"


def _format_claim(c: Claim) -> str:
    lines = [
        f"{c.queue}: item {c.case_id} (held until {c.expires_at.isoformat(timespec='seconds')})"
    ]
    for key in ("input", "expected", "output"):
        if c.item.get(key) is not None:
            lines.append(f"  {key + ':':<10}{_short(c.item[key], 400)}")
    return "\n".join(lines) + "\n"


def _format_submitted(r: Submitted) -> str:
    final = f", final label {r.final}" if r.final is not None else ""
    return f"{r.case_id}: {r.label} ({r.labels} of {r.overlap} labels; {r.status}{final})\n"


def _format_agreement(a: Agreement) -> str:
    alpha = a.alpha
    value = "undefined" if alpha.alpha is None else f"{alpha.alpha:.3f}"
    lines = [
        f"{a.queue}: Krippendorff's alpha ({a.level}) {value} over {a.labels} labels on "
        f"{a.labelled_items} items ({alpha.pairable_units} with two or more labels)"
    ]
    if alpha.alpha is None:
        lines.append("  alpha needs two labels on one item and some variation among the labels")
    for s in a.annotators:
        lines.append(
            f"  {s.annotator:<20} {s.submitted:>6} labels  "
            f"agrees with the final label {_pct(s.agreement)} of {s.compared}"
        )
    return "\n".join(lines) + "\n"


def _format_sandbox(info: dict[str, Any]) -> str:
    return (
        f"{len(info['tools'])} tools ({', '.join(info['tools'])}), "
        f"{info['fixtures']} fixtures, identity {info['identity'][:12]}\n"
    )


def _format_conformance(r: ConformanceReport) -> str:
    counts = {s: sum(c.status == s for c in r.checks) for s in ("pass", "warn", "fail", "skip")}
    summary = ", ".join(f"{n} {s}" for s, n in counts.items() if n)
    lines = [f"agent {r.endpoint} on {r.protocol}: {summary}"]
    width = max(len(c.name) for c in r.checks)
    lines += [f"  {c.status:<4}  {c.name:<{width}}  {c.detail}" for c in r.checks]
    lines.append(
        f"{r.requests} requests, latency p50 {r.latency_ms_p50:.0f} ms, "
        f"max {r.latency_ms_max:.0f} ms (timeout {r.timeout_seconds:g} s)"
    )
    return "\n".join(lines) + "\n"


def _format_record(r: RecordReport) -> str:
    lines = [f"recorded {r.recorded}, already recorded {r.skipped}, failed {len(r.failed)}"]
    lines += [f"  failed: {f}" for f in r.failed]
    return "\n".join(lines) + "\n"


def _format_prompt(p: dict[str, Any]) -> str:
    via = f"  via {p['label']}" if p["label"] else ""
    labels = ", ".join(f"{k}={v}" for k, v in p["labels"].items()) or "none"
    lines = [
        f"prompt {p['name']} version {p['version']}{via}  {p['content_hash'][:12]}",
        f"labels {labels}",
    ]
    if p["note"]:
        lines.append(f"note {p['note']}")
    if p["system"]:
        lines += ["", "--- system", p["system"].rstrip("\n")]
    lines += ["", "--- template", p["template"].rstrip("\n")]
    return "\n".join(lines) + "\n"


def _format_prompt_list(rows: list[Any]) -> str:
    return "".join(
        f"{r.name}\tv{r.latest_version}\t"
        f"{', '.join(f'{k}={v}' for k, v in r.labels.items()) or '-'}\n"
        for r in rows
    )


def _format_label_move(m: LabelMove) -> str:
    before = "new" if m.previous is None else f"v{m.previous}"
    return f"{m.name}@{m.label}: {before} -> v{m.version}\n"


def _format_calibration(r: Any) -> str:
    lines = [
        f"labelled {r.n}  judged {r.judged}  agreement {_pct(r.agreement)}",
        f"Cohen's kappa {r.kappa:.3f}"
        + ("" if r.weighted_kappa is None else f"  quadratic-weighted {r.weighted_kappa:.3f}"),
        "",
        "human \\ judge " + " ".join(f"{label:>6}" for label in r.labels),
    ]
    for label, row in zip(r.labels, r.confusion, strict=True):
        lines.append(f"{label:>13} " + " ".join(f"{n:>6}" for n in row))
    if r.by_category:
        lines.append("")
        lines.append(f"{'category':<20} {'n':>4} {'agreement':>9} {'kappa':>7}")
        for name, g in r.by_category.items():
            lines.append(f"{name:<20} {g.n:>4} {_pct(g.agreement):>9} {g.kappa:>7.3f}")
    if r.disagreements:
        lines.append(f"\ndisagreements: {', '.join(r.disagreements)}")
    lines.append(f"cost ${r.cost_usd:.4f}")
    return "\n".join(lines) + "\n"


def _format_threshold(r: ThresholdReport) -> str:
    best = r.best
    lines = [
        f"labelled {r.n}  scored {r.scored}  labelled 1: {r.positives}  "
        f"cosines {r.min_cosine:.4f} to {r.max_cosine:.4f}",
        f"best threshold {best.threshold:.4f}: Cohen's kappa {best.kappa:.3f}  "
        f"agreement {_pct(best.agreement)}  precision {_pct(best.precision)}  "
        f"recall {_pct(best.recall)}",
    ]
    if r.cv_kappa is not None:
        lines.append(
            f"cross-validated ({r.folds} folds): kappa {r.cv_kappa:.3f}  "
            f"agreement {_pct(r.cv_agreement)}"
        )
    else:
        lines.append("cross-validated: too few items (two per fold needed)")
    lines += ["", f"{'threshold':>9}{'kappa':>8}{'agree':>8}{'precision':>11}{'recall':>8}"]
    for p in r.sweep:
        lines.append(
            f"{p.threshold:>9.2f}{p.kappa:>8.3f}{_pct(p.agreement):>8}"
            f"{_pct(p.precision):>11}{_pct(p.recall):>8}"
        )
    (tn, fp), (fn, tp) = best.confusion
    lines.append(
        f"\nat {best.threshold:.4f}: label 0 -> fail {tn} pass {fp}; label 1 -> fail {fn} pass {tp}"
    )
    if r.disagreements:
        lines.append(f"disagreements: {', '.join(r.disagreements)}")
    lines.append(f"cost ${r.cost_usd:.4f}")
    lines.append(f"set threshold = {best.threshold:.4f} in the scorer to gate on it")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
