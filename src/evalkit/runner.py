"""Executes runs: a bounded pool of workers, a response cache and crash-safe progress.

How a run stays correct when it is killed at any point:

* Each finished case is one row in ``results``, unique on (run, case, sample).
  On resume, the runner skips cases that already have a row, so a case is never
  executed and paid for twice after its result was saved. A run with
  ``samples = N`` executes every case N times; each sample is its own unit of
  work, with its own lease, result row and cache entries (the runner sets
  ``targets.base.sampling`` around the call, and every cache key carries the
  index), so "case" below means one sample of a case.
* Results are written by a single writer task in short transactions. No
  transaction is open while a worker waits on a model, so a slow target never
  holds a database connection, and a crash loses at most the results still
  queued for the writer.
* Any number of processes can execute one run. Each claims batches of cases
  through ``case_leases`` (see ``leases.py``), renews its leases with a
  heartbeat, and writes a result only while its lease on that case is still
  current. If a process dies, its leases expire and the others take the cases
  over. Whoever finds no unfinished case left marks the run completed with a
  compare-and-set, so exactly one process does it.
* Batch mode is the exception: a Message Batch is one paid request for the
  whole run, so a batch-mode run is executed by one process at a time, which
  holds a lease on the run row.
* A run can be cancelled (``runqueue.cancel``) or a process asked to drain
  (``request_drain``, on SIGTERM). A cancelled process saves the results it
  has and stops at once; a draining one stops claiming, gives back the cases
  it has not started and finishes the ones in flight, so no paid work is lost.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import math
import os
import random
import socket
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import timedelta
from typing import Any

from pydantic import TypeAdapter
from sqlalchemy import ColumnElement, case, exists, false, func, or_, select, true, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from evalkit import aggregates, audit, budget, cache, leases, matrix, metrics, prompts, runqueue
from evalkit.blobs import BlobStore
from evalkit.config import Settings
from evalkit.datasets import Case, conversation_of, get_dataset, load_cases
from evalkit.db.models import (
    CaseLease,
    Dataset,
    DatasetCase,
    Matrix,
    Result,
    ResultStage,
    ResultStep,
    ResultTurn,
    Run,
    as_utc,
    utcnow,
)
from evalkit.db.scoped import project_of
from evalkit.embeddings import EmbeddingStore
from evalkit.errors import (
    ConflictError,
    EvalkitError,
    InvalidInputError,
    NotFoundError,
    PreconditionError,
)
from evalkit.leases import Unit
from evalkit.logs import log_context, scrubber
from evalkit.pricing import PriceTable, price_changes, price_record
from evalkit.providers.anthropic import ClaudeClient
from evalkit.providers.registry import ANTHROPIC, ProviderRegistry
from evalkit.ratelimit import (
    Clock,
    Limiters,
    RateLimit,
    RateLimiter,
    RealClock,
    RetryStats,
    call_with_retries,
)
from evalkit.ratelimit_pg import PgRateLimiter
from evalkit.redaction import Redactor
from evalkit.runspec import CaseFilter, RunConfig, RunOptions
from evalkit.scorers import Scorer, ScoreResult, ScorerSpec, build_scorers
from evalkit.scorers.judge import LLMJudge, identity_changes
from evalkit.scorers.similarity import SemanticSimilarity
from evalkit.scorers.trajectory import TrajectoryJudge
from evalkit.sequential import random_order
from evalkit.simuser import ModelSimulator
from evalkit.targets import (
    Generation,
    Stage,
    Step,
    Target,
    TargetError,
    TargetSpec,
    Turn,
    Usage,
)
from evalkit.targets.agent import AgentTarget
from evalkit.targets.base import sampling
from evalkit.targets.conversation import ConversationTarget
from evalkit.targets.factory import build_target, identity
from evalkit.targets.http_agent import HttpAgentTarget
from evalkit.targets.pipeline import PipelineTarget
from evalkit.targets.prompt import PromptTarget
from evalkit.targets.retrieval import RetrievalTarget, query_of
from evalkit.targets.specs import (
    AgentTargetSpec,
    ConversationTargetSpec,
    HttpAgentTargetSpec,
    ModelSimulatorSpec,
    PipelineTargetSpec,
    PromptTargetSpec,
    RetrievalTargetSpec,
)

# Scorers that record an identity with the run and are priced like a judge.
Identified = (LLMJudge, SemanticSimilarity)

log = logging.getLogger(__name__)

WRITE_BATCH = 50
WRITE_LINGER_SECONDS = 0.2
MAX_ERROR_CHARS = 2000
RESUMABLE = ("pending", "queued", "running", "interrupted", "failed", "paused_budget")
STOPPED = ("cancelling", "cancelled")
MIN_CLAIM = 64
MAX_CLAIM = 500
# How soon to look again when unfinished cases are unowned but were not claimable
# (another worker had them locked, or was giving them back).
RECHECK_SECONDS = 0.05


def claim_size(concurrency: int) -> int:
    """Cases claimed per round trip. Each claim is a write, and on SQLite it waits
    for the result writer's lock, so claims are kept few; a dead process strands
    at most about twice this many cases, for one lease length."""
    return min(max(4 * concurrency, MIN_CLAIM), MAX_CLAIM)


_TARGET_SPEC: TypeAdapter[Any] = TypeAdapter(TargetSpec)
_SCORER_SPECS: TypeAdapter[list[Any]] = TypeAdapter(list[ScorerSpec])


@dataclass(frozen=True)
class StoredRun:
    """The parts of a run's config that execution needs, as stored on the run row."""

    target: Any
    scorers: list[Any]
    options: RunOptions
    filter: CaseFilter

    @classmethod
    def from_row(cls, run: Run) -> StoredRun:
        return cls(
            target=_TARGET_SPEC.validate_python(run.target_spec),
            scorers=_SCORER_SPECS.validate_python(run.scorers),
            options=RunOptions.model_validate(run.options),
            filter=CaseFilter.model_validate(run.case_filter),
        )


@dataclass(frozen=True)
class _Prepared:
    """A validated run config, with what its run row records about it."""

    config: RunConfig
    target_id: str
    judges: dict[str, Any]
    prices: dict[str, Any]


class LeaseLostError(EvalkitError):
    code = "conflict"


@dataclass
class CaseResult:
    case_id: str
    status: str
    # Which repeated sample of the case this is; 0 unless the run repeats cases.
    sample: int = 0
    output: str | None = None
    stop_reason: str | None = None
    cached: bool = False
    latency_ms: float = 0.0
    attempts: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    judge_input_tokens: int = 0
    judge_output_tokens: int = 0
    judge_cost_usd: float = 0.0
    scores: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    cache_entry: dict[str, Any] | None = None
    fence: int = 0
    # A conversation's generated turns, written as ``result_turns`` rows.
    turns: tuple[Turn, ...] = ()
    # An agent's trajectory, written as ``result_steps`` rows.
    steps: tuple[Step, ...] = ()
    # A pipeline's retrieval and generation, written as ``result_stages`` rows.
    stages: tuple[Stage, ...] = ()

    @property
    def unit(self) -> Unit:
        return (self.case_id, self.sample)

    def row(self, run_id: str) -> dict[str, Any]:
        values = {f: getattr(self, f) for f in _RESULT_FIELDS}
        values["scores"] = dict(self.scores)
        return {"run_id": run_id, **values}

    def turn_rows(self, run_id: str) -> list[dict[str, Any]]:
        return [
            {
                "run_id": run_id,
                "case_id": self.case_id,
                "sample": self.sample,
                "turn": t.index,
                "role": t.role,
                "content": t.content,
                "stop_reason": t.stop_reason,
                "cached": t.cached,
                "latency_ms": t.latency_ms,
                **_usage_fields(t.usage),
            }
            for t in self.turns
        ]

    def step_rows(self, run_id: str) -> list[dict[str, Any]]:
        return [
            {
                "run_id": run_id,
                "case_id": self.case_id,
                "sample": self.sample,
                "step": s.index,
                "kind": s.kind,
                "text": s.text,
                "stop_reason": _clip(s.stop_reason, 32),
                # A model may name a tool that does not exist, at any length.
                "tool": _clip(s.tool, 64),
                "call_id": _clip(s.call_id, 128),
                "arguments": s.arguments,
                "status": s.status,
                "result": s.result,
                "error": s.error,
                "source": s.source,
                "cached": s.cached,
                "latency_ms": s.latency_ms,
                **_usage_fields(s.usage),
            }
            for s in self.steps
        ]

    def stage_rows(self, run_id: str) -> list[dict[str, Any]]:
        return [
            {
                "run_id": run_id,
                "case_id": self.case_id,
                "sample": self.sample,
                "position": s.index,
                "stage": s.name,
                "output": s.output,
                "stop_reason": _clip(s.stop_reason, 32),
                "cached": s.cached,
                "latency_ms": s.latency_ms,
                **_usage_fields(s.usage),
            }
            for s in self.stages
        ]


_RESULT_FIELDS = tuple(
    f
    for f in CaseResult.__dataclass_fields__
    if f not in ("cache_entry", "fence", "turns", "steps", "stages")
)


@dataclass(frozen=True)
class ExecutionReport:
    run_id: str
    status: str
    executed: int
    cached: int
    errors: int
    skipped: int
    batched: int = 0
    refused: int = 0


def batch_custom_id(case_id: str, sample: int = 0) -> str:
    """Batch custom ids allow only [A-Za-z0-9_-]{1,64}; case ids allow more. A
    repeated sample is a request of its own, with its own id."""
    name = case_id if sample == 0 else f"{case_id}\x00{sample}"
    return "c" + hashlib.sha256(name.encode()).hexdigest()[:40]


def new_owner_id() -> str:
    return f"{socket.gethostname()[:32]}:{os.getpid()}:{uuid.uuid4().hex[:8]}"


def clean_error(message: str) -> str:
    message = scrubber.scrub(message)
    return message if len(message) <= MAX_ERROR_CHARS else message[: MAX_ERROR_CHARS - 3] + "..."


@dataclass(frozen=True)
class _Context:
    """Everything a worker needs for one run."""

    run_id: str
    target_hash: str
    config: StoredRun
    target: Target
    scorers: Sequence[Scorer]
    limiter: RateLimiter
    rng: random.Random
    # Units (case id, sample) still to execute, and each one's response cache key.
    pending: dict[Unit, Case]
    keys: dict[Unit, str]
    hits: dict[str, Any]
    # The run's side of the cost ledger, which every model call reserves on.
    account: budget.RunAccount | None = None
    # Set by the writer after every write, for a feeder waiting on its own results.
    written: asyncio.Event = field(default_factory=asyncio.Event)
    # Set by a worker when the work queue falls to ``low_water``, to wake the feeder.
    drained: asyncio.Event = field(default_factory=asyncio.Event)
    low_water: int = 0
    # Units a worker took off the queue after a drain began, to give back.
    unstarted: list[Unit] = field(default_factory=list)
    counts: dict[str, int] = field(
        default_factory=lambda: dict.fromkeys(
            ("executed", "cached", "errors", "batched", "refused"), 0
        )
    )


# A case, its sample index and the fence its result must carry.
_WorkQueue = asyncio.Queue[tuple[Case, int, int] | None]


@dataclass
class _Control:
    """How other code reaches a run this process is executing."""

    task: asyncio.Task[Any] | None
    # Set when the run was cancelled, so the CancelledError means "stop for good".
    cancelled: bool = False
    exclusive: bool = False
    # Set to drain: stop claiming, give back unstarted cases, finish the rest.
    draining: asyncio.Event = field(default_factory=asyncio.Event)
    # The status a drain ends in: None for "interrupted", or "stopped_early" when
    # a sequential gate decided the run before its last case.
    stop_as: str | None = None
    # The error recorded with ``stop_as`` (why a budget paused the run).
    stop_error: str = ""
    # Called on the event loop with the results of each write that were saved.
    on_written: Callable[[list[CaseResult]], None] | None = None
    # Called on the event loop with each result as a worker finishes it, before
    # it is written and before that worker starts another case.
    on_result: Callable[[CaseResult], None] | None = None


class Runner:
    def __init__(
        self,
        sessions: sessionmaker[Session],
        settings: Settings,
        *,
        claude: ClaudeClient | None = None,
        providers: ProviderRegistry | None = None,
        clock: Clock | None = None,
        owner: str | None = None,
        allow_import_paths: bool = False,
        target_factory: Callable[[Any], Target] | None = None,
        lease_ttl: timedelta | None = None,
        heartbeat_seconds: float | None = None,
        shared_limits: bool | None = None,
        blob_store: BlobStore | None = None,
    ) -> None:
        self.sessions = sessions
        # Long cached outputs go to the blob store when one is configured.
        self.blobs = blob_store if blob_store is not None else settings.open_blob_store()
        self.settings = settings
        self.claude = claude
        # Judges reach their provider through the registry. One the runner builds
        # itself has HTTP clients that ``aclose`` shuts; one passed in belongs to the caller.
        self._owns_providers = providers is None
        self.providers = providers or ProviderRegistry(
            settings.provider_configs(), settings.price_book(), claude=claude
        )
        self.clock = clock or RealClock()
        self.owner = owner or new_owner_id()
        self.allow_import_paths = allow_import_paths
        self.redactor = Redactor(settings.redaction)
        self._target_factory = target_factory
        self.lease_ttl = lease_ttl or timedelta(seconds=settings.lease_seconds)
        # Renew well before expiry so one slow database round trip cannot lose the lease.
        self.heartbeat_seconds = heartbeat_seconds or self.lease_ttl.total_seconds() / 3
        self._active: dict[str, _Control] = {}
        # Each run's metric names, for the aggregates written with its results.
        self._metrics: dict[str, list[str]] = {}
        # On PostgreSQL several processes may execute one run, so rate limits and
        # cool-downs live in the database where they all see them.
        self.shared_limits = (
            _dialect(sessions) == "postgresql" if shared_limits is None else shared_limits
        )
        # SQLite has one write lock per database, and a connection that finds it
        # taken backs off in sleeps of up to 100 ms. Claims and result writes from
        # this process take turns on a thread lock instead, which hands over at once.
        self._write_turn: contextlib.AbstractContextManager[Any] = (
            threading.Lock() if _dialect(sessions) == "sqlite" else contextlib.nullcontext()
        )

    async def aclose(self) -> None:
        if self._owns_providers:
            await self.providers.aclose()

    def create_run(self, config: RunConfig, *, queued: bool = False) -> Run:
        """Validate ``config`` against the stored dataset and record the run:
        ``pending`` for this process to execute, or ``queued`` for worker daemons."""
        if config.matrix is not None:
            raise InvalidInputError(
                "a config with a [matrix] table expands into several runs; "
                "create it as a matrix (API: POST /v1/matrices)"
            )
        config, pinned = self._resolve_prompt(config)
        prepared = self._validate(config)
        with self.sessions() as session:
            dataset = get_dataset(session, config.dataset.name, config.dataset.version)
            cases = self._select(session, dataset, config)
            run = self._new_run(
                session, prepared, dataset.id, len(cases), queued=queued, prompt=pinned
            )
            if queued:
                runqueue.notify(session, "queued", run.id)
            session.commit()
            return run

    def create_matrix(self, config: RunConfig, *, queued: bool = False) -> tuple[Matrix, list[Run]]:
        """Expand a ``[matrix]`` config into its child runs and record them, with
        the group, in one transaction: every variant is validated (its provider,
        model price and judges) before any is recorded."""
        # Resolved once, so every variant runs the same version even if the label moves.
        config, pinned = self._resolve_prompt(config)
        variants = matrix.expand(config)
        prepared = [(v, self._validate(v.config)) for v in variants]
        with self.sessions() as session:
            dataset = get_dataset(session, config.dataset.name, config.dataset.version)
            total = len(self._select(session, dataset, config))
            group = Matrix(
                id=uuid.uuid4().hex,
                label=config.label,
                dataset_id=dataset.id,
                axes=config.matrix.model_dump(mode="json") if config.matrix else {},
                config=config.model_dump(mode="json", by_alias=True, exclude={"matrix"}),
                created_at=utcnow(),
            )
            session.add(group)
            session.flush()
            runs = [
                self._new_run(
                    session,
                    p,
                    dataset.id,
                    total,
                    queued=queued,
                    group=group,
                    variant=v.axes(),
                    prompt=pinned,
                )
                for v, p in prepared
            ]
            if queued:
                runqueue.notify(session, "queued", runs[0].id)
            session.commit()
            return group, runs

    def _resolve_prompt(self, config: RunConfig) -> tuple[RunConfig, dict[str, Any] | None]:
        """Freeze a registry prompt into the config: the run keeps the content the
        reference names now, whatever the label points at later."""
        with self.sessions() as session:
            return prompts.resolve_config(session, config)

    def _validate(self, config: RunConfig) -> _Prepared:
        scorers = build_scorers(
            config.scorers, allow_import_paths=self.allow_import_paths, providers=self.providers
        )
        # What each judge is, frozen with the run: the gate refuses to pair runs whose
        # judges differ, and a later change to a provider's config cannot rewrite this.
        judges = {s.name: s.identity() for s in scorers if isinstance(s, Identified)}
        target = config.target
        target_id = identity(target, self.settings.http_endpoints, self.providers.configs)
        uses = [
            (s.provider, s.client.prices, s.model) for s in scorers if isinstance(s, Identified)
        ]
        if isinstance(target, PromptTargetSpec | AgentTargetSpec):
            # An unknown model would run with no cost accounting: refuse it before
            # recording the run, with the prices the target's provider will use.
            prices = self._price_table(target.provider)
            prices.require(target.model)
            uses.insert(0, (target.provider, prices, target.model))
        if isinstance(target, ConversationTargetSpec):
            uses[:0] = self._conversation_prices(target)
        if isinstance(target, PipelineTargetSpec):
            generation = target.generation
            prices = self._price_table(generation.provider)
            prices.require(generation.model)
            uses.insert(0, (generation.provider, prices, generation.model))
        if isinstance(target, HttpAgentTargetSpec) and isinstance(
            target.simulator, ModelSimulatorSpec
        ):
            # The agent reports its own cost; only its simulated user is priced here.
            prices = self._price_table(target.simulator.provider)
            prices.require(target.simulator.model)
            uses.insert(0, (target.simulator.provider, prices, target.simulator.model))
        if config.options.mode == "batch" and not (
            isinstance(target, PromptTargetSpec) and target.provider == ANTHROPIC
        ):
            raise InvalidInputError("batch mode is only available for Claude prompt targets")
        # The prices the run is costed at, frozen with it like its judges.
        return _Prepared(config, target_id, judges, price_record(uses))

    def _conversation_prices(
        self, target: ConversationTargetSpec
    ) -> list[tuple[str, PriceTable, str]]:
        """What a conversation's assistant and simulated user are priced at, after
        checking both models have a price."""
        models = [(target.provider, target.model)]
        if isinstance(target.simulator, ModelSimulatorSpec):
            models.append((target.simulator.provider, target.simulator.model))
        uses = []
        for provider, model in models:
            prices = self._price_table(provider)
            prices.require(model)
            uses.append((provider, prices, model))
        return uses

    def _price_table(self, provider: str) -> PriceTable:
        if provider == ANTHROPIC and self.providers.claude is None and self.claude is not None:
            return self.claude.prices
        return self.providers.price_table(provider)

    @staticmethod
    def _select(session: Session, dataset: Dataset, config: RunConfig) -> list[Case]:
        wanted = config.filter
        cases = load_cases(session, dataset, wanted.split, wanted.tags, wanted.cases)
        if wanted.cases:
            # A listed case that is not there is a mistake, not a smaller sample.
            present = set(
                session.scalars(
                    select(DatasetCase.case_id).where(
                        DatasetCase.dataset_id == dataset.id,
                        DatasetCase.case_id.in_(set(wanted.cases)),
                    )
                )
            )
            missing = [c for c in wanted.cases if c not in present]
            if missing:
                shown = ", ".join(repr(c) for c in missing[:5])
                more = f" and {len(missing) - 5} more" if len(missing) > 5 else ""
                raise InvalidInputError(
                    f"the filter lists cases dataset {dataset.name!r} version "
                    f"{dataset.version} does not have: {shown}{more}"
                )
        if not cases:
            raise InvalidInputError("the filter selects no cases from the dataset")
        if isinstance(config.target, ConversationTargetSpec) or (
            isinstance(config.target, HttpAgentTargetSpec) and config.target.simulator is not None
        ):
            # Say which case is malformed now, not as an error on every bad case.
            for case in cases:
                conversation_of(case)
        if isinstance(config.target, RetrievalTargetSpec | PipelineTargetSpec):
            for case in cases:
                query_of(case)
        return cases

    @staticmethod
    def _new_run(
        session: Session,
        prepared: _Prepared,
        dataset_id: int,
        cases_total: int,
        *,
        queued: bool,
        group: Matrix | None = None,
        variant: dict[str, Any] | None = None,
        prompt: dict[str, Any] | None = None,
    ) -> Run:
        config = prepared.config
        now = utcnow()
        run = Run(
            id=uuid.uuid4().hex,
            label=config.label,
            dataset_id=dataset_id,
            target_spec=config.target.model_dump(mode="json"),
            target_hash=prepared.target_id,
            scorers=[s.model_dump(mode="json", by_alias=True) for s in config.scorers],
            judges=prepared.judges,
            prices=prepared.prices,
            options=config.options.model_dump(mode="json"),
            case_filter=config.filter.model_dump(mode="json"),
            seed=config.options.seed,
            status="queued" if queued else "pending",
            queued_at=now if queued else None,
            priority=config.queue.priority,
            # A batch is one paid request for the whole run: one worker at a time.
            max_workers=1 if config.options.mode == "batch" else config.queue.max_workers,
            cases_total=cases_total,
            created_at=now,
            matrix_id=group.id if group is not None else None,
            variant=variant,
            prompt=prompt,
        )
        session.add(run)
        session.flush()
        return run

    @property
    def executing(self) -> set[str]:
        """Runs this process is executing now."""
        return set(self._active)

    def request_cancel(self, run_id: str) -> bool:
        """Stop executing ``run_id`` because it was cancelled: results already
        finished are saved, unfinished cases are given back. Returns whether this
        process was executing it."""
        control = self._active.get(run_id)
        if control is None or control.task is None:
            return False
        if not control.cancelled:
            control.cancelled = True
            control.task.cancel()
        return True

    def request_drain(self, run_id: str) -> bool:
        """Stop executing ``run_id`` without losing paid work: claim nothing more,
        give back cases no worker has started, finish and save the ones in flight.
        A batch-mode run stops at once (its batch id is saved, so a resume polls
        the same batch). Returns whether this process was executing it."""
        control = self._active.get(run_id)
        if control is None:
            return False
        control.draining.set()
        if control.exclusive and control.task is not None:
            control.task.cancel()
        return True

    def request_stop_early(self, run_id: str) -> bool:
        """Stop executing ``run_id`` because its verdict is already decided: drain
        it (no new cases; those in flight are finished and saved) and record it
        as ``stopped_early``, a final status. Returns whether this process was
        executing it."""
        control = self._active.get(run_id)
        if control is None or control.exclusive:
            # A batch-mode run is one paid request; there is nothing to save by stopping.
            return False
        control.stop_as = "stopped_early"
        control.draining.set()
        return True

    @staticmethod
    def _pause(control: _Control, refusal: budget.Refusal) -> None:
        """Drain the run because a budget refused a call, and record it as
        ``paused_budget`` (unless a sequential gate already decided it)."""
        if control.stop_as is None:
            control.stop_as = "paused_budget"
            then = (
                "raise it, or wait for the next month," if refusal.scope == "month" else "raise it"
            )
            control.stop_error = f"paused: {refusal.message()}; {then} and resume the run"
        control.draining.set()

    async def execute(self, run_id: str) -> ExecutionReport:
        """Execute ``run_id`` until it completes, is cancelled or drained."""
        return await self.execute_watched(run_id, None)

    async def execute_watched(
        self,
        run_id: str,
        on_written: Callable[[list[CaseResult]], None] | None,
        on_result: Callable[[CaseResult], None] | None = None,
    ) -> ExecutionReport:
        """``execute``, calling ``on_written`` on the event loop after each write
        with the results this process saved, in the order written. A sequential
        gate reads them to decide when to call ``request_stop_early``.

        ``on_result`` is called with each result as soon as a worker finishes it,
        before the worker starts another case; a cost limit reads it, since a
        stop requested there is seen before anything more is started."""
        # The lease lets its owner re-claim a run, which is how a process resumes
        # its own failed run; this set stops it from executing one run twice at once.
        if run_id in self._active:
            raise ConflictError(f"run {run_id} is already executing in this process")
        control = _Control(asyncio.current_task(), on_written=on_written, on_result=on_result)
        self._active[run_id] = control
        try:
            # A run's own writes are not audited: creating or resuming it was.
            with audit.suspended():
                return await self._execute(run_id, control)
        finally:
            del self._active[run_id]

    async def _execute(self, run_id: str, control: _Control) -> ExecutionReport:
        with log_context(run_id=run_id):
            run, exclusive = await asyncio.to_thread(self._start, run_id)
            control.exclusive = exclusive
            if run.status == "completed":
                return ExecutionReport(run_id, "completed", 0, 0, 0, 0)
            if run.status in STOPPED:
                final = await asyncio.to_thread(self._finish, run_id, "cancelled", "", exclusive)
                return ExecutionReport(run_id, final, 0, 0, 0, 0)
            if run.status == "stopped_early":
                # Decided by a sequential gate; the cases it skipped stay unrun.
                return ExecutionReport(run_id, run.status, 0, 0, 0, 0)
            metrics.RUNS_ACTIVE.inc()
            status = "failed"
            try:
                report = await self._execute_claimed(run, exclusive, control)
                status = report.status
                if status != "completed":
                    stop_as = control.stop_as or "interrupted"
                    status = await asyncio.to_thread(
                        self._finish, run_id, stop_as, control.stop_error, exclusive
                    )
                    report = replace(report, status=status)
            except LeaseLostError:
                status = "lease_lost"
                log.warning("lease lost; another process now owns the run")
                raise
            except (asyncio.CancelledError, KeyboardInterrupt):
                status = "interrupted"
                await asyncio.shield(
                    asyncio.to_thread(self._finish, run_id, "interrupted", "", exclusive)
                )
                if not control.cancelled:
                    raise
                # Cancelled on request: that is an outcome, not an interruption.
                if control.task is not None:
                    control.task.uncancel()
                status = "cancelled"
                log.info("run cancelled")
                return ExecutionReport(run_id, "cancelled", 0, 0, 0, 0)
            except Exception as exc:
                message = clean_error(f"{type(exc).__name__}: {exc}")
                await asyncio.to_thread(self._finish, run_id, "failed", message, exclusive)
                log.exception("run failed")
                raise
            finally:
                metrics.RUNS_ACTIVE.dec()
                metrics.RUNS_FINISHED.labels(status).inc()
            log.info("run stopped", extra=asdict(report))
            return report

    async def _execute_claimed(
        self, run: Run, exclusive: bool, control: _Control
    ) -> ExecutionReport:
        ctx, done = await self._prepare(run)
        concurrency = ctx.config.options.concurrency

        def pause(refusal: budget.Refusal) -> None:
            self._pause(control, refusal)

        results: asyncio.Queue[CaseResult | None] = asyncio.Queue(maxsize=WRITE_BATCH * 4)
        work: _WorkQueue = asyncio.Queue()
        unsaved: list[CaseResult] = []
        try:
            async with asyncio.TaskGroup() as group:
                writer = group.create_task(
                    self._writer(ctx, results, unsaved, on_written=control.on_written)
                )
                heartbeat = group.create_task(self._heartbeat(run.id, exclusive))
                feeder = group.create_task(
                    self._feed(
                        ctx, run, exclusive, work, results, stop=control.draining, on_refused=pause
                    )
                )
                await asyncio.gather(
                    *(
                        group.create_task(
                            self._worker(
                                ctx,
                                work,
                                results,
                                draining=control.draining,
                                on_result=control.on_result,
                                on_refused=pause,
                            )
                        )
                        for _ in range(concurrency)
                    )
                )
                await feeder
                if ctx.unstarted:
                    # Taken off the queue after the drain began, and not started.
                    await asyncio.to_thread(self._release_cases, run.id, ctx.unstarted)
                await results.put(None)
                await writer
                heartbeat.cancel()
        except ExceptionGroup as group:
            # Report the first real failure (often the only one), not the TaskGroup wrapper.
            raise group.exceptions[0] from None
        except asyncio.CancelledError:
            await self._save_unwritten(run.id, results, unsaved)
            raise
        finally:
            await ctx.target.aclose()
        status = await asyncio.to_thread(self._complete, run.id, exclusive)
        if status != "completed" and not control.draining.is_set():
            raise EvalkitError(f"run {run.id} still has unfinished cases")
        counts = ctx.counts
        return ExecutionReport(
            run.id,
            "completed" if status == "completed" else "interrupted",
            counts["executed"],
            counts["cached"],
            counts["errors"],
            len(done),
            counts["batched"],
            counts["refused"],
        )

    async def _worker(
        self,
        ctx: _Context,
        work: _WorkQueue,
        results: asyncio.Queue[CaseResult | None],
        *,
        draining: asyncio.Event,
        on_result: Callable[[CaseResult], None] | None = None,
        on_refused: Callable[[budget.Refusal], None] | None = None,
    ) -> None:
        counts = ctx.counts
        while True:
            item = await work.get()
            if work.qsize() <= ctx.low_water:
                ctx.drained.set()
            if item is None:
                return
            case, sample, fence = item
            if draining.is_set():
                # A drain starts nothing new, even a case already off the queue.
                ctx.unstarted.append((case.id, sample))
                continue
            key = ctx.keys[case.id, sample]
            hit = ctx.hits.get(key)
            spend = budget.track_case()
            with sampling(sample):
                if hit is not None:
                    result = await self._from_cache(case, hit, ctx.scorers)
                else:
                    result = await self._run_case(ctx, case, key)
            if spend.refusal is not None:
                # A call this case needed was refused before it was sent: its
                # result would be an artefact of the budget, so it is not written.
                # The case goes back with the unstarted ones, keeping any answer
                # already paid for in the response cache for the resume.
                if result.cache_entry is not None:
                    await asyncio.to_thread(self._keep_cache, [result.cache_entry])
                ctx.unstarted.append((case.id, sample))
                if on_refused is not None:
                    on_refused(spend.refusal)
                continue
            counts["cached" if hit is not None else "executed"] += 1
            result.sample = sample
            result.fence = fence
            counts["errors"] += result.status == "error"
            _record(result, "cache" if result.cached else "target", ctx.target.provider)
            if on_result is not None:
                on_result(result)
            await results.put(result)

    async def _feed(
        self,
        ctx: _Context,
        run: Run,
        exclusive: bool,
        work: _WorkQueue,
        results: asyncio.Queue[CaseResult | None],
        *,
        stop: asyncio.Event,
        on_refused: Callable[[budget.Refusal], None] | None = None,
    ) -> None:
        """Claim cases and queue them for the workers until none is left, or until
        ``stop`` is set (drain), when the cases no worker has started go back."""
        if exclusive:
            # One process holds the run, so it takes every case in one claim.
            claims = await asyncio.to_thread(self._claim_cases, run.id, len(ctx.pending) + 1)
            fences = {c.unit: c.fence for c in claims}
            uncached = [c.unit for c in claims if ctx.keys[c.unit] not in ctx.hits]
            handled, failed = await self._run_batch(
                ctx, run.batch_id, uncached, fences=fences, results=results, on_refused=on_refused
            )
            ctx.counts["batched"] = len(handled) - failed
            ctx.counts["errors"] += failed
            for c in claims:
                if c.unit not in handled:
                    work.put_nowait((ctx.pending[c.unit], c.sample, c.fence))
        else:
            size = claim_size(ctx.config.options.concurrency)
            while not stop.is_set():
                claims = await asyncio.to_thread(self._claim_cases, run.id, size)
                for c in claims:
                    work.put_nowait((ctx.pending[c.unit], c.sample, c.fence))
                if claims:
                    # Claim again once the queue is half drained: the next claim's
                    # round trip overlaps the rest, and a process never holds
                    # much more than one claim's worth of queued cases.
                    ctx.drained.clear()
                    if work.qsize() > ctx.low_water:
                        await wait_for_any(ctx.drained, stop)
                    continue
                ctx.written.clear()
                left = await asyncio.to_thread(self._outstanding, run.id)
                if left.total:
                    await wait_for_any(None, stop, self._recheck_after(left))
                elif left.mine:
                    # Only this process's own cases are unfinished. Keep claiming
                    # until they are written: if one was taken over by a process
                    # that then died, it comes back here once that lease expires.
                    await wait_for_any(ctx.written, stop, self.heartbeat_seconds)
                else:
                    break
            if stop.is_set():
                unstarted = []
                while not work.empty():
                    item = work.get_nowait()
                    if item is not None:
                        unstarted.append((item[0].id, item[1]))
                await asyncio.to_thread(self._release_cases, run.id, unstarted)
                log.info("draining", extra={"returned": len(unstarted)})
        for _ in range(ctx.config.options.concurrency):
            work.put_nowait(None)

    async def _prepare(self, run: Run) -> tuple[_Context, set[Unit]]:
        config = StoredRun.from_row(run)
        cases, done = await asyncio.to_thread(self._load_cases, run, config)
        pending = {
            (c.id, sample): c
            for sample in range(config.options.samples)
            for c in cases
            if (c.id, sample) not in done
        }
        # Every model call the run makes, its target's and its judges', is
        # reserved on the cost ledger first.
        providers = budget.BudgetedRegistry(
            self.providers, await asyncio.to_thread(self._account, run.id, config.options)
        )
        scorers = build_scorers(
            config.scorers, allow_import_paths=self.allow_import_paths, providers=providers
        )
        _check_judges(run, scorers)
        if config.options.use_cache:
            for scorer in scorers:
                if isinstance(scorer, LLMJudge):
                    scorer.cache = cache.VerdictStore(self.sessions)
                if isinstance(scorer, SemanticSimilarity):
                    scorer.embedder.store = EmbeddingStore(self.sessions)
        for scorer in scorers:
            if isinstance(scorer, LLMJudge):
                scorer.limiter = self._limiter(f"{scorer.provider}:judge", RateLimit())
            if isinstance(scorer, SemanticSimilarity):
                scorer.embedder.limiter = self._limiter(f"{scorer.provider}:embed", RateLimit())
            if isinstance(scorer, TrajectoryJudge):
                # Tool arguments and results are not redacted in the trajectory;
                # the judge's prompt is, before it leaves the process.
                scorer.redactor = self.redactor
        target_spec = config.target
        if (
            isinstance(target_spec, PromptTargetSpec) and target_spec.provider != ANTHROPIC
        ) or isinstance(target_spec, ConversationTargetSpec | AgentTargetSpec):
            # The same check as for judges: a provider whose base URL moved since the
            # run was recorded would answer under the old identity. HTTP targets are
            # not checked: workers may tag their calls with their own headers.
            current = identity(target_spec, self.settings.http_endpoints, self.providers.configs)
            if current != run.target_hash:
                raise PreconditionError(
                    f"provider {target_spec.provider}'s configuration changed since the run "
                    "was created; start a new run"
                )
        target = self._build_target(config, providers)
        _check_prices(run, target, scorers)
        options = config.options
        limit = options.rate_limit
        if isinstance(target, ConversationTarget):
            # Each turn waits on its own provider's limiter; dialogues are not paced.
            limit = RateLimit()
            simulator = target.simulator.provider
            target.attach(
                store=cache.TurnStore(self.sessions) if options.use_cache else None,
                redactor=self.redactor,
                assistant_limiter=self._limiter(target.assistant.name, options.rate_limit),
                simulator_limiter=(
                    None
                    if simulator is None
                    else self._limiter(f"{simulator}:simuser", RateLimit())
                ),
                max_retry_after=options.retry.max_retry_after,
            )
        if isinstance(target, AgentTarget):
            # Each model call waits on its provider's limiter; cases are not paced.
            limit = RateLimit()
            target.attach(
                store=cache.TurnStore(self.sessions) if options.use_cache else None,
                redactor=self.redactor,
                limiter=self._limiter(target.client.name, options.rate_limit),
                max_retry_after=options.retry.max_retry_after,
            )
        if isinstance(target, HttpAgentTarget):
            # Each request waits on the endpoint's limiter; sessions are not paced.
            limit = RateLimit()
            simulator = target.simulator.provider if target.simulator is not None else None
            target.attach(
                store=cache.TurnStore(self.sessions) if options.use_cache else None,
                redactor=self.redactor,
                limiter=self._limiter(target.provider, options.rate_limit),
                simulator_limiter=(
                    None
                    if simulator is None
                    else self._limiter(f"{simulator}:simuser", RateLimit())
                ),
                max_retry_after=options.retry.max_retry_after,
            )
        if isinstance(target, RetrievalTarget):
            # Only requests the retrieval cache cannot answer wait on the endpoint's limiter.
            limit = RateLimit()
            target.attach(
                store=cache.TurnStore(self.sessions) if options.use_cache else None,
                redactor=self.redactor,
                limiter=self._limiter(target.provider, options.rate_limit),
                max_retry_after=options.retry.max_retry_after,
            )
        if isinstance(target, PipelineTarget):
            # Each stage waits on its own limiter, and only when the cache cannot
            # answer it; cases are not paced.
            limit = RateLimit()
            target.attach(
                store=cache.TurnStore(self.sessions) if options.use_cache else None,
                redactor=self.redactor,
                retrieval_limiter=self._limiter(target.retriever.provider, options.rate_limit),
                generation_limiter=self._limiter(target.client.name, options.rate_limit),
                max_retry_after=options.retry.max_retry_after,
            )
        fingerprint = self.settings.redaction.fingerprint()
        keys = {
            (c.id, sample): cache.cache_key(run.target_hash, c.input, fingerprint, sample)
            for (_, sample), c in pending.items()
        }
        hits: dict[str, Any] = {}
        if config.options.use_cache and target.caches_cases and pending:
            hits = await asyncio.to_thread(self._cache_lookup, list(keys.values()))
        log.info(
            "run started",
            extra={"cases": len(cases), "already_done": len(done), "cache_hits": len(hits)},
        )
        ctx = _Context(
            run_id=run.id,
            target_hash=run.target_hash,
            config=config,
            target=target,
            scorers=scorers,
            limiter=self._limiter(target.provider, limit),
            rng=random.Random(run.seed),  # noqa: S311 - retry jitter
            pending=pending,
            keys=keys,
            hits=hits,
            low_water=claim_size(config.options.concurrency) // 2,
            account=providers.account,
        )
        return ctx, done

    def _limiter(self, provider: str, limit: RateLimit) -> RateLimiter:
        if self.shared_limits:
            return PgRateLimiter(self.sessions, provider, limit, self.clock)
        return Limiters({provider: limit}, self.clock).get(provider)

    async def _save_unwritten(
        self, run_id: str, queue: asyncio.Queue[CaseResult | None], unsaved: list[CaseResult]
    ) -> None:
        """On interrupt (Ctrl-C, shutdown), save results that are finished but not yet
        written, so a resume does not pay for those cases again."""
        while not queue.empty():
            item = queue.get_nowait()
            if item is not None:
                unsaved.append(item)
        if unsaved:
            await asyncio.shield(asyncio.to_thread(self._write, run_id, list(unsaved)))

    async def _run_batch(
        self,
        ctx: _Context,
        batch_id: str | None,
        units: list[Unit],
        *,
        fences: dict[Unit, int],
        results: asyncio.Queue[CaseResult | None],
        on_refused: Callable[[budget.Refusal], None] | None = None,
    ) -> tuple[set[Unit], int]:
        """Send ``units`` (cases, each with a sample index) through the Message
        Batches API.

        Returns the units that need no online call (answered, or failed before
        submission) and how many of those failed.

        The batch id is saved on the run as soon as the batch exists, so a resumed
        run polls the same batch instead of paying for a second one. Entries that
        errored, expired or were cancelled are left to the online workers.
        """
        target = ctx.target
        client = budget.unwrap(target.client) if isinstance(target, PromptTarget) else None
        if not (isinstance(target, PromptTarget) and isinstance(client, ClaudeClient)):
            raise InvalidInputError("batch mode is only available for Claude prompt targets")
        spec = target.spec
        handled: set[Unit] = set()
        failed = 0
        by_custom_id = {batch_custom_id(*unit): unit for unit in units}

        async def retried(call: Callable[[], Any]) -> Any:
            return await call_with_retries(
                call, limiter=ctx.limiter, policy=ctx.config.options.retry, stats=RetryStats()
            )

        # The batch's bound, charged in full once it is submitted and refunded
        # down to what its answers cost once they are read, by this process.
        charged: tuple[str, int] | None = None
        if batch_id is None:
            requests, bound, failed = await self._batch_requests(
                ctx, target, client, by_custom_id, handled=handled, fences=fences, results=results
            )
            if not requests:
                return handled, failed
            submitted = await self._submit_batch(
                ctx, client, requests, bound=bound, retried=retried, on_refused=on_refused
            )
            if submitted is None:
                return handled, failed  # refused by a budget: nothing was sent
            batch, charged = submitted
            batch_id = str(batch.id)
            await asyncio.to_thread(self._set_batch_id, ctx.run_id, batch_id)
            log.info("batch submitted", extra={"batch_id": batch_id, "requests": len(requests)})
        while True:
            batch = await retried(lambda: client.get_batch(batch_id))
            if batch.processing_status == "ended":
                break
            await self.clock.sleep(ctx.config.options.batch_poll_seconds)
        entries = await retried(lambda: client.batch_results(batch_id))
        answered_micros = 0
        for entry in entries:
            answered = by_custom_id.get(entry.custom_id)
            if answered is None or answered in handled or entry.result.type != "succeeded":
                continue
            completion = client.completion_from_message(
                entry.result.message, requested_model=spec.model, batch=True
            )
            generation = Generation(completion.text, completion.stop_reason, completion.usage)
            with sampling(answered[1]):
                result = await self._finish_case(
                    ctx,
                    ctx.pending[answered],
                    ctx.keys[answered],
                    generation,
                    latency_ms=0.0,
                    attempts=1,
                )
            result.sample = answered[1]
            result.fence = fences[answered]
            _record(result, "batch", target.provider)
            await results.put(result)
            handled.add(answered)
            answered_micros += budget.to_micros(completion.usage.cost_usd)
        if charged is not None and ctx.account is not None:
            month, bound = charged
            await ctx.account.settle(month, 0, answered_micros - bound)
        log.info("batch results saved", extra={"batch_id": batch_id, "answered": len(handled)})
        return handled, failed

    async def _submit_batch(
        self,
        ctx: _Context,
        client: ClaudeClient,
        requests: list[dict[str, Any]],
        *,
        bound: int | None,
        retried: Callable[[Callable[[], Any]], Any],
        on_refused: Callable[[budget.Refusal], None] | None,
    ) -> tuple[Any, tuple[str, int] | None] | None:
        """Submit a batch after reserving its bound, and charge the whole bound.
        Returns the batch and the (month, micro-dollars) charged, or None when a
        budget refused it, after pausing the run."""
        account = ctx.account
        if account is None:
            return await retried(lambda: client.create_batch(requests)), None
        try:
            held = await account.reserve(bound, client.name)
        except budget.BudgetRefusedError as exc:
            if on_refused is not None:
                on_refused(exc.refusal)
            return None
        batch: Any = await account.paid_whole(
            held, lambda: retried(lambda: client.create_batch(requests))
        )
        return batch, (held.month, held.micros)

    async def _batch_requests(
        self,
        ctx: _Context,
        target: PromptTarget,
        client: ClaudeClient,
        by_custom_id: dict[str, Unit],
        *,
        handled: set[Unit],
        fences: dict[Unit, int],
        results: asyncio.Queue[CaseResult | None],
    ) -> tuple[list[dict[str, Any]], int | None, int]:
        """The batch's requests, the most they can cost in micro-dollars, and
        how many cases failed before submission (their results are queued and
        their units added to ``handled``)."""
        spec = target.spec
        requests: list[dict[str, Any]] = []
        bound: int | None = 0
        failed = 0
        for custom_id, unit in by_custom_id.items():
            case = ctx.pending[unit]
            try:
                prompt = target.prompt_for(case)
            except InvalidInputError as exc:
                failure = self._error(case, exc.message, RetryStats(), time.perf_counter())
                failure.sample = unit[1]
                failure.fence = fences[unit]
                await results.put(failure)
                handled.add(unit)
                failed += 1
                continue
            params = client.request_params(
                model=spec.model,
                prompt=prompt,
                system=spec.system,
                max_tokens=spec.max_tokens,
                effort=spec.effort,
            )
            requests.append({"custom_id": custom_id, "params": params})
            one = budget.call_bound(client.prices, spec.model, prompt, spec.system, spec.max_tokens)
            bound = None if bound is None or one is None else bound + one
        return requests, bound, failed

    def _build_target(self, config: StoredRun, providers: ProviderRegistry) -> Target:
        if self._target_factory is not None:
            return self._target_factory(config.target)
        return build_target(
            config.target, endpoints=self.settings.http_endpoints, providers=providers
        )

    def _account(self, run_id: str, options: RunOptions) -> budget.RunAccount:
        """The run's side of the cost ledger, held to the lower of the project's
        per-run limit and the run's own (read now: a change applies on resume)."""
        with self.sessions() as session:
            limit = budget.run_limit(budget.get_limits(session), options.budget_usd)
        return budget.RunAccount(budget.Ledger(self.sessions), run_id, limit)

    async def _run_case(self, ctx: _Context, case: Case, key: str) -> CaseResult:
        stats = RetryStats()
        start = time.perf_counter()
        options = ctx.config.options
        try:
            async with asyncio.timeout(options.case_timeout_seconds):
                generation: Generation = await call_with_retries(
                    lambda: ctx.target.generate(case),
                    limiter=ctx.limiter,
                    policy=options.retry,
                    stats=stats,
                    rng=ctx.rng,
                )
        except TargetError as exc:
            return self._error(case, exc.message, stats, start)
        except InvalidInputError as exc:
            return self._error(case, exc.message, stats, start)
        except TimeoutError:
            limit = options.case_timeout_seconds
            return self._error(case, f"case took longer than {limit:g} s", stats, start)
        latency = (time.perf_counter() - start) * 1000
        return await self._finish_case(
            ctx, case, key, generation, latency_ms=latency, attempts=stats.attempts
        )

    async def _finish_case(
        self,
        ctx: _Context,
        case: Case,
        key: str,
        generation: Generation,
        *,
        latency_ms: float,
        attempts: int,
    ) -> CaseResult:
        redacted = self.redactor.redact(generation.text)
        result = CaseResult(
            case_id=case.id,
            status="ok",
            output=redacted.text,
            stop_reason=generation.stop_reason,
            latency_ms=latency_ms,
            attempts=attempts,
            turns=generation.turns,
            steps=generation.steps,
            stages=generation.stages,
            **_usage_fields(generation.usage),
        )
        if generation.turns:
            # Served from the cache when no turn was paid for in this run.
            result.cached = all(t.cached for t in generation.turns)
        elif generation.steps:
            result.cached = all(s.cached for s in generation.steps if s.kind == "model")
        else:
            result.cached = generation.cached
        if redacted.failed:
            # Keep the placeholder out of the cache so a rerun gets a fresh output.
            log.warning("redaction timed out; output replaced", extra={"case_id": case.id})
        elif ctx.target.caches_cases:  # conversations and agents cached each step as they went
            result.cache_entry = {
                "key": key,
                "target_hash": ctx.target_hash,
                "output": redacted.text,
                "stop_reason": generation.stop_reason,
                "usage": asdict(generation.usage),
            }
        if isinstance(ctx.target, PipelineTarget):
            view, ranking = ctx.target.scoring_view(case, result.stages)
            await self._score(view, result, ctx.scorers, ranking=ranking)
        else:
            await self._score(case, result, ctx.scorers)
        return result

    def _error(self, case: Case, message: str, stats: RetryStats, start: float) -> CaseResult:
        log.info("case failed", extra={"case_id": case.id, "attempts": stats.attempts})
        return CaseResult(
            case_id=case.id,
            status="error",
            attempts=stats.attempts,
            latency_ms=(time.perf_counter() - start) * 1000,
            error=clean_error(message),
        )

    async def _from_cache(self, case: Case, hit: Any, scorers: Sequence[Scorer]) -> CaseResult:
        # A cache hit costs nothing in this run; the original cost stays in the cache row.
        result = CaseResult(
            case_id=case.id,
            status="ok",
            output=hit.output,
            stop_reason=hit.stop_reason,
            cached=True,
        )
        await self._score(case, result, scorers)
        return result

    async def _score(
        self,
        case: Case,
        result: CaseResult,
        scorers: Sequence[Scorer],
        *,
        ranking: str | None = None,
    ) -> None:
        """Score ``result`` with every scorer. ``ranking`` is a pipeline's
        retrieval stage, which scorers that grade a ranking read instead of the
        output."""
        output = result.output or ""
        for scorer in scorers:
            try:
                if ranking is not None and scorer.reads_ranking:
                    outcome = await scorer.score(case, ranking)
                else:
                    outcome = await scorer.score_steps(case, output, result.steps)
            except Exception as exc:  # a plugin bug must not take the run down
                log.warning(
                    "scorer raised",
                    extra={"case_id": case.id, "scorer": scorer.name},
                    exc_info=True,
                )
                outcome = ScoreResult.unscorable(clean_error(f"scorer failed: {exc}"))
            value = outcome.value
            detail = outcome.detail
            if value is not None and not (math.isfinite(value) and 0.0 <= value <= 1.0):
                detail = f"scorer returned {value!r}, outside [0, 1]"
                value = None
            result.scores[scorer.name] = {"value": value, "detail": clean_error(detail)}
            result.judge_input_tokens += outcome.input_tokens
            result.judge_output_tokens += outcome.output_tokens
            result.judge_cost_usd += outcome.cost_usd

    async def _writer(
        self,
        ctx: _Context,
        queue: asyncio.Queue[CaseResult | None],
        batch: list[CaseResult],
        *,
        on_written: Callable[[list[CaseResult]], None] | None = None,
    ) -> None:
        """Write results in batches. ``batch`` is shared so an interrupted run can
        save what the writer had collected but not yet written."""
        finished = False
        while not finished:
            item = await queue.get()
            if item is None:
                finished = True
            else:
                batch.append(item)
                deadline = time.monotonic() + WRITE_LINGER_SECONDS
                while len(batch) < WRITE_BATCH:
                    try:
                        nxt = await asyncio.wait_for(
                            queue.get(), max(0.0, deadline - time.monotonic())
                        )
                    except TimeoutError:
                        break
                    if nxt is None:
                        finished = True
                        break
                    batch.append(nxt)
            if batch:
                # A cancel cannot stop a write already in its thread, so wait for
                # it to land before passing the cancel on: otherwise ``batch``
                # still holds what it saved, and the interrupt path
                # (``_save_unwritten``) writes it a second time, where every
                # case is refused as taken over.
                saved: list[CaseResult] = []
                write = asyncio.ensure_future(
                    asyncio.to_thread(self._write, ctx.run_id, list(batch))
                    if on_written is None
                    else asyncio.to_thread(self._write_saved, ctx.run_id, list(batch), saved)
                )
                try:
                    refused = await asyncio.shield(write)
                except asyncio.CancelledError:
                    await asyncio.wait([write])
                    if not write.cancelled() and write.exception() is None:
                        ctx.counts["refused"] += write.result()
                        batch.clear()
                    raise
                ctx.counts["refused"] += refused
                batch.clear()
                ctx.written.set()
                if on_written is not None and saved:
                    on_written(saved)

    async def _heartbeat(self, run_id: str, exclusive: bool) -> None:
        while True:
            await asyncio.sleep(self.heartbeat_seconds)
            renewed, status = await asyncio.to_thread(self._renew, run_id, exclusive)
            if status in STOPPED:
                # Cancelled from elsewhere (the API, another host): this is how a
                # process without a NOTIFY listener finds out.
                self.request_cancel(run_id)
                return
            if not renewed:
                raise LeaseLostError(f"run {run_id} is now owned by another process")

    def _start(self, run_id: str) -> tuple[Run, bool]:
        """Join the run, or claim it outright in batch mode. Returns the run and
        whether this process holds it exclusively."""
        with self.sessions() as session:
            run = session.get(Run, run_id)
            if run is None:
                raise NotFoundError(f"run {run_id} not found")
            exclusive = run.options.get("mode") == "batch"
        return (self._claim(run_id) if exclusive else self._join(run_id)), exclusive

    def _join(self, run_id: str) -> Run:
        now = utcnow()
        with self.sessions() as session:
            session.execute(
                update(Run)
                .where(Run.id == run_id, Run.status.in_(RESUMABLE))
                .values(status="running", error="", started_at=func.coalesce(Run.started_at, now))
                .execution_options(synchronize_session=False)
            )
            session.commit()
            return session.get_one(Run, run_id)

    def _claim(self, run_id: str) -> Run:
        now = utcnow()
        with self.sessions() as session:
            claimed = session.execute(
                update(Run)
                .where(
                    Run.id == run_id,
                    Run.status.in_(RESUMABLE),
                    or_(
                        Run.lease_owner.is_(None),
                        Run.lease_owner == self.owner,
                        Run.lease_expires_at < now,
                    ),
                )
                .values(
                    lease_owner=self.owner,
                    lease_expires_at=now + self.lease_ttl,
                    status="running",
                    error="",
                )
                .execution_options(synchronize_session=False)
            )
            session.commit()
            run = session.get_one(Run, run_id)
            if claimed.rowcount == 0 and run.status != "completed":  # type: ignore[attr-defined]
                raise ConflictError(f"run {run_id} is being executed by another process")
            if run.started_at is None:
                run.started_at = now
                session.commit()
            return run

    def _claim_cases(self, run_id: str, limit: int) -> list[leases.Claim]:
        with self._write_turn, self.sessions() as session:
            claims = leases.claim(
                session, run_id, self.owner, limit, ttl=self.lease_ttl, now=utcnow()
            )
            session.commit()
            return claims

    def _release_cases(self, run_id: str, units: list[Unit]) -> None:
        with self._write_turn, self.sessions() as session:
            leases.release(session, run_id, self.owner, units)
            session.commit()

    def _outstanding(self, run_id: str) -> leases.Outstanding:
        with self.sessions() as session:
            return leases.outstanding(session, run_id, self.owner)

    def _recheck_after(self, left: leases.Outstanding) -> float:
        """Nothing was claimable but other processes' cases are unfinished: how
        long to wait before trying again."""
        if left.unowned or left.next_expiry is None:
            return RECHECK_SECONDS
        # Another worker holds cases: look again when the first lease could have
        # expired (its holder died), or after one heartbeat if it keeps renewing.
        until = (as_utc(left.next_expiry) - utcnow()).total_seconds()
        return min(max(until, RECHECK_SECONDS), self.heartbeat_seconds)

    def _set_batch_id(self, run_id: str, batch_id: str) -> None:
        with self.sessions() as session:
            session.execute(
                update(Run)
                .where(Run.id == run_id)
                .values(batch_id=batch_id)
                .execution_options(synchronize_session=False)
            )
            session.commit()

    def _renew(self, run_id: str, exclusive: bool) -> tuple[bool, str]:
        """Extend this process's leases; returns whether it still holds the run
        and the run's status, so a cancellation is noticed within one heartbeat."""
        now = utcnow()
        with self.sessions() as session:
            leases.renew(session, run_id, self.owner, ttl=self.lease_ttl, now=now)
            renewed = True
            if exclusive:
                result = session.execute(
                    update(Run)
                    .where(Run.id == run_id, Run.lease_owner == self.owner)
                    .values(lease_expires_at=now + self.lease_ttl)
                    .execution_options(synchronize_session=False)
                )
                renewed = bool(result.rowcount)  # type: ignore[attr-defined]
            session.commit()
            status = session.scalars(select(Run.status).where(Run.id == run_id)).one()
            return renewed, status

    def _complete(self, run_id: str, exclusive: bool = False) -> str:
        """Mark the run completed if no case is left unfinished, and return its
        status. The condition and the update are one statement, so when several
        processes finish together exactly one of them completes the run."""
        with self.sessions() as session:
            unfinished = exists().where(CaseLease.run_id == run_id, CaseLease.done == false())
            completed = session.execute(
                update(Run)
                .where(
                    Run.id == run_id,
                    Run.status.not_in(runqueue.FINAL),
                    self._holds_run(exclusive),
                    ~unfinished,
                )
                .values(
                    status="completed",
                    error="",
                    finished_at=utcnow(),
                    lease_owner=None,
                    lease_expires_at=None,
                )
                .execution_options(synchronize_session=False)
            )
            session.commit()
            if completed.rowcount:  # type: ignore[attr-defined]
                # This process completed the run: write its score arrays now, so the
                # first summary or comparison does not have to. A failure here is
                # not the run's failure; the next reader compacts it instead.
                try:
                    aggregates.compact(session, session.get_one(Run, run_id))
                except Exception:
                    session.rollback()
                    log.exception("compacting run scores failed", extra={"run_id": run_id})
            return session.scalars(select(Run.status).where(Run.id == run_id)).one()

    def _holds_run(self, exclusive: bool) -> ColumnElement[bool]:
        # Only a batch-mode run has a run-level lease. An online run ignores the
        # column, so a lease left by a process from before case leases cannot
        # keep the run from finishing.
        return Run.lease_owner == self.owner if exclusive else true()

    def _finish(self, run_id: str, status: str, error: str, exclusive: bool = False) -> str:
        """Stop this process's part in the run: give its unfinished cases back and,
        unless another process is still working on the run, record ``status`` (or
        ``cancelled``, if the run was being cancelled). Returns the run's status."""
        now = utcnow()
        with self.sessions() as session:
            leases.release(session, run_id, self.owner)
            others_working = exists().where(
                CaseLease.run_id == run_id,
                CaseLease.done == false(),
                CaseLease.owner.is_not(None),
                CaseLease.expires_at >= now,
            )
            cancelling = Run.status.in_(STOPPED)
            session.execute(
                update(Run)
                .where(
                    Run.id == run_id,
                    Run.status.not_in(runqueue.FINAL),
                    self._holds_run(exclusive),
                    ~others_working,
                )
                .values(
                    status=case((cancelling, "cancelled"), else_=status),
                    error=case((cancelling, ""), else_=error),
                    finished_at=case(
                        (cancelling, now),
                        else_=now if status in runqueue.FINAL else Run.finished_at,
                    ),
                    lease_owner=None,
                    lease_expires_at=None,
                )
                .execution_options(synchronize_session=False)
            )
            session.commit()
            return session.scalars(select(Run.status).where(Run.id == run_id)).one()

    def _load_cases(self, run: Run, config: StoredRun) -> tuple[list[Case], set[Unit]]:
        with self.sessions() as session:
            dataset = session.get_one(Dataset, run.dataset_id)
            cases = load_cases(
                session, dataset, config.filter.split, config.filter.tags, config.filter.cases
            )
            done: set[Unit] = {
                (row.case_id, row.sample)
                for row in session.execute(
                    select(Result.case_id, Result.sample).where(Result.run_id == run.id)
                )
            }
            samples = range(config.options.samples)
            todo = [c.id for c in cases if any((c.id, s) not in done for s in samples)]
            if config.options.order == "random":
                # Leases are claimed by position, so this is the execution order.
                todo = random_order(todo, run.seed)
            # Every case's first sample before any case's second, so a run stopped
            # part of the way has covered as many distinct cases as it could.
            units = [(case_id, s) for s in samples for case_id in todo if (case_id, s) not in done]
            if leases.seed(session, run.id, units):
                session.commit()
            return cases, done

    def _cache_lookup(self, keys: list[str]) -> dict[str, Any]:
        with self.sessions() as session:
            hits = cache.lookup(session, keys, self.blobs)
            session.commit()
            return dict(hits)

    def _write(self, run_id: str, batch: list[CaseResult]) -> int:
        """Save results whose lease this process still holds, in the transaction
        that marks those leases done and adds them to the run's aggregates. Returns
        how many were refused because the case had been taken over by another
        process."""
        return self._write_saved(run_id, batch, None)

    def _write_saved(
        self, run_id: str, batch: list[CaseResult], into: list[CaseResult] | None
    ) -> int:
        """``_write``, appending the results it saved to ``into``."""
        names = self._metric_names(run_id)
        entries = cache.offload(
            (r.cache_entry for r in batch if r.cache_entry is not None),
            self.blobs,
            self.settings.blob_min_bytes,
            project=self._project(),
        )
        with self._write_turn, self.sessions() as session:
            try:
                accepted = leases.finish(
                    session, run_id, self.owner, [(*r.unit, r.fence) for r in batch]
                )
                saved = [r for r in batch if r.unit in accepted]
                session.add_all(Result(**r.row(run_id)) for r in saved)
                session.add_all(ResultTurn(**t) for r in saved for t in r.turn_rows(run_id))
                session.add_all(ResultStep(**t) for r in saved for t in r.step_rows(run_id))
                session.add_all(ResultStage(**t) for r in saved for t in r.stage_rows(run_id))
                aggregates.add(session, run_id, self.owner, aggregates.fold(saved, names))
                cache.store(session, entries)
                session.commit()
            except IntegrityError:
                # A result for one of these cases already exists (written outside
                # the lease protocol). Save the rest one by one and keep stored rows.
                session.rollback()
                accepted = {r.unit for r in batch if self._write_one(session, run_id, names, r)}
                cache.store(session, entries)
                session.commit()
        refused = len(batch) - len(accepted)
        if refused:
            metrics.RESULTS_REFUSED.inc(refused)
            log.warning(
                "results refused: another process took the cases over", extra={"refused": refused}
            )
        if into is not None:
            into.extend(r for r in batch if r.unit in accepted)
        return refused

    def _keep_cache(self, cache_entries: list[dict[str, Any]]) -> None:
        """Store response cache entries without results (a case the budget stopped)."""
        entries = cache.offload(
            cache_entries, self.blobs, self.settings.blob_min_bytes, project=self._project()
        )
        with self._write_turn, self.sessions() as session:
            cache.store(session, entries)
            session.commit()

    def _project(self) -> str:
        """The project of the work in progress (a session opens no connection
        until it is used)."""
        with self.sessions() as session:
            return project_of(session)

    def _metric_names(self, run_id: str) -> list[str]:
        names = self._metrics.get(run_id)
        if names is None:
            with self.sessions() as session:
                names = aggregates.metric_names(session.get_one(Run, run_id))
            self._metrics[run_id] = names
        return names

    def _write_one(
        self, session: Session, run_id: str, names: list[str], result: CaseResult
    ) -> bool:
        claim = [(*result.unit, result.fence)]
        if not leases.finish(session, run_id, self.owner, claim):
            session.rollback()
            return False
        try:
            session.add(Result(**result.row(run_id)))
            session.add_all(ResultTurn(**t) for t in result.turn_rows(run_id))
            session.add_all(ResultStep(**t) for t in result.step_rows(run_id))
            session.add_all(ResultStage(**t) for t in result.stage_rows(run_id))
            session.flush()
            aggregates.add(session, run_id, self.owner, aggregates.fold([result], names))
            session.commit()
        except IntegrityError:
            session.rollback()
            # The case has a result either way, so its lease is finished.
            leases.finish(session, run_id, self.owner, claim)
            session.commit()
            log.warning(
                "duplicate result skipped",
                extra={"case_id": result.case_id, "sample": result.sample},
            )
            return False
        return True


async def wait_for_any(
    event: asyncio.Event | None, stop: asyncio.Event, within: float | None = None
) -> None:
    """Wait for ``event`` (or only the time limit, when it is None), ``stop`` or
    ``within`` seconds, whichever comes first."""
    waiters = [asyncio.ensure_future(stop.wait())]
    if event is not None:
        waiters.append(asyncio.ensure_future(event.wait()))
    try:
        await asyncio.wait(waiters, timeout=within, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for waiter in waiters:
            waiter.cancel()
        await asyncio.gather(*waiters, return_exceptions=True)


def _check_judges(run: Run, scorers: Sequence[Scorer]) -> None:
    """Refuse to execute a run with judges other than the ones it recorded: a
    worker whose provider config differs (another endpoint behind the same name)
    would otherwise grade part of the run with a different judge."""
    if run.judges is None:
        return  # created before judge identities were recorded
    for scorer in scorers:
        if not isinstance(scorer, Identified):
            continue
        changes = identity_changes(run.judges.get(scorer.name), scorer.identity())
        if changes:
            raise InvalidInputError(
                f"judge {scorer.name} here is not the judge the run recorded "
                f"({'; '.join(changes)}); check this process's provider configuration"
            )


def _check_prices(run: Run, target: Target, scorers: Sequence[Scorer]) -> None:
    """Refuse to execute a run at prices other than the ones it recorded: a
    worker with another price list would cost part of the run differently."""
    if run.prices is None:
        return  # created before prices were recorded
    uses = [(s.provider, s.client.prices, s.model) for s in scorers if isinstance(s, Identified)]
    if isinstance(target, PromptTarget):
        uses.append((target.provider, target.client.prices, target.spec.model))
    if isinstance(target, AgentTarget):
        uses.append((target.client.name, target.client.prices, target.spec.model))
    if isinstance(target, PipelineTarget):
        uses.append((target.client.name, target.client.prices, target.spec.generation.model))
    if isinstance(target, ConversationTarget):
        spec = target.spec
        uses.append((target.assistant.name, target.assistant.prices, spec.model))
    if isinstance(target, ConversationTarget | HttpAgentTarget):
        simulator = target.simulator
        if isinstance(simulator, ModelSimulator):
            uses.append((simulator.client.name, simulator.client.prices, simulator.spec.model))
    changes = price_changes(run.prices, price_record(uses))
    if changes:
        raise PreconditionError(
            f"this process prices the run's models differently from when it was created "
            f"({'; '.join(changes)}); run it with the same EVALKIT_PRICES_FILE and release"
        )


def _dialect(sessions: sessionmaker[Session]) -> str | None:
    bind = sessions.kw.get("bind")
    return None if bind is None else str(bind.dialect.name)


def _record(result: CaseResult, source: str, provider: str) -> None:
    metrics.CASES.labels(result.status, source).inc()
    if result.attempts:
        metrics.TARGET_ATTEMPTS.labels(provider).inc(result.attempts)
    metrics.TOKENS.labels("input").inc(result.input_tokens + result.judge_input_tokens)
    metrics.TOKENS.labels("output").inc(result.output_tokens + result.judge_output_tokens)
    metrics.TOKENS.labels("cache_read").inc(result.cache_read_tokens)
    metrics.TOKENS.labels("cache_write").inc(result.cache_write_tokens)
    metrics.COST.labels("target").inc(result.cost_usd)
    metrics.COST.labels("judge").inc(result.judge_cost_usd)


def _clip(value: str | None, limit: int) -> str | None:
    return value if value is None or len(value) <= limit else value[:limit]


def _usage_fields(usage: Usage) -> dict[str, Any]:
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cache_read_tokens": usage.cache_read_tokens,
        "cache_write_tokens": usage.cache_write_tokens,
        "cost_usd": usage.cost_usd,
    }
