"""Relational schema. Works on PostgreSQL and SQLite; JSON columns hold the
parts whose shape belongs to the application (case inputs, specs, scores)."""

from __future__ import annotations

from contextvars import ContextVar
from datetime import UTC, date, datetime
from typing import Any, ClassVar

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Double,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, declared_attr, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(UTC)


def as_utc(value: datetime) -> datetime:
    """SQLite returns naive datetimes; everything we store is UTC."""
    return value if value.tzinfo else value.replace(tzinfo=UTC)


class Base(DeclarativeBase):
    type_annotation_map = {  # noqa: RUF012
        dict[str, Any]: JSON,
        list[Any]: JSON,
        datetime: DateTime(timezone=True),
    }


# The project every row written before projects existed belongs to, and the one
# a single-team deployment keeps using (migration 0026).
DEFAULT_PROJECT = "default"

# The project the statement being executed writes into: set by the scoped
# session (``evalkit.db.scoped``) around each INSERT it executes, and read by
# the ``project_id`` column default.
_writing_project: ContextVar[str | None] = ContextVar("evalkit_writing_project", default=None)


class ProjectScopeError(RuntimeError):
    """A project-owned table was read or written without a project to scope it.
    Always a programming error: every session comes from ``evalkit.db.scoped``."""


def current_project() -> str:
    """The ``project_id`` default: the scoped session's project. A row written
    any other way (an unscoped session, or a session scoped to every project
    that did not name one) is refused rather than filed under some project."""
    project = _writing_project.get()
    if project is None:
        raise ProjectScopeError(
            "a project-owned row was written outside a project scope; "
            "use a session from evalkit.db.scoped or set project_id"
        )
    return project


class Project(Base):
    """A project: a separate space of datasets, runs, prompts, traces and
    everything derived from them. ``slug`` is how people and URLs name it."""

    __tablename__ = "projects"
    __table_args__ = (UniqueConstraint("slug", name="uq_projects_slug"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    slug: Mapped[str] = mapped_column(String(64))
    name: Mapped[str] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class ProjectOwned:
    """A table whose every row belongs to one project.

    ``project_id`` comes first in the table. It joins the primary key of the
    tables keyed by names or ids that people or clients choose
    (``__project_in_key__``), so two projects can both have a monitor called
    ``latency`` or a trace with the same id; surrogate keys (generated ids)
    stay as they were. Reads and writes are scoped by ``evalkit.db.scoped``."""

    __project_in_key__: ClassVar[bool] = False

    @declared_attr
    def project_id(cls) -> Mapped[str]:  # noqa: N805 - receives the mapped class
        # ``with_loader_criteria`` also reads the attribute on this mixin itself,
        # which has no table to name the constraint after.
        table = getattr(cls, "__tablename__", None)
        return mapped_column(
            String(32),
            ForeignKey(
                "projects.id",
                ondelete="RESTRICT",
                name=f"fk_{table}_project" if table else None,
            ),
            primary_key=cls.__project_in_key__,
            default=current_project,
            sort_order=-1,
        )


class Dataset(ProjectOwned, Base):
    __tablename__ = "datasets"
    __table_args__ = (
        UniqueConstraint("project_id", "name", "version", name="uq_datasets_name_version"),
        UniqueConstraint("project_id", "name", "content_hash", name="uq_datasets_name_hash"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    version: Mapped[int] = mapped_column(Integer)
    content_hash: Mapped[str] = mapped_column(String(64))
    case_count: Mapped[int] = mapped_column(Integer)
    description: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    # Lineage (``evalkit.dataset_edits``): the version this one was made from (the
    # newest version when it was imported, the edited version for an edit), how it
    # was made ("import" or "edit"), the edit's note, and how many cases it added,
    # changed and removed relative to the parent. A first version has no parent and
    # no counts.
    # No foreign key: versions are never deleted (see migration 0016).
    parent_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    origin: Mapped[str] = mapped_column(String(16), default="import")
    note: Mapped[str] = mapped_column(Text, default="")
    cases_added: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cases_changed: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cases_removed: Mapped[int | None] = mapped_column(Integer, nullable=True)

    cases: Mapped[list[DatasetCase]] = relationship(
        back_populates="dataset", order_by="DatasetCase.position", cascade="all, delete-orphan"
    )


class DatasetCase(ProjectOwned, Base):
    __tablename__ = "dataset_cases"
    __table_args__ = (
        UniqueConstraint("dataset_id", "case_id", name="uq_dataset_cases_case"),
        Index("ix_dataset_cases_position", "dataset_id", "position"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"))
    position: Mapped[int] = mapped_column(Integer)
    case_id: Mapped[str] = mapped_column(String(256))
    input: Mapped[Any] = mapped_column(JSON)
    expected: Mapped[Any] = mapped_column(JSON, nullable=True)
    tags: Mapped[list[Any]] = mapped_column(default=list)
    split: Mapped[str | None] = mapped_column(String(64), nullable=True)
    meta: Mapped[dict[str, Any]] = mapped_column("metadata", default=dict)
    # SHA-256 of the case in canonical JSON (``Case.canonical``): two versions'
    # rows with the same case id and hash are the same case, unchanged.
    case_hash: Mapped[str] = mapped_column(String(64))

    dataset: Mapped[Dataset] = relationship(back_populates="cases")


class Matrix(ProjectOwned, Base):
    """A group of child runs expanded from one ``[matrix]`` config (``evalkit.matrix``)."""

    __tablename__ = "matrices"
    __table_args__ = (
        Index("ix_matrices_label", "label", "created_at"),
        Index("ix_matrices_project", "project_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    label: Mapped[str] = mapped_column(String(128), default="")
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id", ondelete="RESTRICT"))
    # The [matrix] table as given, and the base config it expanded.
    axes: Mapped[dict[str, Any]] = mapped_column()
    config: Mapped[dict[str, Any]] = mapped_column()
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class Tournament(ProjectOwned, Base):
    """A Bradley-Terry tournament between completed runs of one dataset
    (``evalkit.tournament``): who took part, the judge, the settings, every
    comparison made so far and the standings they give. Written after each
    batch, so an interrupted tournament keeps what it paid for."""

    __tablename__ = "tournaments"
    __table_args__ = (
        Index("ix_tournaments_label", "label", "created_at"),
        Index("ix_tournaments_project", "project_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    label: Mapped[str] = mapped_column(String(128), default="")
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id", ondelete="RESTRICT"))
    # The candidate run ids, in the order the comparisons index them.
    run_ids: Mapped[list[Any]] = mapped_column()
    # The pairwise judge's identity (``evalkit.scorers.judge.judge_identity``).
    judge: Mapped[dict[str, Any]] = mapped_column()
    # alpha, budget, batch and seed.
    settings: Mapped[dict[str, Any]] = mapped_column()
    # running, completed or interrupted.
    status: Mapped[str] = mapped_column(String(16), default="running")
    # settled, budget or exhausted, once completed.
    stop_reason: Mapped[str | None] = mapped_column(String(16), nullable=True)
    comparisons: Mapped[int] = mapped_column(Integer, default=0)
    # Comparisons the judge could not decide (refusal, failure, bad output).
    void: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Double, default=0.0)
    # One [a, b, case_id, value] per comparison, value being a's outcome in
    # [0, 1], or null when void.
    matches: Mapped[list[Any]] = mapped_column(default=list)
    standings: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(nullable=True)


class Run(ProjectOwned, Base):
    __tablename__ = "runs"
    __table_args__ = (
        Index("ix_runs_created_at", "created_at"),
        Index("ix_runs_project", "project_id", "created_at"),
        Index("ix_runs_queue", "status", "priority", "queued_at"),
        Index("ix_runs_matrix", "matrix_id"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    label: Mapped[str] = mapped_column(String(128), default="")
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id", ondelete="RESTRICT"))
    target_spec: Mapped[dict[str, Any]] = mapped_column()
    target_hash: Mapped[str] = mapped_column(String(64))
    scorers: Mapped[list[Any]] = mapped_column()
    # Identity of each judge scorer, by scorer name (``evalkit.scorers.judge``);
    # None for runs created before identities were recorded.
    judges: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    options: Mapped[dict[str, Any]] = mapped_column()
    case_filter: Mapped[dict[str, Any]] = mapped_column(default=dict)
    seed: Mapped[int] = mapped_column(BigInteger)
    status: Mapped[str] = mapped_column(String(16), default="pending")
    error: Mapped[str] = mapped_column(Text, default="")
    batch_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    lease_owner: Mapped[str | None] = mapped_column(String(64), nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(nullable=True)
    leases_seeded: Mapped[bool] = mapped_column(Boolean, default=False)
    # Set when the run was submitted to the worker queue; CLI runs leave it empty.
    queued_at: Mapped[datetime | None] = mapped_column(nullable=True)
    priority: Mapped[int] = mapped_column(Integer, default=0)
    # How many worker daemons may execute the run at once; None means no cap.
    max_workers: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # How many cases the run's filter selects; set at creation (older runs: on first read).
    cases_total: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Exact percentiles of fresh successful latencies, set when the run is compacted.
    latency_p50_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_p95_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(nullable=True)
    # Set on the child runs of a matrix: the group, and what this variant runs
    # (index, name, provider, model, effort, max_tokens).
    matrix_id: Mapped[str | None] = mapped_column(ForeignKey("matrices.id"), nullable=True)
    variant: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    # Set when the target named a registry prompt (``evalkit.prompts``): the
    # reference as written and the version it resolved to when the run was created.
    prompt: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    # The prices the run is costed at, by provider: the table version and each
    # model's price (``evalkit.pricing.price_record``); None for older runs.
    prices: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    # Set on a run executed by a sequential gate (``evalkit.sequential``): the
    # baseline, the settings, the decision and where it was taken, and the cases
    # and cost the early stop saved.
    sequential: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    dataset: Mapped[Dataset] = relationship()


class Result(ProjectOwned, Base):
    __tablename__ = "results"
    __table_args__ = (
        UniqueConstraint("run_id", "case_id", "sample", name="uq_results_run_case_sample"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"))
    case_id: Mapped[str] = mapped_column(String(256))
    # Which repeated sample of the case this is (``RunOptions.samples``); 0 for a
    # run that executes each case once.
    sample: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    status: Mapped[str] = mapped_column(String(16))
    output: Mapped[str | None] = mapped_column(Text, nullable=True)
    stop_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)
    cached: Mapped[bool] = mapped_column(Boolean, default=False)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cache_read_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cache_write_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    judge_input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    judge_output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    judge_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    scores: Mapped[dict[str, Any]] = mapped_column(default=dict)
    error: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class ResultTurn(ProjectOwned, Base):
    """One generated turn of a conversation case, written with its result.
    ``turn`` is the position in the whole dialogue, counting the case's own
    opening messages (which are not stored here). Costs are what this run paid:
    zero for a turn replayed from the turn cache."""

    __tablename__ = "result_turns"

    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True)
    case_id: Mapped[str] = mapped_column(String(256), primary_key=True)
    sample: Mapped[int] = mapped_column(Integer, primary_key=True, default=0, server_default="0")
    turn: Mapped[int] = mapped_column(Integer, primary_key=True)
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    stop_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)
    cached: Mapped[bool] = mapped_column(Boolean, default=False)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cache_read_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cache_write_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)


class ResultStep(ProjectOwned, Base):
    """One step of an agent case's trajectory, written with its result: a model
    reply (``kind = "model"``, its text and stop reason) or a tool call
    (``kind = "tool"``, with the arguments, the sandbox's status and the result
    or error the model got). Costs are what this run paid: zero for a tool call
    and for a reply replayed from the step cache."""

    __tablename__ = "result_steps"

    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True)
    case_id: Mapped[str] = mapped_column(String(256), primary_key=True)
    sample: Mapped[int] = mapped_column(Integer, primary_key=True, default=0, server_default="0")
    step: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String(16))
    text: Mapped[str] = mapped_column(Text, default="")
    stop_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)
    tool: Mapped[str | None] = mapped_column(String(64), nullable=True)
    call_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    arguments: Mapped[Any] = mapped_column(JSON, nullable=True)
    status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    result: Mapped[Any] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    source: Mapped[str | None] = mapped_column(String(16), nullable=True)
    cached: Mapped[bool] = mapped_column(Boolean, default=False)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cache_read_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cache_write_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)


class ResultStage(ProjectOwned, Base):
    """One stage of a pipeline case, written with its result: the retrieval
    (``stage = "retrieval"``, its ranking as JSON) and then the generation
    (``stage = "generation"``, the answer). Costs are what this run paid: zero
    for a stage served from the cache."""

    __tablename__ = "result_stages"

    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True)
    case_id: Mapped[str] = mapped_column(String(256), primary_key=True)
    sample: Mapped[int] = mapped_column(Integer, primary_key=True, default=0, server_default="0")
    position: Mapped[int] = mapped_column(Integer, primary_key=True)
    stage: Mapped[str] = mapped_column(String(16))
    output: Mapped[str] = mapped_column(Text, default="")
    stop_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)
    cached: Mapped[bool] = mapped_column(Boolean, default=False)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cache_read_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cache_write_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)


class RunAggregate(ProjectOwned, Base):
    """Running totals of one run's results, kept in the transaction that writes them.
    Each writing process has its own ``shard`` row, so processes never wait on each
    other's aggregate updates; a run's totals are the sum over its shards."""

    __tablename__ = "run_aggregates"

    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True)
    shard: Mapped[str] = mapped_column(String(64), primary_key=True)
    completed: Mapped[int] = mapped_column(BigInteger)
    ok: Mapped[int] = mapped_column(BigInteger)
    errors: Mapped[int] = mapped_column(BigInteger)
    cached: Mapped[int] = mapped_column(BigInteger)
    # Successful results that were not served from the response cache.
    fresh: Mapped[int] = mapped_column(BigInteger)
    input_tokens: Mapped[int] = mapped_column(BigInteger)
    output_tokens: Mapped[int] = mapped_column(BigInteger)
    cache_read_tokens: Mapped[int] = mapped_column(BigInteger)
    cache_write_tokens: Mapped[int] = mapped_column(BigInteger)
    cost_usd: Mapped[float] = mapped_column(Double)
    judge_input_tokens: Mapped[int] = mapped_column(BigInteger)
    judge_output_tokens: Mapped[int] = mapped_column(BigInteger)
    judge_cost_usd: Mapped[float] = mapped_column(Double)


class RunMetricAggregate(ProjectOwned, Base):
    """Running count, sum and sum of squares of one metric's scores, per shard."""

    __tablename__ = "run_metric_aggregates"

    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True)
    shard: Mapped[str] = mapped_column(String(64), primary_key=True)
    metric: Mapped[str] = mapped_column(String(128), primary_key=True)
    n: Mapped[int] = mapped_column(BigInteger)
    total: Mapped[float] = mapped_column(Double)
    total_sq: Mapped[float] = mapped_column(Double)
    unscorable: Mapped[int] = mapped_column(BigInteger)


class RunLatencyBucket(ProjectOwned, Base):
    """How many fresh successful results of one run, written by one process (the
    shard), had a latency in one logarithmic bucket (see ``aggregates.latency_bucket``).
    A running run's latency percentiles come from these rows, not from its results."""

    __tablename__ = "run_latency_buckets"

    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True)
    shard: Mapped[str] = mapped_column(String(64), primary_key=True)
    bucket: Mapped[int] = mapped_column(Integer, primary_key=True)
    count: Mapped[int] = mapped_column(BigInteger)


class RunScores(ProjectOwned, Base):
    """One metric's scores for every case of a completed run, as one array.

    ``scores`` is little-endian float64, one value per case of the run's dataset in
    case-id order, NaN where the case has no score (not selected, or unscorable).
    Two runs over the same dataset content line up element by element, so a paired
    comparison reads one row per metric per run. ``mean``, ``ci_low`` and ``ci_high``
    are the run summary's interval, computed once when the row is written.

    For a run with ``samples`` above 1, ``samples`` is the same metric per (case,
    sample): a cases x samples float64 matrix, row-major, NaN where that sample
    has no score; and ``repeated`` is the summary of those samples
    (``evalkit.repeated.RepeatedMetric``). Both are NULL with one sample per case."""

    __tablename__ = "run_scores"

    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True)
    metric: Mapped[str] = mapped_column(String(128), primary_key=True)
    case_count: Mapped[int] = mapped_column(Integer)
    n: Mapped[int] = mapped_column(Integer)
    unscorable: Mapped[int] = mapped_column(Integer)
    mean: Mapped[float | None] = mapped_column(Double, nullable=True)
    ci_low: Mapped[float | None] = mapped_column(Double, nullable=True)
    ci_high: Mapped[float | None] = mapped_column(Double, nullable=True)
    scores: Mapped[bytes] = mapped_column(LargeBinary)
    samples: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    repeated: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)


class CaseLease(ProjectOwned, Base):
    """One row per case (per repeated sample, when the run has several) of a run
    that still needed executing when the run was first joined. A worker owns a
    case while ``owner`` is set and ``expires_at`` is in the future; ``fence``
    grows on every claim, so a result written under an older claim can be
    recognised and refused."""

    __tablename__ = "case_leases"
    __table_args__ = (Index("ix_case_leases_claimable", "run_id", "done", "position"),)

    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True)
    case_id: Mapped[str] = mapped_column(String(256), primary_key=True)
    sample: Mapped[int] = mapped_column(Integer, primary_key=True, default=0, server_default="0")
    position: Mapped[int] = mapped_column(Integer)
    owner: Mapped[str | None] = mapped_column(String(64), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(nullable=True)
    fence: Mapped[int] = mapped_column(BigInteger, default=0)
    done: Mapped[bool] = mapped_column(Boolean, default=False)


class RunWorker(ProjectOwned, Base):
    """A worker daemon's slot on a run. It counts towards the run's ``max_workers``
    while ``expires_at`` is in the future; the worker renews it with a heartbeat,
    so the slot of a worker that died frees itself."""

    __tablename__ = "run_workers"

    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True)
    worker_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    joined_at: Mapped[datetime] = mapped_column(default=utcnow)
    expires_at: Mapped[datetime] = mapped_column()


class CachedResponse(ProjectOwned, Base):
    """One cached output. ``output`` is empty when the text is in the blob store
    under ``output_blob``; ``size_bytes`` is the output's UTF-8 size either way."""

    __tablename__ = "response_cache"
    __project_in_key__ = True
    __table_args__ = (Index("ix_response_cache_last_used", "last_used_at", "project_id", "key"),)

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    target_hash: Mapped[str] = mapped_column(String(64), index=True)
    output: Mapped[str] = mapped_column(Text)
    stop_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)
    usage: Mapped[dict[str, Any]] = mapped_column()
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    last_used_at: Mapped[datetime] = mapped_column(default=utcnow)
    size_bytes: Mapped[int] = mapped_column(BigInteger, default=0)
    output_blob: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)


class RateLimitState(Base):
    """The shared state of one provider's GCRA limiter (see ``ratelimit_pg.py``).
    Both columns are seconds since the epoch on the database server's clock."""

    __tablename__ = "rate_limits"

    key: Mapped[str] = mapped_column(String(255), primary_key=True)
    tat: Mapped[float] = mapped_column(Double)
    cooldown_until: Mapped[float] = mapped_column(Double)


class Calibration(ProjectOwned, Base):
    __tablename__ = "judge_calibrations"
    __table_args__ = (Index("ix_judge_calibrations_project", "project_id", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    judge_hash: Mapped[str] = mapped_column(String(64), index=True)
    judge_spec: Mapped[dict[str, Any]] = mapped_column()
    n: Mapped[int] = mapped_column(Integer)
    kappa: Mapped[float] = mapped_column(Float)
    weighted_kappa: Mapped[float | None] = mapped_column(Float, nullable=True)
    agreement: Mapped[float] = mapped_column(Float)
    confusion: Mapped[dict[str, Any]] = mapped_column()
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class Prompt(ProjectOwned, Base):
    """A named prompt in the registry (``evalkit.prompts``)."""

    __tablename__ = "prompts"
    __table_args__ = (UniqueConstraint("project_id", "name", name="uq_prompts_name"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    description: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class PromptVersion(ProjectOwned, Base):
    """One immutable version of a prompt: its system prompt and template, and the
    SHA-256 of both. Rows are only ever inserted."""

    __tablename__ = "prompt_versions"
    __table_args__ = (
        UniqueConstraint("prompt_id", "version", name="uq_prompt_versions_version"),
        UniqueConstraint("prompt_id", "content_hash", name="uq_prompt_versions_hash"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    prompt_id: Mapped[int] = mapped_column(ForeignKey("prompts.id", ondelete="CASCADE"))
    version: Mapped[int] = mapped_column(Integer)
    content_hash: Mapped[str] = mapped_column(String(64))
    system: Mapped[str] = mapped_column(Text, default="")
    template: Mapped[str] = mapped_column(Text)
    note: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class PromptLabel(ProjectOwned, Base):
    """A movable name for one version of a prompt, such as ``production``. Moved
    only by compare-and-set on the version it points at (``evalkit.prompts``)."""

    __tablename__ = "prompt_labels"

    prompt_id: Mapped[int] = mapped_column(
        ForeignKey("prompts.id", ondelete="CASCADE"), primary_key=True
    )
    label: Mapped[str] = mapped_column(String(64), primary_key=True)
    version: Mapped[int] = mapped_column(Integer)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow)


class CachedEmbedding(ProjectOwned, Base):
    """One cached embedding: the vector as little-endian float32, ``dims`` values.

    The key is SHA-256 over the embedder's fingerprint (provider, endpoint,
    model) and the text, so two models never share a vector. Float32 is what
    the providers compute in and halves the bytes of a float64 array (a
    1,536-dimension vector is 6 KiB; as JSON it is about 30 KiB)."""

    __tablename__ = "embedding_cache"
    __project_in_key__ = True
    __table_args__ = (Index("ix_embedding_cache_last_used", "last_used_at", "project_id", "key"),)

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    embedder_hash: Mapped[str] = mapped_column(String(64), index=True)
    dims: Mapped[int] = mapped_column(Integer)
    vector: Mapped[bytes] = mapped_column(LargeBinary)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    last_used_at: Mapped[datetime] = mapped_column(default=utcnow)


class Generation(ProjectOwned, Base):
    """One synthetic generation (``evalkit.generate``): the settings it ran with,
    the generator and deduplication it used, what it produced and what it cost.
    Its cases wait in ``case_drafts`` until a reviewer approves or rejects them."""

    __tablename__ = "generations"
    __table_args__ = (
        Index("ix_generations_dataset", "dataset", "created_at"),
        Index("ix_generations_project", "project_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    # The dataset the drafts are for; it need not exist until the first approval.
    dataset: Mapped[str] = mapped_column(String(128))
    spec: Mapped[dict[str, Any]] = mapped_column()
    generator: Mapped[dict[str, Any]] = mapped_column()
    dedupe: Mapped[dict[str, Any]] = mapped_column()
    requested: Mapped[int] = mapped_column(Integer)
    generated: Mapped[int] = mapped_column(Integer)
    invalid: Mapped[int] = mapped_column(Integer)
    duplicates: Mapped[int] = mapped_column(Integer)
    # Calls that failed, as {"source", "error"}: the rest of the generation stands.
    errors: Mapped[list[Any]] = mapped_column(default=list)
    calls: Mapped[int] = mapped_column(Integer, default=0)
    cached_calls: Mapped[int] = mapped_column(Integer, default=0)
    input_tokens: Mapped[int] = mapped_column(BigInteger, default=0)
    output_tokens: Mapped[int] = mapped_column(BigInteger, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class CaseDraft(ProjectOwned, Base):
    """A generated case waiting for review. ``status`` is pending, duplicate (a
    near-duplicate of ``duplicate_of``, with its estimated Jaccard similarity),
    approved (into ``dataset_version``) or rejected."""

    __tablename__ = "case_drafts"
    __table_args__ = (
        UniqueConstraint("generation_id", "case_id", name="uq_case_drafts_case"),
        Index("ix_case_drafts_status", "generation_id", "status", "position"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    generation_id: Mapped[str] = mapped_column(ForeignKey("generations.id", ondelete="CASCADE"))
    position: Mapped[int] = mapped_column(Integer)
    case_id: Mapped[str] = mapped_column(String(256))
    case: Mapped[dict[str, Any]] = mapped_column()
    source: Mapped[str | None] = mapped_column(String(512), nullable=True)
    status: Mapped[str] = mapped_column(String(16))
    duplicate_of: Mapped[str | None] = mapped_column(String(256), nullable=True)
    similarity: Mapped[float | None] = mapped_column(Float, nullable=True)
    note: Mapped[str] = mapped_column(Text, default="")
    reviewed_at: Mapped[datetime | None] = mapped_column(nullable=True)
    dataset_version: Mapped[int | None] = mapped_column(Integer, nullable=True)


class AnnotationQueue(ProjectOwned, Base):
    """A set of items for people to label (``evalkit.annotation``): the dataset
    version (and run, when the items carry a run's outputs) they come from, the
    labels allowed and their level of measurement, how many annotators label
    each item, and how long a claim lasts."""

    __tablename__ = "annotation_queues"
    __table_args__ = (UniqueConstraint("project_id", "name", name="uq_annotation_queues_name"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    # SHA-256 of the canonical spec: creating the same queue again returns it.
    spec_hash: Mapped[str] = mapped_column(String(64))
    spec: Mapped[dict[str, Any]] = mapped_column()
    dataset: Mapped[str] = mapped_column(String(128))
    dataset_version: Mapped[int] = mapped_column(Integer)
    run_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    labels: Mapped[list[Any]] = mapped_column()
    level: Mapped[str] = mapped_column(String(16))
    overlap: Mapped[int] = mapped_column(Integer)
    claim_seconds: Mapped[int] = mapped_column(Integer)
    task_count: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class AnnotationTask(ProjectOwned, Base):
    """One item of a queue. ``status`` is open (waiting for labels), agreed (every
    annotator gave the same label), disputed (they differ, waiting for an
    adjudicator) or adjudicated; ``label`` is the final label of an agreed or
    adjudicated item."""

    __tablename__ = "annotation_tasks"
    __table_args__ = (
        UniqueConstraint("queue_id", "case_id", name="uq_annotation_tasks_case"),
        Index("ix_annotation_tasks_status", "queue_id", "status", "position"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    queue_id: Mapped[str] = mapped_column(ForeignKey("annotation_queues.id", ondelete="CASCADE"))
    position: Mapped[int] = mapped_column(Integer)
    case_id: Mapped[str] = mapped_column(String(256))
    # What the annotator sees: the case's input and expected value, and the
    # run's output when the queue labels a run.
    item: Mapped[dict[str, Any]] = mapped_column()
    status: Mapped[str] = mapped_column(String(16), default="open")
    label: Mapped[Any] = mapped_column(JSON, nullable=True)
    adjudicator: Mapped[str | None] = mapped_column(String(128), nullable=True)
    adjudicated_at: Mapped[datetime | None] = mapped_column(nullable=True)
    note: Mapped[str] = mapped_column(Text, default="")


class AnnotationAssignment(ProjectOwned, Base):
    """One of a task's ``overlap`` slots: who holds it, until when, and once
    submitted the label they gave. Unique slots cap a task at ``overlap``
    annotators; unique annotators stop one person labelling an item twice."""

    __tablename__ = "annotation_assignments"
    __table_args__ = (
        UniqueConstraint("task_id", "slot", name="uq_annotation_assignments_slot"),
        UniqueConstraint("task_id", "annotator", name="uq_annotation_assignments_annotator"),
        Index("ix_annotation_assignments_annotator", "queue_id", "annotator"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    task_id: Mapped[int] = mapped_column(ForeignKey("annotation_tasks.id", ondelete="CASCADE"))
    queue_id: Mapped[str] = mapped_column(String(32))
    slot: Mapped[int] = mapped_column(Integer)
    annotator: Mapped[str] = mapped_column(String(128))
    claimed_at: Mapped[datetime] = mapped_column(default=utcnow)
    expires_at: Mapped[datetime] = mapped_column()
    label: Mapped[Any] = mapped_column(JSON, nullable=True)
    note: Mapped[str] = mapped_column(Text, default="")
    submitted_at: Mapped[datetime | None] = mapped_column(nullable=True)


class Trace(ProjectOwned, Base):
    """One trace on one day (``evalkit.traces``): what its stored spans add up to.

    Keyed by the UTC day of each span's start, like ``spans``, so a trace that
    crosses midnight has a row for each day; readers group by ``trace_id``.
    ``root_name`` is set once the span without a parent arrives, and
    ``service`` is then the root's service, before that the first one seen.
    On PostgreSQL the table is partitioned by ``day``.
    """

    __tablename__ = "traces"
    __project_in_key__ = True
    __table_args__ = (
        Index("ix_traces_trace", "trace_id"),
        Index("ix_traces_service", "service", "start_ns"),
    )

    day: Mapped[date] = mapped_column(Date, primary_key=True)
    trace_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    service: Mapped[str] = mapped_column(String(256))
    root_name: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    start_ns: Mapped[int] = mapped_column(BigInteger)
    end_ns: Mapped[int] = mapped_column(BigInteger)
    span_count: Mapped[int] = mapped_column(Integer)
    error_count: Mapped[int] = mapped_column(Integer)
    input_tokens: Mapped[int] = mapped_column(BigInteger)
    output_tokens: Mapped[int] = mapped_column(BigInteger)
    created_at: Mapped[datetime] = mapped_column()
    updated_at: Mapped[datetime] = mapped_column()


class TraceSpan(ProjectOwned, Base):
    """One ingested span, sampled and redacted before it was written.

    ``(day, trace_id, span_id)`` is the key, so sending a span again stores
    nothing. The GenAI columns are filled for spans that follow the GenAI
    semantic conventions; ``messages`` holds their ``system``, ``input`` and
    ``output`` messages and ``redactions`` what redaction replaced. Times are
    nanoseconds since the Unix epoch, as OTLP sends them. On PostgreSQL the
    table is partitioned by ``day``.
    """

    __tablename__ = "spans"
    __project_in_key__ = True
    __table_args__ = (
        Index("ix_spans_trace", "trace_id"),
        Index("ix_spans_service", "service", "start_ns"),
    )

    day: Mapped[date] = mapped_column(Date, primary_key=True)
    trace_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    span_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    parent_span_id: Mapped[str | None] = mapped_column(String(16), nullable=True)
    name: Mapped[str] = mapped_column(String(1024))
    kind: Mapped[str] = mapped_column(String(16))
    service: Mapped[str] = mapped_column(String(256))
    scope: Mapped[str] = mapped_column(String(256))
    start_ns: Mapped[int] = mapped_column(BigInteger)
    end_ns: Mapped[int] = mapped_column(BigInteger)
    status: Mapped[str] = mapped_column(String(8))
    status_message: Mapped[str] = mapped_column(Text)
    operation: Mapped[str | None] = mapped_column(String(256), nullable=True)
    provider: Mapped[str | None] = mapped_column(String(256), nullable=True)
    request_model: Mapped[str | None] = mapped_column(String(256), nullable=True)
    response_model: Mapped[str | None] = mapped_column(String(256), nullable=True)
    input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    finish_reasons: Mapped[list[Any] | None] = mapped_column(JSON, nullable=True)
    input_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    output_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    messages: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    attributes: Mapped[dict[str, Any]] = mapped_column()
    resource: Mapped[dict[str, Any]] = mapped_column()
    events: Mapped[list[Any]] = mapped_column()
    links: Mapped[list[Any]] = mapped_column()
    redactions: Mapped[dict[str, Any]] = mapped_column()
    ingested_at: Mapped[datetime] = mapped_column()


class OnlineScore(ProjectOwned, Base):
    """One span an online evaluator will score, is scoring or has scored
    (``evalkit.online``).

    A row is queued in the transaction that stores its span, so nothing is
    scanned to find new work. ``state`` is ``pending`` until a worker claims
    the row (``claimed``: ``owner``, ``expires_at`` and a new ``fence``), and
    then one of ``scored``, ``unscorable`` (the scorer could not give a
    value), ``over_budget`` (the evaluator's daily budget refused a judge
    call) or ``failed``. ``enqueued_at`` is when the span was stored, so
    ``scored_at - enqueued_at`` is the scoring lag.
    """

    __tablename__ = "online_scores"
    __project_in_key__ = True
    __table_args__ = (
        Index("ix_online_scores_queue", "state", "enqueued_at"),
        Index("ix_online_scores_window", "evaluator", "scored_at"),
    )

    evaluator: Mapped[str] = mapped_column(String(48), primary_key=True)
    day: Mapped[date] = mapped_column(Date, primary_key=True)
    trace_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    span_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    state: Mapped[str] = mapped_column(String(16))
    enqueued_at: Mapped[datetime] = mapped_column()
    owner: Mapped[str | None] = mapped_column(String(64), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(nullable=True)
    fence: Mapped[int] = mapped_column(Integer, default=0)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    value: Mapped[float | None] = mapped_column(Double, nullable=True)
    detail: Mapped[str] = mapped_column(Text, default="")
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Double, default=0.0)
    scored_at: Mapped[datetime | None] = mapped_column(nullable=True)


class OnlineBudget(ProjectOwned, Base):
    """One online evaluator's spend on one UTC day, in micro-dollars.

    Every judge call first moves its most possible cost into ``reserved`` with
    a conditional UPDATE that only succeeds while ``spent + reserved`` stays
    within the limit, and afterwards moves the reservation to ``spent`` at what
    the call actually cost. Integers keep the sums exact.
    """

    __tablename__ = "online_budgets"
    __project_in_key__ = True

    evaluator: Mapped[str] = mapped_column(String(48), primary_key=True)
    day: Mapped[date] = mapped_column(Date, primary_key=True)
    spent_micros: Mapped[int] = mapped_column(BigInteger, default=0)
    reserved_micros: Mapped[int] = mapped_column(BigInteger, default=0)
    calls: Mapped[int] = mapped_column(Integer, default=0)
    refused: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow)


class ProjectBudget(ProjectOwned, Base):
    """A project's spending limits for runs (``evalkit.budget``), in
    micro-dollars: per UTC calendar month across all runs, and per run. None is
    no limit."""

    __tablename__ = "project_budgets"
    __project_in_key__ = True

    monthly_limit_micros: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    run_limit_micros: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow)


class CostLedger(ProjectOwned, Base):
    """What runs spent, in micro-dollars: one row per project and UTC month
    (``scope = "month"``, ``key = "YYYY-MM"``) and one per run (``scope =
    "run"``, ``key`` the run id). Reserved and settled like ``online_budgets``
    (``evalkit.budget``)."""

    __tablename__ = "cost_ledger"
    __project_in_key__ = True

    scope: Mapped[str] = mapped_column(String(8), primary_key=True)
    key: Mapped[str] = mapped_column(String(32), primary_key=True)
    spent_micros: Mapped[int] = mapped_column(BigInteger, default=0)
    reserved_micros: Mapped[int] = mapped_column(BigInteger, default=0)
    calls: Mapped[int] = mapped_column(Integer, default=0)
    refused: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow)


class DriftMonitor(ProjectOwned, Base):
    """One drift monitor's detector state (``evalkit.drift``).

    ``next_start`` is the first window not yet processed. ``status`` is
    ``learning`` until the baseline has enough windows, then ``ok`` or
    ``alarm``; ``cusum_hi`` and ``cusum_lo`` are the two one-sided CUSUM
    statistics and ``clear_windows`` counts in-control windows since an alarm.
    A worker processes a monitor under a lease (``owner``, ``expires_at``,
    ``fence``); every write checks the fence, so a worker whose lease was taken
    over, or a manual resolution that bumped the fence, cannot overwrite the
    state. ``fingerprint`` covers the settings the statistics depend on: when
    it changes the monitor starts learning again.
    """

    __tablename__ = "drift_monitors"
    __project_in_key__ = True

    name: Mapped[str] = mapped_column(String(48), primary_key=True)
    kind: Mapped[str] = mapped_column(String(16))
    fingerprint: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16))
    next_start: Mapped[datetime] = mapped_column()
    cusum_hi: Mapped[float] = mapped_column(Double, default=0.0)
    cusum_lo: Mapped[float] = mapped_column(Double, default=0.0)
    clear_windows: Mapped[int] = mapped_column(Integer, default=0)
    owner: Mapped[str | None] = mapped_column(String(64), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(nullable=True)
    fence: Mapped[int] = mapped_column(Integer, default=0)
    last_error: Mapped[str] = mapped_column(Text, default="")
    updated_at: Mapped[datetime] = mapped_column(default=utcnow)


class DriftWindow(ProjectOwned, Base):
    """What one closed window of one monitor added up to, and what the detector
    made of it. ``value`` is the window's statistic (the mean score, or the
    distance of the window's input centroid from the baseline's), ``z`` its
    standardised deviation from the baseline and ``status`` the detector's
    state after it (``skipped`` when it had fewer than ``min_samples``).
    ``baseline`` marks windows later windows may use as their reference."""

    __tablename__ = "drift_windows"
    __project_in_key__ = True

    monitor: Mapped[str] = mapped_column(String(48), primary_key=True)
    start: Mapped[datetime] = mapped_column(primary_key=True)
    end: Mapped[datetime] = mapped_column()
    n: Mapped[int] = mapped_column(Integer)
    mean: Mapped[float | None] = mapped_column(Double, nullable=True)
    sd: Mapped[float | None] = mapped_column(Double, nullable=True)
    value: Mapped[float | None] = mapped_column(Double, nullable=True)
    z: Mapped[float | None] = mapped_column(Double, nullable=True)
    cusum_hi: Mapped[float] = mapped_column(Double)
    cusum_lo: Mapped[float] = mapped_column(Double)
    status: Mapped[str] = mapped_column(String(16))
    baseline: Mapped[bool] = mapped_column(Boolean)
    centroid: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    dims: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Double, default=0.0)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class Alert(ProjectOwned, Base):
    """An alert raised by a drift monitor (``evalkit.alerts``).

    ``open_key`` is the monitor's name while the alert fires and NULL once it
    is resolved; its unique constraint allows one firing alert per monitor,
    however many workers try to open one."""

    __tablename__ = "alerts"
    __table_args__ = (
        UniqueConstraint("project_id", "open_key", name="uq_alerts_open_key"),
        Index("ix_alerts_monitor", "monitor", "opened_at"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    monitor: Mapped[str] = mapped_column(String(48))
    open_key: Mapped[str | None] = mapped_column(String(48), nullable=True)
    state: Mapped[str] = mapped_column(String(16))
    summary: Mapped[str] = mapped_column(Text)
    details: Mapped[dict[str, Any]] = mapped_column()
    opened_at: Mapped[datetime] = mapped_column()
    resolved_at: Mapped[datetime | None] = mapped_column(nullable=True)
    resolved_by: Mapped[str | None] = mapped_column(String(16), nullable=True)
    resolution: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)


class AlertDelivery(ProjectOwned, Base):
    """One webhook notification of one alert event, written in the transaction
    that raised or resolved the alert (an outbox). ``body`` is the exact JSON
    sent on every attempt; ``state`` is ``pending`` (``next_at`` says when),
    ``claimed`` by a dispatcher under a fenced lease, then ``delivered``,
    ``failed`` or ``silenced``."""

    __tablename__ = "alert_deliveries"
    __table_args__ = (
        Index("ix_alert_deliveries_queue", "state", "next_at"),
        Index("ix_alert_deliveries_alert", "alert_id", "webhook", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    alert_id: Mapped[str] = mapped_column(String(32), ForeignKey("alerts.id", ondelete="CASCADE"))
    webhook: Mapped[str] = mapped_column(String(64))
    event: Mapped[str] = mapped_column(String(32))
    body: Mapped[str] = mapped_column(Text)
    state: Mapped[str] = mapped_column(String(16))
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    next_at: Mapped[datetime] = mapped_column()
    owner: Mapped[str | None] = mapped_column(String(64), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(nullable=True)
    fence: Mapped[int] = mapped_column(Integer, default=0)
    last_status: Mapped[int | None] = mapped_column(Integer, nullable=True)
    last_error: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column()
    finished_at: Mapped[datetime | None] = mapped_column(nullable=True)


class AlertSilence(ProjectOwned, Base):
    """While ``starts_at <= now < ends_at``, notifications for monitors that
    ``pattern`` matches (a name, a ``prefix*`` or ``*``) are recorded as
    ``silenced`` instead of being sent. Alerts are still raised and resolved."""

    __tablename__ = "alert_silences"
    __table_args__ = (Index("ix_alert_silences_project", "project_id", "ends_at"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    pattern: Mapped[str] = mapped_column(String(49))
    starts_at: Mapped[datetime] = mapped_column()
    ends_at: Mapped[datetime] = mapped_column()
    reason: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column()


class User(Base):
    """A person, or a service account that CI and scripts act as
    (``evalkit.accounts``).

    People are not project-owned: one person can belong to several projects,
    through a membership in each, and is named by ``email``. A service account
    belongs to the one project in ``service_project_id``, can only be a member
    of that project, and is named by ``name`` within it. Neither kind is ever
    deleted, so the audit trail keeps naming who did what; a user is disabled
    instead, which stops every key of theirs at once."""

    __tablename__ = "users"
    __table_args__ = (
        UniqueConstraint("email", name="uq_users_email"),
        UniqueConstraint("service_project_id", "name", name="uq_users_service_name"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    kind: Mapped[str] = mapped_column(String(16))
    email: Mapped[str | None] = mapped_column(String(254), nullable=True)
    name: Mapped[str] = mapped_column(String(128))
    service_project_id: Mapped[str | None] = mapped_column(
        String(32),
        ForeignKey("projects.id", ondelete="RESTRICT", name="fk_users_service_project"),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    disabled_at: Mapped[datetime | None] = mapped_column(nullable=True)


class Membership(ProjectOwned, Base):
    """A user's role in one project: ``viewer``, ``editor`` or ``admin``
    (``evalkit.authz``)."""

    __tablename__ = "memberships"
    __project_in_key__ = True
    __table_args__ = (Index("ix_memberships_user", "user_id"),)

    user_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("users.id", ondelete="RESTRICT"), primary_key=True
    )
    role: Mapped[str] = mapped_column(String(16))
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow)


class ApiKey(ProjectOwned, Base):
    """An API key: works for one user in one project until it expires or is
    revoked. Only the SHA-256 of its secret is stored (``evalkit.accounts``);
    ``role`` optionally caps the user's role for requests made with it."""

    __tablename__ = "api_keys"
    __table_args__ = (Index("ix_api_keys_user", "user_id"),)

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(32), ForeignKey("users.id", ondelete="RESTRICT"))
    name: Mapped[str] = mapped_column(String(128))
    digest: Mapped[bytes] = mapped_column(LargeBinary(32))
    role: Mapped[str | None] = mapped_column(String(16), nullable=True)
    created_by: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    expires_at: Mapped[datetime] = mapped_column()
    revoked_at: Mapped[datetime | None] = mapped_column(nullable=True)
    last_used_at: Mapped[datetime | None] = mapped_column(nullable=True)


class OidcIdentity(Base):
    """The user an identity provider's subject signs in as (``evalkit.oidc``).
    ``(issuer, subject)`` is the stable name of a person at their provider;
    their email can change there without moving their sign-in to another user."""

    __tablename__ = "oidc_identities"
    __table_args__ = (Index("ix_oidc_identities_user", "user_id"),)

    issuer: Mapped[str] = mapped_column(String(512), primary_key=True)
    subject: Mapped[str] = mapped_column(String(255), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(32), ForeignKey("users.id", ondelete="RESTRICT"))
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    last_login_at: Mapped[datetime] = mapped_column(default=utcnow)


class OidcLogin(Base):
    """A sign-in in progress, from the redirect to the identity provider until
    its callback, which uses it once. Keyed by the SHA-256 of ``state``;
    ``binding`` is the SHA-256 of the cookie that ties it to one browser."""

    __tablename__ = "oidc_logins"

    state_digest: Mapped[bytes] = mapped_column(LargeBinary(32), primary_key=True)
    binding_digest: Mapped[bytes] = mapped_column(LargeBinary(32))
    nonce: Mapped[str] = mapped_column(String(128))
    code_verifier: Mapped[str] = mapped_column(String(128))
    next_path: Mapped[str] = mapped_column(String(2048))
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    expires_at: Mapped[datetime] = mapped_column()


class WebSession(Base):
    """A signed-in browser: a user, not a project, like a person. Only the
    SHA-256 of the cookie's secret is stored. Ends at ``expires_at``, after
    ``idle`` without a request, or when revoked (sign-out)."""

    __tablename__ = "web_sessions"
    __table_args__ = (Index("ix_web_sessions_user", "user_id"),)

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(32), ForeignKey("users.id", ondelete="RESTRICT"))
    digest: Mapped[bytes] = mapped_column(LargeBinary(32))
    issuer: Mapped[str] = mapped_column(String(512))
    subject: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    expires_at: Mapped[datetime] = mapped_column()
    last_seen_at: Mapped[datetime] = mapped_column(default=utcnow)
    revoked_at: Mapped[datetime | None] = mapped_column(nullable=True)


class AuditEntry(Base):
    """One audited change (``evalkit.audit``): a transaction committed on behalf
    of a caller, written in that same transaction.

    Not project-owned, because some changes belong to no project (creating a
    project, a user, or a cache sweep across every project): ``project_id`` is
    the project the change was made in, or NULL for those. Reads always name
    the project (``evalkit.audit.entries``). ``changes`` maps each table the
    transaction wrote to what it did there: counts of inserts, updates and
    deletes, and the first keys of the rows it touched."""

    __tablename__ = "audit_log"
    __table_args__ = (Index("ix_audit_log_project", "project_id", "id"),)

    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True
    )
    project_id: Mapped[str | None] = mapped_column(
        String(32),
        ForeignKey("projects.id", ondelete="RESTRICT", name="fk_audit_log_project"),
        nullable=True,
    )
    at: Mapped[datetime] = mapped_column(default=utcnow)
    # operator, person or service
    actor_kind: Mapped[str] = mapped_column(String(16))
    actor_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    actor: Mapped[str] = mapped_column(String(254))
    key_id: Mapped[str | None] = mapped_column(String(16), nullable=True)
    # api, cli, sign-in or console
    via: Mapped[str] = mapped_column(String(16))
    action: Mapped[str] = mapped_column(String(128))
    request_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    changes: Mapped[dict[str, Any]] = mapped_column()
