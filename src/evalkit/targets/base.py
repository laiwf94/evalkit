"""What a run calls: anything that turns a case into text."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Literal

from evalkit.datasets import Case

# Which repeated sample of a case is being generated (``RunOptions.samples``).
# The runner sets it around each call; every cache key a target computes goes
# through ``sample_salt``, so each sample is its own call and its own cache entry.
_SAMPLE: ContextVar[int] = ContextVar("evalkit_sample", default=0)


def current_sample() -> int:
    """The sample index of the case being generated: 0 unless a run repeats cases."""
    return _SAMPLE.get()


@contextmanager
def sampling(index: int) -> Iterator[None]:
    """Generate the ``index``-th sample of a case inside this block. Tasks started
    inside it inherit the index, as asyncio copies the context into them."""
    if index < 0:
        raise ValueError("a sample index is never negative")
    token = _SAMPLE.set(index)
    try:
        yield
    finally:
        _SAMPLE.reset(token)


def sample_salt(parts: list[Any]) -> list[Any]:
    """``parts`` of a cache key, with the current sample index added when it is not
    0. Sample 0 keeps the key a run without samples has always had, so existing
    cache entries still answer it."""
    index = _SAMPLE.get()
    return parts if index == 0 else [*parts, ["sample", index]]


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
            self.cache_write_tokens + other.cache_write_tokens,
            self.cost_usd + other.cost_usd,
        )


@dataclass(frozen=True)
class Turn:
    """One generated turn of a conversation, stored as a ``result_turns`` row.

    ``index`` is the turn's position in the whole dialogue, counting the
    messages the case opened with. ``usage`` is what this run paid for it:
    nothing when it came from the turn cache. A user turn's ``stop_reason`` is
    the simulated user's verdict (``continue``, ``goal_reached`` or ``gave_up``)."""

    index: int
    role: str
    content: str
    stop_reason: str | None = None
    cached: bool = False
    latency_ms: float = 0.0
    usage: Usage = field(default_factory=Usage)


@dataclass(frozen=True)
class Step:
    """One step of an agent's trajectory, stored as a ``result_steps`` row.

    A ``model`` step is one reply from the model: its ``text`` and the
    provider's ``stop_reason``; the tool calls it asked for are the ``tool``
    steps after it. A ``tool`` step is one call answered by the sandbox:
    ``tool``, the model's ``call_id``, the ``arguments`` it sent, the call's
    ``status`` (``ok``, ``error``, ``invalid_arguments`` and so on), and the
    ``result`` or ``error`` the model got back, with the answer's ``source``
    (``script`` or ``fixture``). ``usage`` is what this run paid: nothing for a
    tool step, or for a model step replayed from the step cache."""

    index: int
    kind: Literal["model", "tool"]
    text: str = ""
    stop_reason: str | None = None
    tool: str | None = None
    call_id: str | None = None
    arguments: Any = None
    status: str | None = None
    result: Any = None
    error: str | None = None
    source: str | None = None
    cached: bool = False
    latency_ms: float = 0.0
    usage: Usage = field(default_factory=Usage)


@dataclass(frozen=True)
class Stage:
    """One stage of a pipeline case, stored as a ``result_stages`` row.

    ``name`` is ``retrieval`` (``output`` is the ranking as JSON) or
    ``generation`` (``output`` is the answer, ``stop_reason`` the provider's).
    ``cached`` says this run paid nothing for it; ``usage`` is what it paid."""

    index: int
    name: str
    output: str
    stop_reason: str | None = None
    cached: bool = False
    latency_ms: float = 0.0
    usage: Usage = field(default_factory=Usage)


@dataclass(frozen=True)
class Generation:
    text: str
    stop_reason: str | None = None
    usage: Usage = field(default_factory=Usage)
    # The generated turns, for a conversation target; empty for a single answer.
    turns: tuple[Turn, ...] = ()
    # The trajectory, for an agent target: model replies and the tool calls they made.
    steps: tuple[Step, ...] = ()
    # The stages, for a pipeline target: the retrieval, then the generation.
    stages: tuple[Stage, ...] = ()
    # Whether this run paid nothing for the output: a target that caches its own
    # calls (a retriever) says so here; turns and steps say it for themselves.
    cached: bool = False


class TargetError(Exception):
    """A failed call. ``retryable`` failures go back through the retry policy.
    ``status`` is the HTTP status when the other side answered with an error, and
    ``timed_out`` says the call ran out of time."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool,
        retry_after: float | None = None,
        status: int | None = None,
        timed_out: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.retryable = retryable
        self.retry_after = retry_after
        self.status = status
        self.timed_out = timed_out


class Target(ABC):
    #: Rate limits and cool-downs are shared by every target with the same provider key.
    provider: str
    #: Whether a case's whole output goes in the response cache. A target that
    #: caches its own steps (a conversation caches each turn) sets this False.
    caches_cases: bool = True

    @abstractmethod
    async def generate(self, case: Case) -> Generation:
        """Produce the output for one case, or raise TargetError."""

    async def aclose(self) -> None:
        """Release connections. Targets without resources need not override this."""
        return
