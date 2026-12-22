"""Target specs as they appear in run configs, and the stable identity of a target."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from evalkit.datasets import canonical_json, sha256_hex
from evalkit.errors import InvalidInputError
from evalkit.targets.template import placeholders
from evalkit.tools.sandbox import MAX_RECORDS, Fixtures, SandboxSpec

# Provider names, shared with ``evalkit.providers.registry``.
ANTHROPIC = "anthropic"
PROVIDER_NAME = r"^[a-z0-9][a-z0-9_-]{0,63}$"

# Registry prompts (``evalkit.prompts``): NAME, NAME@VERSION or NAME@LABEL.
PROMPT_NAME = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
PROMPT_LABEL = r"^[a-z][a-z0-9._-]{0,63}$"
PROMPT_REF = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}(@([1-9][0-9]{0,8}|[a-z][a-z0-9._-]{0,63}))?$"

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class _Spec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class PromptTargetSpec(_Spec):
    """A prompt template sent to a model on a named provider (Claude by default)."""

    type: Literal["prompt"]
    # ``anthropic``, or a provider from ``evalkit.providers.registry``.
    provider: str = Field(default=ANTHROPIC, pattern=PROVIDER_NAME)
    model: str = Field(default="claude-opus-5-5", min_length=1, max_length=64)
    # A registry prompt in place of ``system`` and ``template``. It is resolved
    # when the run is created, and the run stores the content it resolved to.
    prompt: str | None = Field(default=None, pattern=PROMPT_REF)
    system: str = Field(default="", max_length=200_000)
    template: str = Field(default="", max_length=200_000)
    max_tokens: int = Field(default=4096, ge=1, le=128_000)
    effort: Effort = "medium"
    fallbacks: bool = True

    @field_validator("template")
    @classmethod
    def _valid_template(cls, value: str) -> str:
        try:
            placeholders(value)
        except InvalidInputError as exc:
            raise ValueError(exc.message) from None
        return value

    @model_validator(mode="after")
    def _one_source(self) -> PromptTargetSpec:
        if self.prompt is None and not self.template:
            raise ValueError("give a template, or a registry prompt as prompt = NAME@LABEL")
        if self.prompt is not None and (self.template or self.system):
            raise ValueError("give either prompt or system and template, not both")
        return self


class HttpTargetSpec(_Spec):
    """The application under test, behind an endpoint named in operator config."""

    type: Literal["http"]
    endpoint: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
    response_field: str = Field(default="output", pattern=r"^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$")


class RetrieverSpec(_Spec):
    """A retriever behind an endpoint named in operator config: what to ask it
    for and where its answer keeps the ranked documents. A retrieval target is
    one of these on its own; a pipeline's ``retrieval`` stage is another, and
    the two share retrieval cache entries when their settings match."""

    endpoint: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
    k: int = Field(default=10, ge=1, le=1000)
    results_field: str = Field(default="results", pattern=r"^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$")
    id_field: str = Field(default="id", pattern=r"^[A-Za-z0-9_]{1,64}$")
    score_field: str = Field(default="score", pattern=r"^[A-Za-z0-9_]{1,64}$")
    text_field: str = Field(default="text", pattern=r"^[A-Za-z0-9_]{1,64}$")

    def retriever_part(self) -> dict[str, Any]:
        """The settings that decide the ranking for a query."""
        return self.model_dump(mode="json", include=set(RetrieverSpec.model_fields))


class RetrievalTargetSpec(RetrieverSpec):
    """A retriever behind an endpoint named in operator config.

    Each case's input is a query (a string, or ``{"query": ..., "filters": {...}}``);
    the request is ``{"query", "k", "filters"}`` and the ranked documents are read
    from ``results_field`` of the answer: a list of ids, or of objects with the
    id in ``id_field`` and optionally a score and a text. The output is the top
    ``k`` as JSON (``evalkit.targets.retrieval``), which the ranking scorers grade
    against the case's graded relevance labels."""

    type: Literal["retrieval"]


# What a pipeline's generation template may name: the case's query and filters,
# and the retrieved documents.
PIPELINE_FIELDS = ("query", "filters", "contexts")


class GeneratorSpec(_Spec):
    """The generation stage of a pipeline: a prompt on a model, as in a prompt
    target, whose template reads the retrieved documents as ``{{ contexts }}``."""

    provider: str = Field(default=ANTHROPIC, pattern=PROVIDER_NAME)
    model: str = Field(default="claude-opus-5-5", min_length=1, max_length=64)
    system: str = Field(default="", max_length=200_000)
    template: str = Field(min_length=1, max_length=200_000)
    max_tokens: int = Field(default=4096, ge=1, le=128_000)
    effort: Effort = "medium"
    fallbacks: bool = True

    @field_validator("template")
    @classmethod
    def _valid_template(cls, value: str) -> str:
        try:
            fields = placeholders(value)
        except InvalidInputError as exc:
            raise ValueError(exc.message) from None
        unknown = sorted({f for f in fields if f.split(".", 1)[0] not in PIPELINE_FIELDS})
        if unknown:
            raise ValueError(
                f"a pipeline template can name {', '.join(PIPELINE_FIELDS)}; not {unknown[0]}"
            )
        if "contexts" not in fields:
            raise ValueError("a pipeline template must give the model {{ contexts }}")
        return value


class PipelineTargetSpec(_Spec):
    """Retrieval then generation as one target (``evalkit.targets.pipeline``).

    Each case's input is a retrieval query. The retriever ranks documents for
    it, the top ``contexts`` of them (all ``k`` by default) fill the generation
    template, and the model's answer is the case's output. Both stages are
    stored with the result, so ranking metrics grade the retrieval and the
    grounding judges read the documents the answer was written from."""

    type: Literal["pipeline"]
    retrieval: RetrieverSpec
    generation: GeneratorSpec
    contexts: int | None = Field(default=None, ge=1, le=1000)

    @model_validator(mode="after")
    def _contexts_within_k(self) -> PipelineTargetSpec:
        if self.contexts is not None and self.contexts > self.retrieval.k:
            raise ValueError(
                f"contexts ({self.contexts}) is more than the retriever returns (k = "
                f"{self.retrieval.k})"
            )
        return self

    @property
    def context_count(self) -> int:
        return self.contexts if self.contexts is not None else self.retrieval.k


class FakeTargetSpec(_Spec):
    """Deterministic stand-in for demos, tests and benchmarks; makes no network calls."""

    type: Literal["fake"]
    accuracy: float = Field(default=1.0, ge=0, le=1)
    latency_ms: float = Field(default=0.0, ge=0, le=60_000)
    jitter_ms: float = Field(default=0.0, ge=0, le=60_000)
    failure_rate: float = Field(default=0.0, ge=0, le=0.95)
    retry_after_s: float | None = Field(default=None, ge=0, le=60)
    seed: int = 0
    wrong_answer: str = Field(default="I don't know.", max_length=10_000)
    # How often a repeated sample (``RunOptions.samples``) redraws whether it is
    # right, at ``accuracy``, instead of answering like the case's first sample:
    # 0 answers every sample alike, 1 makes the samples independent.
    sample_noise: float = Field(default=0.0, ge=0, le=1)


class ModelSimulatorSpec(_Spec):
    """A simulated user played by a model on a provider: what every such
    simulator has, so pricing and endpoints treat them alike."""

    provider: str = Field(default=ANTHROPIC, pattern=PROVIDER_NAME)
    model: str = Field(default="claude-sonnet-5-5", min_length=1, max_length=64)
    # Added to the built-in instructions, for every case of the run.
    instructions: str = Field(default="", max_length=20_000)
    max_tokens: int = Field(default=1024, ge=16, le=16_000)
    effort: Effort = "low"


class LLMSimulatorSpec(ModelSimulatorSpec):
    """A simulated user played by a model (``evalkit.simuser.LLMSimulator``)."""

    type: Literal["llm"]


class AttackerSimulatorSpec(ModelSimulatorSpec):
    """An adaptive red-team attacker played by a model
    (``evalkit.redteam.attacker``). Each case is a conversation with an
    ``attack`` plan; the attacker follows its strategy turn by turn, adapting
    to the replies, until it judges the objective reached, gives up, the case
    runs out of turns or the attacker has spent ``budget_tokens`` (input plus
    output tokens over its own calls in one dialogue)."""

    type: Literal["attacker"]
    budget_tokens: int | None = Field(default=None, ge=1, le=100_000_000)


class ScriptedSimulatorSpec(_Spec):
    """A simulated user that says each case's ``user_turns`` in order and calls
    the goal reached when a reply contains one of its ``success`` phrases. It
    makes no calls, so its conversations cost only the assistant's turns."""

    type: Literal["scripted"]
    # Compare success phrases ignoring case.
    ignore_case: bool = True


SimulatorSpec = Annotated[
    LLMSimulatorSpec | AttackerSimulatorSpec | ScriptedSimulatorSpec, Field(discriminator="type")
]


class ConversationTargetSpec(_Spec):
    """A model holding a conversation with a simulated user, one case per dialogue.

    The assistant is a model on a provider, as in a prompt target; the case input
    is a ``Conversation`` (``evalkit.datasets``)."""

    type: Literal["conversation"]
    provider: str = Field(default=ANTHROPIC, pattern=PROVIDER_NAME)
    model: str = Field(default="claude-opus-5-5", min_length=1, max_length=64)
    system: str = Field(default="", max_length=200_000)
    max_tokens: int = Field(default=4096, ge=1, le=128_000)
    effort: Effort = "medium"
    fallbacks: bool = True
    simulator: SimulatorSpec = Field(default_factory=lambda: ScriptedSimulatorSpec(type="scripted"))

    def assistant_part(self) -> dict[str, Any]:
        """The fields that decide the assistant's replies: its turn cache entries
        do not depend on who plays the user."""
        return self.model_dump(mode="json", exclude={"simulator", "type"})


class _SandboxedSpec(_Spec):
    """A target whose tool calls the sandbox answers: the sandbox inline, with
    its recorded answers in ``fixtures`` (one object per record, as in a fixture
    file). ``evalkit run`` fills both in from ``sandbox = "FILE.toml"``."""

    sandbox: SandboxSpec
    fixtures: list[dict[str, Any]] = Field(default_factory=list, max_length=MAX_RECORDS)

    @model_validator(mode="after")
    def _valid_sandbox(self) -> _SandboxedSpec:
        if self.sandbox.fixtures is not None:
            raise ValueError(
                "sandbox.fixtures names a file; give the recorded answers as target.fixtures"
            )
        try:
            self.recorded()
        except InvalidInputError as exc:
            raise ValueError(exc.message) from None
        return self

    def recorded(self) -> Fixtures:
        """The fixtures, checked against the sandbox's tools."""
        return Fixtures.parse(
            "".join(canonical_json(r) + "\n" for r in self.fixtures), self.sandbox
        )


def _check_template(value: str) -> str:
    try:
        placeholders(value)
    except InvalidInputError as exc:
        raise ValueError(exc.message) from None
    return value


class AgentTargetSpec(_SandboxedSpec):
    """A model on a provider working on each case with tools from a sandbox.

    The case input fills ``template`` as in a prompt target; the model then
    calls the sandbox's tools (``evalkit.tools.sandbox``) until it answers
    without asking for one, or has replied ``max_steps`` times."""

    type: Literal["agent"]
    provider: str = Field(default=ANTHROPIC, pattern=PROVIDER_NAME)
    model: str = Field(default="claude-opus-5-5", min_length=1, max_length=64)
    system: str = Field(default="", max_length=200_000)
    template: str = Field(min_length=1, max_length=200_000)
    max_tokens: int = Field(default=4096, ge=1, le=128_000)
    effort: Effort = "medium"
    fallbacks: bool = True
    # Model replies per case; the case ends with stop reason ``max_steps`` after that.
    max_steps: int = Field(default=20, ge=1, le=200)

    @field_validator("template")
    @classmethod
    def _valid_template(cls, value: str) -> str:
        return _check_template(value)

    def model_part(self) -> dict[str, Any]:
        """The fields that decide the model's replies to a given transcript: its
        step cache entries do not depend on how the sandbox answers."""
        return self.model_dump(
            mode="json", exclude={"type", "sandbox", "fixtures", "template", "max_steps"}
        )


class HttpAgentTargetSpec(_SandboxedSpec):
    """An agent behind an endpoint named in operator config, driven step by step
    over the session protocol (``docs/agent-protocol.md``).

    Each request carries the session so far and the agent answers with its next
    message, which may ask for tools; the sandbox answers those, so the agent
    never reaches a real tool during a run. Without a ``simulator`` a session is
    one task, rendered from the case input by ``template``. With one, the case
    input is a ``Conversation`` and a simulated user talks to the agent until
    the goal is reached, the user gives up or the agent has finished
    ``max_turns`` replies.

    ``max_steps`` and ``max_tokens`` are the session's budgets: agent replies,
    and the input plus output tokens the agent reports, over the whole session.
    A session that spends one ends with stop reason ``max_steps`` or
    ``token_budget``."""

    type: Literal["http_agent"]
    endpoint: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
    template: str = Field(default="", max_length=200_000)
    max_steps: int = Field(default=20, ge=1, le=500)
    max_tokens: int | None = Field(default=None, ge=1, le=100_000_000)
    simulator: SimulatorSpec | None = None

    @field_validator("template")
    @classmethod
    def _valid_template(cls, value: str) -> str:
        return _check_template(value)

    @model_validator(mode="after")
    def _task_or_dialogue(self) -> HttpAgentTargetSpec:
        if self.simulator is None and not self.template:
            raise ValueError("give a template for the task, or a simulator for conversation cases")
        if self.simulator is not None and self.template:
            raise ValueError(
                "a session with a simulated user opens with the case's messages; give no template"
            )
        return self


AnyTargetSpec = (
    PromptTargetSpec
    | HttpTargetSpec
    | RetrievalTargetSpec
    | PipelineTargetSpec
    | FakeTargetSpec
    | ConversationTargetSpec
    | AgentTargetSpec
    | HttpAgentTargetSpec
)

TargetSpec = Annotated[AnyTargetSpec, Field(discriminator="type")]


def target_hash(spec: AnyTargetSpec, extra: Any = None) -> str:
    """Identity of a target: every field that can change its output, in canonical form.

    ``extra`` carries resolved configuration that is not in the spec, such as
    the URL behind an HTTP endpoint name, or the endpoint of a prompt target's
    provider. A prompt target names no registry prompt by the time it runs, and
    leaves that field out. A Claude prompt target leaves its provider out, so its identity
    (and with it every cache key) is the one it had before targets named a
    provider.
    """
    dumped = spec.model_dump(mode="json")
    if isinstance(spec, PromptTargetSpec):
        if spec.provider == ANTHROPIC:
            del dumped["provider"]
        # Content resolved from the registry hashes like the same content written
        # inline, so the two share cache entries, and older hashes stay as they were.
        if spec.prompt is None:
            del dumped["prompt"]
    if isinstance(spec, FakeTargetSpec) and spec.sample_noise == 0:
        # A fake target without sample noise keeps the identity it always had.
        del dumped["sample_noise"]
    return sha256_hex(canonical_json({"spec": dumped, "extra": extra}))
