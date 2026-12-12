"""evalkit_trace: a small, standard-library-only tracing SDK for LLM applications.

It sends OpenTelemetry spans in the OTLP/HTTP JSON encoding, so it works with
the evalkit server's ``POST /v1/traces`` or any OTLP collector, and records
model calls with the GenAI semantic conventions that evalkit's online
evaluators, drift monitors and trace promotion read::

    import anthropic
    import evalkit_trace as et

    et.configure("https://evalkit.example/v1/traces", token="...", service_name="support-bot")
    client = et.wrap_anthropic(anthropic.Anthropic())

    @et.trace
    def answer(question: str) -> str:
        with et.span("retrieve") as s:
            s.set_attribute("retrieval.k", 5)
        reply = client.messages.create(model="claude-haiku-5-5", max_tokens=512,
                                       messages=[{"role": "user", "content": question}])
        return reply.content[0].text

Without ``configure`` the standard ``OTEL_*`` variables are read on first use
(see ``from_env``); with no endpoint configured, tracing is off and costs
almost nothing.
"""

from evalkit_trace.export import (
    BatchProcessor,
    Exporter,
    ExportResult,
    InMemoryExporter,
    OtlpHttpExporter,
    Stats,
)
from evalkit_trace.spans import Limits, NonRecordingSpan, Span, SpanContext
from evalkit_trace.tracer import (
    VERSION,
    SpanScope,
    Tracer,
    configure,
    current_span,
    extract,
    flush,
    from_env,
    get_tracer,
    inject,
    sampled,
    shutdown,
    span,
    trace,
)
from evalkit_trace.wrappers import wrap_anthropic, wrap_openai

__version__ = VERSION

__all__ = [
    "VERSION",
    "BatchProcessor",
    "ExportResult",
    "Exporter",
    "InMemoryExporter",
    "Limits",
    "NonRecordingSpan",
    "OtlpHttpExporter",
    "Span",
    "SpanContext",
    "SpanScope",
    "Stats",
    "Tracer",
    "__version__",
    "configure",
    "current_span",
    "extract",
    "flush",
    "from_env",
    "get_tracer",
    "inject",
    "sampled",
    "shutdown",
    "span",
    "trace",
    "wrap_anthropic",
    "wrap_openai",
]
