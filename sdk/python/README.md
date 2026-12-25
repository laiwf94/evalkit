# evalkit-trace

A small tracing SDK for LLM applications that needs only the Python standard
library. It sends OpenTelemetry spans as OTLP/HTTP JSON, so it works with an
evalkit server's `POST /v1/traces` or with any OTLP collector. Model calls are
recorded with the GenAI semantic conventions, which evalkit's online
evaluators, drift monitors and trace promotion read.

```python
import anthropic
import evalkit_trace as et

et.configure("https://evalkit.example/v1/traces", token="...", service_name="support-bot")
client = et.wrap_anthropic(anthropic.Anthropic())


@et.trace(kind="server")
def answer(question: str) -> str:
    with et.span("retrieve") as s:
        s.set_attribute("retrieval.k", 5)
    reply = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=512,
        messages=[{"role": "user", "content": question}],
    )
    return reply.content[0].text
```

- `@et.trace` works on functions, coroutine functions, generator functions and
  async generator functions. `capture_args=True` and `capture_result=True`
  record the call's arguments and return value as JSON in `input.value` and
  `output.value`.
- `et.span(name)` is a context manager for `with` or `async with`. It makes
  the span current, records any exception that escapes it, and ends the span.
- The current span is kept in a `contextvars.ContextVar`, so each thread and
  asyncio task sees its own. To carry it into a thread pool, use
  `contextvars.copy_context().run`.
- `et.inject(headers)` and `et.extract(headers)` carry a trace between
  services in a W3C `traceparent` header.
- `et.wrap_anthropic(client)` traces `messages.create` (including
  `stream=True`) and `messages.stream`. `et.wrap_openai(client,
  provider=...)` traces `chat.completions.create` on any OpenAI-compatible
  client. Both work on sync and async clients.
- `et.flush()` sends everything that has ended. A shutdown runs at
  interpreter exit.

Without `configure`, the standard variables are read on first use:
`OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` (or `OTEL_EXPORTER_OTLP_ENDPOINT`),
`OTEL_EXPORTER_OTLP_TRACES_HEADERS`, `OTEL_SERVICE_NAME`,
`OTEL_RESOURCE_ATTRIBUTES`, `OTEL_TRACES_SAMPLER` with
`OTEL_TRACES_SAMPLER_ARG`, and `OTEL_BSP_*`. You can also set
`EVALKIT_TRACE_TOKEN`, `EVALKIT_PROJECT` (the evalkit project to store spans
in; `configure(project=...)` does the same), and
`EVALKIT_TRACE_CAPTURE_CONTENT=false` keeps prompts and completions out of spans. With no endpoint, tracing is off and adds well
under a microsecond per span.

Requires Python 3.12 or later. MIT licensed.
