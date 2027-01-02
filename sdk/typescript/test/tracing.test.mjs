import assert from "node:assert/strict";
import { setTimeout as delay } from "node:timers/promises";
import { test } from "node:test";
import { gunzipSync } from "node:zlib";

import {
  InMemoryExporter,
  OtlpHttpExporter,
  Tracer,
  anyValue,
  configure,
  currentSpan,
  extract,
  getTracer,
  inject,
  normalize,
  optionsFromEnv,
  sampled,
  trace,
} from "../dist/tracing.js";
import { json, recordedSleep, scriptedFetch } from "./fake.mjs";

// Reproducible ids: a counter's bytes.
function counterBytes() {
  let n = 0;
  return (size) => {
    n++;
    const out = new Uint8Array(size);
    out[size - 1] = n & 0xff;
    out[size - 2] = (n >> 8) & 0xff;
    return out;
  };
}

function tracer(options = {}) {
  const exporter = new InMemoryExporter();
  let t = 1_000n;
  const clock = () => (t += 10n);
  return { exporter, tracer: new Tracer({ exporter, clock, randomBytes: counterBytes(), delayMs: 60_000, ...options }) };
}

test("the current span follows await, timers and Promise.all", async () => {
  const { tracer: tr, exporter } = tracer();
  await tr.trace("root", async (root) => {
    assert.equal(tr.currentSpan(), root);
    await delay(1);
    assert.equal(tr.currentSpan(), root);
    await Promise.all(
      ["a", "b"].map((name) =>
        tr.trace(name, async (child) => {
          await delay(name === "a" ? 5 : 1);
          assert.equal(tr.currentSpan(), child);
          await tr.trace(`${name}.leaf`, () => undefined);
        }),
      ),
    );
    await new Promise((resolve) =>
      setTimeout(() => {
        assert.equal(tr.currentSpan(), root);
        resolve();
      }, 1),
    );
  });
  assert.equal(tr.currentSpan(), undefined);
  await tr.flush();
  const spans = exporter.spans;
  const byName = Object.fromEntries(spans.map((s) => [s.name, s]));
  assert.deepEqual(Object.keys(byName).sort(), ["a", "a.leaf", "b", "b.leaf", "root"]);
  const rootId = byName.root.spanId;
  assert.equal(byName.root.parentSpanId, undefined);
  assert.equal(byName.a.parentSpanId, rootId);
  assert.equal(byName.b.parentSpanId, rootId);
  assert.equal(byName["a.leaf"].parentSpanId, byName.a.spanId);
  assert.equal(byName["b.leaf"].parentSpanId, byName.b.spanId);
  assert.ok(spans.every((s) => s.traceId === byName.root.traceId));
  // b finished before a though it started after.
  assert.ok(spans.findIndex((s) => s.name === "b") < spans.findIndex((s) => s.name === "a"));
});

test("sibling requests running at once keep separate traces", async () => {
  const { tracer: tr, exporter } = tracer();
  const handle = (id) =>
    tr.trace(`request ${id}`, async () => {
      await delay(3 - id);
      await tr.trace(`db ${id}`, async () => delay(id));
    });
  await Promise.all([0, 1, 2].map(handle));
  await tr.flush();
  const spans = exporter.spans;
  for (const id of [0, 1, 2]) {
    const req = spans.find((s) => s.name === `request ${id}`);
    const db = spans.find((s) => s.name === `db ${id}`);
    assert.equal(db.parentSpanId, req.spanId);
    assert.equal(db.traceId, req.traceId);
  }
  assert.equal(new Set(spans.map((s) => s.traceId)).size, 3);
});

test("a throw or rejection is recorded, sets error and propagates", async () => {
  const { tracer: tr, exporter } = tracer();
  assert.throws(() => tr.trace("sync", () => { throw new TypeError("bad input"); }), TypeError);
  await assert.rejects(tr.trace("async", async () => { throw new RangeError("too far"); }), RangeError);
  await assert.rejects(tr.trace("value", () => Promise.reject("plain")), (e) => e === "plain");
  await tr.flush();
  const [sync, asyncSpan, value] = exporter.spans;
  assert.deepEqual(sync.status, { code: 2, message: "bad input" });
  assert.equal(sync.events[0].name, "exception");
  const attrs = Object.fromEntries(sync.events[0].attributes.map((a) => [a.key, a.value]));
  assert.deepEqual(attrs["exception.type"], { stringValue: "TypeError" });
  assert.deepEqual(attrs["exception.escaped"], { boolValue: true });
  assert.match(attrs["exception.stacktrace"].stringValue, /bad input/);
  assert.deepEqual(asyncSpan.status, { code: 2, message: "too far" });
  assert.deepEqual(value.status, { code: 2, message: "plain" });
});

test("trace returns the function's value, sync or async", async () => {
  const { tracer: tr } = tracer();
  assert.equal(tr.trace("s", () => 42), 42);
  assert.equal(await tr.trace("a", async () => "x"), "x");
  const wrapped = tr.wrap("add", (a, b) => a + b, { kind: "client" });
  assert.equal(wrapped(2, 3), 5);
});

test("spans encode as OTLP JSON with kinds, times, attributes, events and links", async () => {
  const { tracer: tr, exporter } = tracer({ serviceName: "support-bot", resource: { "deployment.environment": "test" } });
  const span = tr.startSpan("chat", { kind: "client", attributes: { "gen_ai.request.model": "claude-haiku-5-5" } });
  span.setAttributes({ count: 3, ratio: 0.5, ok: true, tags: ["a", "b"], nested: { k: 1 }, big: 2n ** 70n, gone: null });
  span.addEvent("retry", { attempt: 1 }, 5_000n);
  span.addLink({ traceId: "a".repeat(32), spanId: "b".repeat(16), sampled: true }, { reason: "batch" });
  span.setStatus("ok");
  span.setStatus("error", "ignored after ok");
  span.updateName("chat claude");
  span.end(9_000n);
  span.setAttribute("late", 1);
  span.end(10_000n);
  await tr.flush();
  const [request] = exporter.requests;
  const resource = Object.fromEntries(request.resourceSpans[0].resource.attributes.map((a) => [a.key, a.value]));
  assert.deepEqual(resource["service.name"], { stringValue: "support-bot" });
  assert.deepEqual(resource["telemetry.sdk.language"], { stringValue: "nodejs" });
  assert.deepEqual(resource["deployment.environment"], { stringValue: "test" });
  assert.equal(request.resourceSpans[0].scopeSpans[0].scope.name, "evalkit-trace");
  const [out] = exporter.spans;
  assert.equal(out.name, "chat claude");
  assert.equal(out.kind, 3);
  assert.equal(out.endTimeUnixNano, "9000");
  assert.match(out.traceId, /^[0-9a-f]{32}$/);
  assert.match(out.spanId, /^[0-9a-f]{16}$/);
  const attrs = Object.fromEntries(out.attributes.map((a) => [a.key, a.value]));
  assert.deepEqual(attrs.count, { intValue: "3" });
  assert.deepEqual(attrs.ratio, { doubleValue: 0.5 });
  assert.deepEqual(attrs.ok, { boolValue: true });
  assert.deepEqual(attrs.tags, { arrayValue: { values: [{ stringValue: "a" }, { stringValue: "b" }] } });
  assert.deepEqual(attrs.nested, { kvlistValue: { values: [{ key: "k", value: { intValue: "1" } }] } });
  assert.deepEqual(attrs.big, { stringValue: (2n ** 70n).toString() });
  assert.equal(attrs.gone, undefined);
  assert.equal(attrs.late, undefined);
  assert.deepEqual(out.events, [{ timeUnixNano: "5000", name: "retry", attributes: [{ key: "attempt", value: { intValue: "1" } }] }]);
  assert.deepEqual(out.links[0].attributes, [{ key: "reason", value: { stringValue: "batch" } }]);
  assert.deepEqual(out.status, { code: 1 });
});

test("values are copied and bounded as they are set", async () => {
  const limits = { maxAttributes: 2, maxEvents: 1, maxString: 20, maxItems: 2 };
  const { tracer: tr, exporter } = tracer({ limits });
  const list = ["x", "y", "z"];
  const span = tr.startSpan("s");
  span.setAttribute("list", list);
  list.push("later");
  span.setAttribute("text", "a".repeat(50));
  span.setAttribute("third", 1);
  span.setAttribute("text", "short");
  span.addEvent("one");
  span.addEvent("two");
  span.end(span.startNs - 5n);
  await tr.flush();
  const [out] = exporter.spans;
  const attrs = Object.fromEntries(out.attributes.map((a) => [a.key, a.value]));
  assert.deepEqual(attrs.list, { arrayValue: { values: [{ stringValue: "x" }, { stringValue: "y" }] } });
  assert.deepEqual(attrs.text, { stringValue: "short" });
  assert.equal(out.droppedAttributesCount, 1);
  assert.equal(out.droppedEventsCount, 1);
  assert.equal(out.endTimeUnixNano, out.startTimeUnixNano, "an end before the start is clamped");
  assert.equal(normalize("b".repeat(30), { ...limits, maxString: 20 }), "bbbbbbbb…[truncated]");
});

test("normalize and anyValue cover every kind of value", () => {
  const circular = {};
  let node = circular;
  for (let i = 0; i < 12; i++) {
    node.next = {};
    node = node.next;
  }
  assert.equal(typeof JSON.stringify(normalize(circular)), "string");
  assert.deepEqual(normalize(new Map([["k", new Set([1])]])), { k: [1] });
  assert.equal(normalize(new Date("2027-01-02T00:00:00Z")), "2027-01-02T00:00:00.000Z");
  assert.equal(normalize(Symbol("s")), "Symbol(s)");
  assert.deepEqual(anyValue(new Uint8Array([1, 2, 255])), { bytesValue: "AQL/" });
  assert.deepEqual(anyValue(Number.NaN), { doubleValue: "NaN" });
  assert.deepEqual(anyValue(-Infinity), { doubleValue: "-Infinity" });
  assert.deepEqual(anyValue(2 ** 60), { doubleValue: 2 ** 60 });
  assert.deepEqual(anyValue(12n), { intValue: "12" });
  assert.deepEqual(anyValue([1, undefined]), { arrayValue: { values: [{ intValue: "1" }] } });
});

test("sampling keeps whole traces at the receiver's rule", async () => {
  // The low 56 bits against rate * 2^56: the Python SDK's and the receiver's rule.
  const id = (low) => "f".repeat(18) + low.toString(16).padStart(14, "0");
  const half = 2n ** 55n;
  assert.equal(sampled(id(half - 1n), 0.5), true);
  assert.equal(sampled(id(half), 0.5), false);
  assert.equal(sampled(id(0n), 0), false);
  assert.equal(sampled(id(2n ** 56n - 1n), 1), true);
  assert.equal(sampled(id(0n), 1e-17), true, "0 is below any positive threshold");
  assert.equal(sampled(id(1n), 1e-17), false, "1 is not below 2^56 * 1e-17 = 0.72");
  assert.equal(sampled(id(720575940379279n), 0.01), true);
  assert.equal(sampled(id(720575940379280n), 0.01), false, "2^56 * 0.01 = 720575940379279.36");

  // A queue big enough for the whole synchronous burst.
  const { tracer: tr, exporter } = tracer({ sampleRate: 0.25, randomBytes: undefined, maxQueue: 10_000 });
  let kept = 0;
  const n = 4000;
  for (let i = 0; i < n; i++) {
    tr.trace("root", (root) => {
      if (root.recording) {
        kept++;
      }
      tr.trace("child", (child) => assert.equal(child.recording, root.recording));
    });
  }
  await tr.flush();
  const sd = Math.sqrt(n * 0.25 * 0.75);
  assert.ok(Math.abs(kept - n * 0.25) < 4 * sd, `kept ${kept} of ${n}`);
  assert.equal(exporter.spans.length, kept * 2);
  assert.equal(tr.stats().started, kept * 2);
});

test("traceparent is injected and extracted, and a remote parent is followed", async () => {
  const { tracer: tr, exporter } = tracer();
  const headers = {};
  tr.trace("outgoing", (span) => {
    inject(headers, span);
    assert.equal(headers.traceparent, `00-${span.traceId}-${span.spanId}-01`);
  });
  const parent = extract({ TraceParent: headers.traceparent });
  assert.equal(parent.remote, true);
  tr.trace("incoming", () => undefined, { parent, kind: "server" });
  await tr.flush();
  const [out, incoming] = exporter.spans;
  assert.equal(incoming.traceId, out.traceId);
  assert.equal(incoming.parentSpanId, out.spanId);

  const unsampled = extract(new Headers({ traceparent: `00-${"1".repeat(32)}-${"2".repeat(16)}-00` }));
  assert.equal(unsampled.sampled, false);
  const child = tr.startSpan("x", { parent: unsampled });
  assert.equal(child.recording, false);
  assert.equal(child.traceId, "1".repeat(32));
  const carried = {};
  inject(carried, child);
  assert.equal(carried.traceparent, `00-${"1".repeat(32)}-${child.spanId}-00`);

  assert.equal(extract({}), undefined);
  assert.equal(extract({ traceparent: ["00-" + "a".repeat(32) + "-" + "b".repeat(16) + "-01"] }).traceId, "a".repeat(32));
  for (const bad of [
    "junk",
    `ff-${"a".repeat(32)}-${"b".repeat(16)}-01`,
    `00-${"a".repeat(32)}-${"b".repeat(16)}-01-extra`,
    `00-${"0".repeat(32)}-${"b".repeat(16)}-01`,
    `00-${"a".repeat(32)}-${"0".repeat(16)}-01`,
  ]) {
    assert.equal(extract({ traceparent: bad }), undefined, bad);
  }
  assert.equal(extract({ traceparent: `01-${"a".repeat(32)}-${"b".repeat(16)}-01-future` }).traceId, "a".repeat(32));
  const none = {};
  inject(none, undefined);
  assert.deepEqual(none, {});
});

test("a new trace can be forced with parent null", () => {
  const { tracer: tr } = tracer();
  tr.trace("outer", (outer) => {
    const inner = tr.startSpan("fresh", { parent: null });
    assert.notEqual(inner.traceId, outer.traceId);
    assert.equal(inner.parentSpanId, undefined);
    inner.end();
  });
});

test("without an exporter tracing is off but context still propagates", () => {
  const off = new Tracer({});
  assert.equal(off.enabled, false);
  const span = off.startSpan("x");
  assert.equal(span.recording, false);
  assert.equal(off.currentSpan(), undefined);
  const headers = {};
  off.trace("y", (s) => inject(headers, s));
  assert.deepEqual(headers, {});
  const remote = { traceId: "c".repeat(32), spanId: "d".repeat(16), sampled: true };
  const child = off.startSpan("z", { parent: remote });
  assert.equal(child.traceId, remote.traceId);
  assert.equal(child.setAttribute("a", 1).addEvent("e").recordException(new Error("x")).setStatus("ok").updateName("n"), child);
  child.end();
});

test("spans are sent in batches when full or after the delay", async () => {
  const sizes = (exporter) => exporter.requests.map((r) => r.resourceSpans[0].scopeSpans[0].spans.length);
  const full = tracer({ maxBatch: 3, delayMs: 60_000 });
  for (let i = 0; i < 7; i++) {
    full.tracer.trace(`s${i}`, () => undefined);
  }
  await delay(5);
  // A full batch starts an export, which takes everything queued by then, at most maxBatch at a time.
  assert.deepEqual(sizes(full.exporter), [3, 3, 1]);

  const timed = tracer({ maxBatch: 100, delayMs: 20 });
  timed.tracer.trace("a", () => undefined);
  timed.tracer.trace("b", () => undefined);
  await delay(5);
  assert.deepEqual(sizes(timed.exporter), [], "nothing is sent before the delay");
  await delay(40);
  assert.deepEqual(sizes(timed.exporter), [2]);
  assert.equal(timed.tracer.stats().exported, 2);
});

test("a full queue drops new spans and counts them instead of blocking", async () => {
  let release;
  const gate = new Promise((resolve) => (release = resolve));
  const requests = [];
  const slow = {
    async export(request) {
      requests.push(request);
      await gate;
      return { ok: true, rejected: 0, message: "" };
    },
  };
  const tr = new Tracer({ exporter: slow, maxQueue: 4, maxBatch: 2, delayMs: 60_000 });
  for (let i = 0; i < 10; i++) {
    tr.trace(`s${i}`, () => undefined);
  }
  assert.ok(tr.stats().dropped > 0);
  assert.ok(tr.stats().queued <= 4);
  release();
  await tr.flush();
  const stats = tr.stats();
  assert.equal(stats.exported + stats.dropped, 10);
  assert.equal(stats.queued, 0);
});

test("failed and partly refused exports are counted", async () => {
  let call = 0;
  const flaky = {
    async export() {
      call++;
      return call === 1 ? { ok: false, rejected: 0, message: "down" } : { ok: true, rejected: 1, message: "too old" };
    },
  };
  const tr = new Tracer({ exporter: flaky, delayMs: 60_000 });
  tr.trace("a", () => undefined);
  await tr.flush();
  tr.trace("b", () => undefined);
  tr.trace("c", () => undefined);
  await tr.flush();
  assert.deepEqual(tr.stats(), { started: 3, exported: 1, dropped: 1, rejected: 1, failedExports: 1, queued: 0 });
});

test("shutdown flushes, then drops later spans", async () => {
  const { tracer: tr, exporter } = tracer();
  tr.trace("before", () => undefined);
  await tr.shutdown();
  assert.equal(exporter.spans.length, 1);
  assert.equal(tr.enabled, false);
  tr.startSpan("after").end();
  await tr.shutdown();
  assert.equal(exporter.spans.length, 1);
});

test("shutdown gives up on an export that never returns", async () => {
  let stopped = false;
  const stuck = {
    export: () => new Promise((resolve) => {
      const alive = setInterval(() => {
        if (stopped) {
          clearInterval(alive);
          resolve({ ok: false, rejected: 0, message: "shut down" });
        }
      }, 5);
    }),
    shutdown: () => {
      stopped = true;
    },
  };
  const tr = new Tracer({ exporter: stuck });
  tr.trace("x", () => undefined);
  const started = Date.now();
  await tr.shutdown(30);
  assert.ok(Date.now() - started < 2000);
  assert.equal(stopped, true);
});

test("the OTLP exporter posts gzipped JSON with the token and reads partial success", async () => {
  const fake = scriptedFetch([json({ partialSuccess: { rejectedSpans: "1", errorMessage: "span too old" } })]);
  const exporter = new OtlpHttpExporter("http://evalkit.test/v1/traces", { token: "trace-token", project: "p1", fetch: fake.fetch });
  const tr = new Tracer({ exporter, delayMs: 60_000 });
  tr.trace("a", () => undefined);
  tr.trace("b", () => undefined);
  await tr.flush();
  const [call] = fake.calls;
  assert.equal(call.url, "http://evalkit.test/v1/traces");
  assert.equal(call.headers.Authorization, "Bearer trace-token");
  assert.equal(call.headers["Evalkit-Project"], "p1");
  assert.equal(call.headers["Content-Encoding"], "gzip");
  assert.equal(call.headers["Content-Type"], "application/json");
  const body = JSON.parse(gunzipSync(call.init.body).toString());
  assert.equal(body.resourceSpans[0].scopeSpans[0].spans.length, 2);
  assert.deepEqual(tr.stats(), { started: 2, exported: 1, dropped: 0, rejected: 1, failedExports: 0, queued: 0 });
});

test("the OTLP exporter retries what is retryable and reports what is not", async () => {
  const slept = recordedSleep();
  const fake = scriptedFetch([{ status: 502, body: "" }, { status: 429, body: "", headers: { "retry-after": "1" } }, { status: 200, body: "" }]);
  const exporter = new OtlpHttpExporter("http://evalkit.test/v1/traces", { compress: false, fetch: fake.fetch, sleep: slept.sleep });
  assert.deepEqual(await exporter.export({ resourceSpans: [] }), { ok: true, rejected: 0, message: "" });
  assert.equal(fake.calls.length, 3);
  assert.equal(fake.calls[0].headers["Content-Encoding"], undefined);
  assert.equal(fake.calls[0].init.body, '{"resourceSpans":[]}');
  assert.ok(slept.waits[1] >= 1000);

  const refused = scriptedFetch([{ status: 400, body: JSON.stringify({ error: { code: "invalid_argument", message: "bad span" } }), headers: { "content-type": "application/json" } }]);
  const strict = new OtlpHttpExporter("http://evalkit.test/v1/traces", { fetch: refused.fetch });
  const result = await strict.export({ resourceSpans: [] });
  assert.equal(result.ok, false);
  assert.match(result.message, /bad span/);

  assert.throws(() => new OtlpHttpExporter("evalkit.test/v1/traces"), RangeError);
});

test("options come from the OpenTelemetry variables", () => {
  assert.deepEqual(optionsFromEnv({ OTEL_SDK_DISABLED: "true", OTEL_EXPORTER_OTLP_ENDPOINT: "http://x" }), {});
  const opts = optionsFromEnv({
    OTEL_EXPORTER_OTLP_ENDPOINT: "http://collector:4318/",
    OTEL_EXPORTER_OTLP_HEADERS: "x-team=a%20b,broken",
    OTEL_SERVICE_NAME: "svc",
    OTEL_RESOURCE_ATTRIBUTES: "deployment.environment=prod",
    OTEL_TRACES_SAMPLER: "parentbased_traceidratio",
    OTEL_TRACES_SAMPLER_ARG: "0.1",
    OTEL_BSP_MAX_QUEUE_SIZE: "100",
    OTEL_BSP_MAX_EXPORT_BATCH_SIZE: "10",
    OTEL_BSP_SCHEDULE_DELAY: "250",
    EVALKIT_TRACE_TOKEN: "tok",
    EVALKIT_PROJECT: "proj",
    EVALKIT_TRACE_CAPTURE_CONTENT: "false",
  });
  assert.equal(opts.endpoint, "http://collector:4318/v1/traces");
  assert.deepEqual(opts.headers, { "x-team": "a b" });
  assert.equal(opts.serviceName, "svc");
  assert.deepEqual(opts.resource, { "deployment.environment": "prod" });
  assert.equal(opts.sampleRate, 0.1);
  assert.equal(opts.maxQueue, 100);
  assert.equal(opts.maxBatch, 10);
  assert.equal(opts.delayMs, 250);
  assert.equal(opts.token, "tok");
  assert.equal(opts.project, "proj");
  assert.equal(opts.captureContent, false);
  assert.equal(optionsFromEnv({ OTEL_EXPORTER_OTLP_TRACES_ENDPOINT: "http://a/t", OTEL_EXPORTER_OTLP_ENDPOINT: "http://b" }).endpoint, "http://a/t");
  assert.equal(optionsFromEnv({ OTEL_TRACES_SAMPLER: "always_off" }).sampleRate, 0);
  assert.equal(optionsFromEnv({}).endpoint, undefined);
  assert.throws(() => optionsFromEnv({ OTEL_TRACES_SAMPLER: "traceidratio", OTEL_TRACES_SAMPLER_ARG: "2" }), RangeError);
  assert.throws(() => optionsFromEnv({ OTEL_BSP_MAX_QUEUE_SIZE: "0" }), RangeError);
});

test("bad tracer options are refused", () => {
  assert.throws(() => new Tracer({ sampleRate: 1.5 }), RangeError);
  assert.throws(() => new Tracer({ maxQueue: 0 }), RangeError);
  assert.throws(() => new Tracer({ maxBatch: 2.5 }), RangeError);
});

test("the process tracer is configured once and replaced by configure", async () => {
  const first = getTracer();
  assert.equal(getTracer(), first);
  const exporter = new InMemoryExporter();
  const configured = configure({ exporter, delayMs: 60_000 });
  assert.notEqual(configured, first);
  await trace("top", async () => {
    assert.equal(currentSpan().recording, true);
  });
  await configured.flush();
  assert.equal(exporter.spans[0].name, "top");
  await configured.shutdown();
});
