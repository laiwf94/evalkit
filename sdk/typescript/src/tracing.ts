/**
 * Tracing for Node services, with no dependencies: spans follow the current
 * async context through `await`, callbacks and `Promise.all` by way of
 * `AsyncLocalStorage`, and are sent to evalkit's OTLP/HTTP JSON receiver
 * (`POST /v1/traces`) in gzipped batches.
 *
 * It mirrors the Python SDK (`sdk/python/evalkit_trace`): the same span
 * encoding, the same per-trace sampling rule as the receiver (the low 56
 * bits of the trace id against `sampleRate * 2^56`, so a kept trace is whole),
 * W3C `traceparent` propagation, and a bounded queue that drops and counts
 * spans rather than block the application or grow without bound when the
 * receiver is unreachable.
 *
 * ```ts
 * import { configure, trace } from "@evalkit/client/tracing";
 * configure({ endpoint: "https://evalkit.internal/v1/traces", token, serviceName: "support-bot" });
 * const answer = (q: string) => trace("answer", async (span) => {
 *   span.setAttribute("question.length", q.length);
 *   return await callModel(q);
 * }, { kind: "server" });
 * ```
 */

import { AsyncLocalStorage } from "node:async_hooks";
import { randomBytes } from "node:crypto";
import { gzipSync } from "node:zlib";

import { HttpClient, VERSION, type FetchLike } from "./http.js";

export type SpanKind = "internal" | "server" | "client" | "producer" | "consumer";
export type SpanStatus = "unset" | "ok" | "error";
export type AttributeValue = unknown;

const KINDS: Record<SpanKind, number> = { internal: 1, server: 2, client: 3, producer: 4, consumer: 5 };
const STATUSES: Record<SpanStatus, number> = { unset: 0, ok: 1, error: 2 };
const TRUNCATED = "…[truncated]";
const MAX_DEPTH = 8;
const INT64_MIN = -(2n ** 63n);
const INT64_MAX = 2n ** 63n - 1n;
const TRACEPARENT = /^([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})(-.*)?$/;

export interface SpanContext {
  traceId: string;
  spanId: string;
  sampled: boolean;
  remote?: boolean;
}

export interface Limits {
  maxAttributes: number;
  maxEvents: number;
  maxLinks: number;
  maxString: number;
  maxItems: number;
}

export const DEFAULT_LIMITS: Readonly<Limits> = {
  maxAttributes: 128,
  maxEvents: 128,
  maxLinks: 128,
  maxString: 64 * 1024,
  maxItems: 1000,
};

/** Whether a trace is kept at `rate`: the evalkit receiver's rule. */
export function sampled(traceId: string, rate: number): boolean {
  if (rate >= 1) {
    return true;
  }
  if (rate <= 0) {
    return false;
  }
  const low = BigInt(`0x${traceId.slice(-14)}`);
  // An integer is below the double rate * 2^56 exactly when it is below its
  // ceiling: the same comparison Python makes between an int and a float.
  return low < BigInt(Math.ceil(rate * 2 ** 56));
}

function clip(text: string, limit: number): string {
  if (text.length <= limit) {
    return text;
  }
  return text.slice(0, Math.max(limit - TRUNCATED.length, 0)) + TRUNCATED;
}

/** A value safe to keep on a span: copied, bounded and encodable. */
export function normalize(value: unknown, limits: Limits = DEFAULT_LIMITS, depth = 0): unknown {
  if (value === null || value === undefined) {
    return undefined;
  }
  switch (typeof value) {
    case "boolean":
    case "number":
    case "bigint":
      return value;
    case "string":
      return clip(value, limits.maxString);
    case "function":
    case "symbol":
      return clip(String(value), limits.maxString);
  }
  if (value instanceof Uint8Array) {
    return value.slice(0, limits.maxString);
  }
  if (value instanceof Date) {
    return value.toISOString();
  }
  if (depth >= MAX_DEPTH) {
    return clip(String(value), limits.maxString);
  }
  if (Array.isArray(value) || value instanceof Set) {
    const out: unknown[] = [];
    for (const item of value) {
      if (out.length >= limits.maxItems) {
        break;
      }
      out.push(normalize(item, limits, depth + 1));
    }
    return out;
  }
  const entries = value instanceof Map ? [...value.entries()] : Object.entries(value as object);
  const out: Record<string, unknown> = {};
  for (const [i, [key, item]] of entries.entries()) {
    if (i >= limits.maxItems) {
      break;
    }
    out[clip(String(key), 256)] = normalize(item, limits, depth + 1);
  }
  return out;
}

/** The OTLP/JSON `AnyValue` of a normalised value. */
export function anyValue(value: unknown): Record<string, unknown> {
  if (typeof value === "boolean") {
    return { boolValue: value };
  }
  if (typeof value === "bigint") {
    return value >= INT64_MIN && value <= INT64_MAX ? { intValue: value.toString() } : { stringValue: value.toString() };
  }
  if (typeof value === "number") {
    if (Number.isNaN(value)) {
      return { doubleValue: "NaN" };
    }
    if (!Number.isFinite(value)) {
      return { doubleValue: value > 0 ? "Infinity" : "-Infinity" };
    }
    return Number.isSafeInteger(value) ? { intValue: String(value) } : { doubleValue: value };
  }
  if (typeof value === "string") {
    return { stringValue: value };
  }
  if (value instanceof Uint8Array) {
    return { bytesValue: Buffer.from(value).toString("base64") };
  }
  if (Array.isArray(value)) {
    return { arrayValue: { values: value.filter((v) => v !== undefined).map(anyValue) } };
  }
  if (value !== null && typeof value === "object") {
    return { kvlistValue: { values: keyValues(value as Record<string, unknown>) } };
  }
  return { stringValue: String(value) };
}

export function keyValues(attributes: Record<string, unknown>): Array<{ key: string; value: Record<string, unknown> }> {
  return Object.entries(attributes)
    .filter(([, v]) => v !== undefined && v !== null)
    .map(([key, v]) => ({ key, value: anyValue(v) }));
}

interface SpanEvent {
  name: string;
  timeNs: bigint;
  attributes: Record<string, unknown>;
}

/** Unix time in nanoseconds, with sub-millisecond precision. */
export function nowNs(): bigint {
  const ms = performance.timeOrigin + performance.now();
  return BigInt(Math.floor(ms)) * 1_000_000n + BigInt(Math.floor((ms % 1) * 1e6));
}

/** One timed operation. Every method does nothing once the span has ended. */
export class Span {
  readonly recording = true;
  readonly traceId: string;
  readonly spanId: string;
  readonly parentSpanId: string | undefined;
  readonly kind: SpanKind;
  readonly startNs: bigint;
  name: string;
  endNs: bigint | undefined;
  status: SpanStatus = "unset";
  statusMessage = "";
  readonly attributes: Record<string, unknown> = {};
  readonly events: SpanEvent[] = [];
  readonly links: Array<{ context: SpanContext; attributes: Record<string, unknown> }> = [];
  droppedAttributes = 0;
  droppedEvents = 0;
  readonly #tracer: Tracer;

  constructor(
    tracer: Tracer,
    name: string,
    context: SpanContext,
    parentSpanId: string | undefined,
    kind: SpanKind,
    startNs: bigint,
  ) {
    this.#tracer = tracer;
    this.name = name;
    this.traceId = context.traceId;
    this.spanId = context.spanId;
    this.parentSpanId = parentSpanId;
    this.kind = kind;
    this.startNs = startNs;
  }

  get context(): SpanContext {
    return { traceId: this.traceId, spanId: this.spanId, sampled: true };
  }

  get ended(): boolean {
    return this.endNs !== undefined;
  }

  setAttribute(key: string, value: AttributeValue): this {
    if (this.ended) {
      return this;
    }
    const limits = this.#tracer.limits;
    if (!(key in this.attributes) && Object.keys(this.attributes).length >= limits.maxAttributes) {
      this.droppedAttributes++;
      return this;
    }
    const normal = normalize(value, limits);
    if (normal === undefined) {
      delete this.attributes[key];
    } else {
      this.attributes[key] = normal;
    }
    return this;
  }

  setAttributes(attributes: Record<string, AttributeValue>): this {
    for (const [key, value] of Object.entries(attributes)) {
      this.setAttribute(key, value);
    }
    return this;
  }

  addEvent(name: string, attributes: Record<string, AttributeValue> = {}, timeNs?: bigint): this {
    if (this.ended) {
      return this;
    }
    if (this.events.length >= this.#tracer.limits.maxEvents) {
      this.droppedEvents++;
      return this;
    }
    const normal = normalize(attributes, this.#tracer.limits) as Record<string, unknown>;
    this.events.push({ name, timeNs: timeNs ?? this.#tracer.clock(), attributes: normal });
    return this;
  }

  addLink(context: SpanContext, attributes: Record<string, AttributeValue> = {}): this {
    if (!this.ended && this.links.length < this.#tracer.limits.maxLinks) {
      this.links.push({ context, attributes: normalize(attributes, this.#tracer.limits) as Record<string, unknown> });
    }
    return this;
  }

  /** An `exception` event with the error's type, message and stack, as OpenTelemetry names them. */
  recordException(error: unknown, escaped = false): this {
    const err = error instanceof Error ? error : new Error(String(error));
    return this.addEvent("exception", {
      "exception.type": err.name,
      "exception.message": err.message,
      "exception.stacktrace": err.stack ?? "",
      "exception.escaped": escaped,
    });
  }

  setStatus(status: SpanStatus, message = ""): this {
    // An explicit ok is final; unset never overrides anything.
    if (this.ended || this.status === "ok" || status === "unset") {
      return this;
    }
    this.status = status;
    this.statusMessage = status === "error" ? message : "";
    return this;
  }

  updateName(name: string): this {
    if (!this.ended) {
      this.name = name;
    }
    return this;
  }

  /** Finish the span and queue it for export. Later calls do nothing. */
  end(endNs?: bigint): void {
    if (this.ended) {
      return;
    }
    const at = endNs ?? this.#tracer.clock();
    this.endNs = at < this.startNs ? this.startNs : at;
    this.#tracer.finished(this);
  }

  /** This span in the OTLP/JSON encoding. */
  toOtlp(): Record<string, unknown> {
    const out: Record<string, unknown> = {
      traceId: this.traceId,
      spanId: this.spanId,
      name: this.name,
      kind: KINDS[this.kind],
      startTimeUnixNano: this.startNs.toString(),
      endTimeUnixNano: (this.endNs ?? this.startNs).toString(),
      attributes: keyValues(this.attributes),
    };
    if (this.parentSpanId) {
      out.parentSpanId = this.parentSpanId;
    }
    if (this.droppedAttributes) {
      out.droppedAttributesCount = this.droppedAttributes;
    }
    if (this.events.length) {
      out.events = this.events.map((e) => ({
        timeUnixNano: e.timeNs.toString(),
        name: e.name,
        attributes: keyValues(e.attributes),
      }));
    }
    if (this.droppedEvents) {
      out.droppedEventsCount = this.droppedEvents;
    }
    if (this.links.length) {
      out.links = this.links.map((l) => ({
        traceId: l.context.traceId,
        spanId: l.context.spanId,
        attributes: keyValues(l.attributes),
      }));
    }
    if (this.status !== "unset") {
      out.status = this.statusMessage
        ? { code: STATUSES[this.status], message: this.statusMessage }
        : { code: STATUSES[this.status] };
    }
    return out;
  }
}

/** A span that is not sampled: it carries ids so context still propagates, and records nothing. */
export class NonRecordingSpan {
  readonly recording = false;
  readonly ended = false;
  readonly #context: SpanContext;

  constructor(context: SpanContext) {
    this.#context = context;
  }

  get context(): SpanContext {
    return this.#context;
  }
  get traceId(): string {
    return this.#context.traceId;
  }
  get spanId(): string {
    return this.#context.spanId;
  }
  setAttribute(_key: string, _value: AttributeValue): this {
    return this;
  }
  setAttributes(_attributes: Record<string, AttributeValue>): this {
    return this;
  }
  addEvent(_name: string, _attributes?: Record<string, AttributeValue>, _timeNs?: bigint): this {
    return this;
  }
  addLink(_context: SpanContext, _attributes?: Record<string, AttributeValue>): this {
    return this;
  }
  recordException(_error: unknown, _escaped?: boolean): this {
    return this;
  }
  setStatus(_status: SpanStatus, _message?: string): this {
    return this;
  }
  updateName(_name: string): this {
    return this;
  }
  end(_endNs?: bigint): void {}
}

export type AnySpan = Span | NonRecordingSpan;

const OFF = new NonRecordingSpan({ traceId: "0".repeat(32), spanId: "0".repeat(16), sampled: false });

/** What an exporter reports for one batch. */
export interface ExportResult {
  ok: boolean;
  rejected: number;
  message: string;
}

export interface Exporter {
  export(request: Record<string, unknown>): Promise<ExportResult>;
  shutdown?(): void;
}

/** POSTs gzipped OTLP/HTTP JSON with the client's retries (exports are safe to repeat). */
export class OtlpHttpExporter implements Exporter {
  readonly endpoint: string;
  readonly #http: HttpClient;
  readonly #headers: Record<string, string>;
  readonly #compress: boolean;
  readonly #stop = new AbortController();

  constructor(
    endpoint: string,
    options: {
      token?: string;
      project?: string;
      headers?: Record<string, string>;
      timeoutMs?: number;
      maxRetries?: number;
      compress?: boolean;
      fetch?: FetchLike;
      sleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
    } = {},
  ) {
    if (!/^https?:\/\//.test(endpoint)) {
      throw new RangeError(`OTLP endpoint must be an http(s) URL, got ${JSON.stringify(endpoint)}`);
    }
    this.endpoint = endpoint;
    this.#compress = options.compress ?? true;
    this.#http = new HttpClient({
      baseUrl: new URL(endpoint).origin,
      token: options.token ?? "",
      project: options.project ?? "",
      timeoutMs: options.timeoutMs ?? 10_000,
      maxRetries: options.maxRetries ?? 4,
      backoffMs: 500,
      maxBackoffMs: 30_000,
      fetch: options.fetch,
      sleep: options.sleep,
    });
    this.#headers = {
      ...this.#http.headers(),
      ...(options.headers ?? {}),
      "Content-Type": "application/json",
      "User-Agent": `evalkit-trace-ts/${VERSION}`,
    };
    if (this.#compress) {
      this.#headers["Content-Encoding"] = "gzip";
    }
  }

  async export(request: Record<string, unknown>): Promise<ExportResult> {
    const json = JSON.stringify(request);
    const body = this.#compress ? gzipSync(json, { level: 1 }) : json;
    try {
      const response = await this.#http.send("POST", this.endpoint, this.#headers, body, {
        idempotent: true,
        signal: this.#stop.signal,
      });
      return readPartialSuccess(await response.text().catch(() => ""));
    } catch (error) {
      return { ok: false, rejected: 0, message: error instanceof Error ? error.message : String(error) };
    }
  }

  /** Cut any retry short, so a process can exit. */
  shutdown(): void {
    this.#stop.abort();
  }
}

function readPartialSuccess(text: string): ExportResult {
  try {
    const partial = (JSON.parse(text) as { partialSuccess?: Record<string, unknown> } | null)?.partialSuccess;
    if (partial && typeof partial === "object") {
      const rejected = Number(partial.rejectedSpans ?? 0);
      return {
        ok: true,
        rejected: Number.isFinite(rejected) ? rejected : 0,
        message: String(partial.errorMessage ?? ""),
      };
    }
  } catch {
    // An empty or non-JSON 2xx body is still a success.
  }
  return { ok: true, rejected: 0, message: "" };
}

/** Keeps every export request; for tests and for seeing what would be sent. */
export class InMemoryExporter implements Exporter {
  readonly requests: Array<Record<string, unknown>> = [];

  async export(request: Record<string, unknown>): Promise<ExportResult> {
    this.requests.push(request);
    return { ok: true, rejected: 0, message: "" };
  }

  /** Every exported span, in export order. */
  get spans(): Array<Record<string, unknown>> {
    type Req = { resourceSpans: Array<{ scopeSpans: Array<{ spans: Array<Record<string, unknown>> }> }> };
    return this.requests.flatMap((r) =>
      (r as unknown as Req).resourceSpans.flatMap((rs) => rs.scopeSpans.flatMap((ss) => ss.spans)),
    );
  }
}

export interface TracerStats {
  started: number;
  exported: number;
  dropped: number;
  rejected: number;
  failedExports: number;
  queued: number;
}

export interface TracerOptions {
  /** The OTLP/HTTP traces endpoint, such as `https://evalkit.internal/v1/traces`. Without it (or an exporter), tracing is off. */
  endpoint?: string;
  exporter?: Exporter;
  token?: string;
  project?: string;
  headers?: Record<string, string>;
  serviceName?: string;
  resource?: Record<string, unknown>;
  /** The share of traces kept, decided per trace from its id. Default 1. */
  sampleRate?: number;
  /** Whether helpers record prompts and completions. Default true. */
  captureContent?: boolean;
  maxQueue?: number;
  maxBatch?: number;
  /** The longest a finished span waits before it is sent. Default 5 s. */
  delayMs?: number;
  limits?: Partial<Limits>;
  fetch?: FetchLike;
  /** Unix nanoseconds; for tests. */
  clock?: () => bigint;
  /** Random bytes for ids; for reproducible ids in tests. */
  randomBytes?: (n: number) => Uint8Array;
}

export interface StartOptions {
  kind?: SpanKind;
  attributes?: Record<string, AttributeValue>;
  /** The parent, instead of the current span: a span, a remote context from `extract`, or null for a new trace. */
  parent?: AnySpan | SpanContext | null;
  startNs?: bigint;
  links?: SpanContext[];
}

function hex(bytes: Uint8Array): string {
  return Buffer.from(bytes).toString("hex");
}

/** Creates spans, keeps the current one per async context, and batches finished spans to an exporter. */
export class Tracer {
  readonly sampleRate: number;
  readonly captureContent: boolean;
  readonly limits: Limits;
  readonly clock: () => bigint;
  readonly resource: Record<string, unknown>;
  readonly maxQueue: number;
  readonly maxBatch: number;
  readonly delayMs: number;
  readonly #exporter: Exporter | undefined;
  readonly #storage = new AsyncLocalStorage<AnySpan>();
  readonly #random: (n: number) => Uint8Array;
  #queue: Span[] = [];
  #timer: ReturnType<typeof setTimeout> | undefined;
  #inflight: Promise<void> = Promise.resolve();
  #closed = false;
  readonly #stats: Omit<TracerStats, "queued"> = { started: 0, exported: 0, dropped: 0, rejected: 0, failedExports: 0 };

  constructor(options: TracerOptions = {}) {
    const rate = options.sampleRate ?? 1;
    if (!(rate >= 0 && rate <= 1)) {
      throw new RangeError("sampleRate must be between 0 and 1");
    }
    this.sampleRate = rate;
    this.captureContent = options.captureContent ?? true;
    this.limits = { ...DEFAULT_LIMITS, ...(options.limits ?? {}) };
    this.clock = options.clock ?? nowNs;
    this.maxQueue = positive("maxQueue", options.maxQueue ?? 2048);
    this.maxBatch = positive("maxBatch", options.maxBatch ?? 512);
    this.delayMs = options.delayMs ?? 5000;
    this.#random = options.randomBytes ?? randomBytes;
    this.resource = {
      "telemetry.sdk.name": "evalkit-trace",
      "telemetry.sdk.language": "nodejs",
      "telemetry.sdk.version": VERSION,
      "service.name": options.serviceName ?? "unknown_service:node",
      ...(options.resource ?? {}),
    };
    this.#exporter =
      options.exporter ??
      (options.endpoint
        ? new OtlpHttpExporter(options.endpoint, {
            token: options.token,
            project: options.project,
            headers: options.headers,
            fetch: options.fetch,
          })
        : undefined);
  }

  /** Whether spans are recorded at all. */
  get enabled(): boolean {
    return this.#exporter !== undefined && !this.#closed;
  }

  /** The span the calling async context runs in, if any. */
  currentSpan(): AnySpan | undefined {
    const span = this.#storage.getStore();
    return span === OFF ? undefined : span;
  }

  #id(bytes: number): string {
    for (;;) {
      const id = hex(this.#random(bytes));
      if (!/^0+$/.test(id)) {
        return id;
      }
    }
  }

  /** Start a span under the current one (or `options.parent`). The caller ends it. */
  startSpan(name: string, options: StartOptions = {}): AnySpan {
    const parent = options.parent === undefined ? this.currentSpan() : options.parent;
    const parentContext = parent === null || parent === undefined ? undefined : "context" in parent ? parent.context : parent;
    if (!this.enabled) {
      return parentContext && parentContext.traceId !== OFF.traceId ? new NonRecordingSpan(parentContext) : OFF;
    }
    const traceId = parentContext?.traceId ?? this.#id(16);
    const keep = parentContext ? parentContext.sampled : sampled(traceId, this.sampleRate);
    const context = { traceId, spanId: this.#id(8), sampled: keep };
    if (!keep) {
      return new NonRecordingSpan(context);
    }
    this.#stats.started++;
    const span = new Span(this, name, context, parentContext?.spanId, options.kind ?? "internal", options.startNs ?? this.clock());
    if (options.attributes) {
      span.setAttributes(options.attributes);
    }
    for (const link of options.links ?? []) {
      span.addLink(link);
    }
    return span;
  }

  /** Run `fn` with `span` as the current span; it is not ended. */
  withSpan<T>(span: AnySpan, fn: () => T): T {
    return this.#storage.run(span, fn);
  }

  /**
   * Run `fn` in a new span that is current inside it and ends when `fn`
   * returns or its promise settles. A throw or rejection is recorded and
   * sets the span's status to error, then propagates unchanged.
   */
  trace<T>(name: string, fn: (span: AnySpan) => T, options: StartOptions = {}): T {
    const span = this.startSpan(name, options);
    let result: T;
    try {
      result = this.#storage.run(span, fn, span);
    } catch (error) {
      failed(span, error);
      span.end();
      throw error;
    }
    if (isPromiseLike(result)) {
      return Promise.resolve(result).then(
        (value) => {
          span.end();
          return value;
        },
        (error: unknown) => {
          failed(span, error);
          span.end();
          throw error;
        },
      ) as T;
    }
    span.end();
    return result;
  }

  /** `fn` wrapped so that every call runs in a span named `name`. */
  wrap<A extends unknown[], R>(name: string, fn: (...args: A) => R, options: StartOptions = {}): (...args: A) => R {
    return (...args: A) => this.trace(name, () => fn(...args), options);
  }

  /** @internal Called by `Span.end`. */
  finished(span: Span): void {
    if (this.#closed) {
      this.#stats.dropped++;
      return;
    }
    if (this.#queue.length >= this.maxQueue) {
      this.#stats.dropped++;
      return;
    }
    this.#queue.push(span);
    if (this.#queue.length >= this.maxBatch) {
      this.#drain();
    } else if (this.#timer === undefined) {
      this.#timer = setTimeout(() => {
        this.#timer = undefined;
        this.#drain();
      }, this.delayMs);
      this.#timer.unref?.();
    }
  }

  #drain(): Promise<void> {
    if (this.#timer !== undefined) {
      clearTimeout(this.#timer);
      this.#timer = undefined;
    }
    // One export at a time, in order; spans that finish meanwhile wait in the queue.
    this.#inflight = this.#inflight.then(async () => {
      while (this.#queue.length > 0 && this.#exporter) {
        const batch = this.#queue.splice(0, this.maxBatch);
        const result = await this.#exporter.export(this.encode(batch));
        if (result.ok) {
          this.#stats.exported += batch.length - result.rejected;
          this.#stats.rejected += result.rejected;
        } else {
          this.#stats.failedExports++;
          this.#stats.dropped += batch.length;
        }
      }
    });
    return this.#inflight;
  }

  /** An OTLP `ExportTraceServiceRequest` holding `spans`. */
  encode(spans: Span[]): Record<string, unknown> {
    return {
      resourceSpans: [
        {
          resource: { attributes: keyValues(this.resource) },
          scopeSpans: [{ scope: { name: "evalkit-trace", version: VERSION }, spans: spans.map((s) => s.toOtlp()) }],
        },
      ],
    };
  }

  /** Send every finished span now. */
  flush(): Promise<void> {
    return this.#drain();
  }

  /** Flush, then stop: later spans are dropped, and retries are cut short after `timeoutMs`. */
  async shutdown(timeoutMs = 5000): Promise<void> {
    if (this.#closed) {
      return;
    }
    const flushed = this.flush();
    this.#closed = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const late = new Promise<void>((resolve) => {
      timer = setTimeout(() => {
        this.#exporter?.shutdown?.();
        resolve();
      }, timeoutMs);
    });
    await Promise.race([flushed, late]);
    clearTimeout(timer);
    this.#exporter?.shutdown?.();
    await flushed;
  }

  stats(): TracerStats {
    return { ...this.#stats, queued: this.#queue.length };
  }
}

function positive(name: string, value: number): number {
  if (!Number.isInteger(value) || value < 1) {
    throw new RangeError(`${name} must be a whole number >= 1, got ${value}`);
  }
  return value;
}

function isPromiseLike(value: unknown): value is PromiseLike<unknown> {
  return value !== null && (typeof value === "object" || typeof value === "function") && typeof (value as { then?: unknown }).then === "function";
}

function failed(span: AnySpan, error: unknown): void {
  span.recordException(error, true);
  span.setStatus("error", error instanceof Error ? error.message : String(error));
}

/** Set `traceparent` in outgoing headers from `span` (default: the current span). */
export function inject(headers: Record<string, string>, span: AnySpan | undefined = getTracer().currentSpan()): void {
  if (span === undefined || span === OFF) {
    return;
  }
  const c = span.context;
  headers.traceparent = `00-${c.traceId}-${c.spanId}-${c.sampled ? "01" : "00"}`;
}

/** The remote parent in incoming headers, or undefined without a valid `traceparent`. */
export function extract(headers: Record<string, string | string[] | undefined> | Headers): SpanContext | undefined {
  let value: string | string[] | null | undefined;
  if (typeof (headers as Headers).get === "function") {
    value = (headers as Headers).get("traceparent");
  } else {
    const record = headers as Record<string, string | string[] | undefined>;
    value = record.traceparent ?? Object.entries(record).find(([k]) => k.toLowerCase() === "traceparent")?.[1];
  }
  if (Array.isArray(value)) {
    value = value[0];
  }
  if (typeof value !== "string") {
    return undefined;
  }
  const m = TRACEPARENT.exec(value.trim().toLowerCase());
  if (m === null) {
    return undefined;
  }
  const [, version, traceId, spanId, flags, rest] = m as unknown as [string, string, string, string, string, string | undefined];
  if (version === "ff" || (version === "00" && rest)) {
    return undefined;
  }
  if (/^0+$/.test(traceId) || /^0+$/.test(spanId)) {
    return undefined;
  }
  return { traceId, spanId, sampled: (parseInt(flags, 16) & 1) === 1, remote: true };
}

type Env = Record<string, string | undefined>;

function flag(value: string | undefined, fallback: boolean): boolean {
  if (value === undefined || value.trim() === "") {
    return fallback;
  }
  return !["0", "false", "no", "off"].includes(value.trim().toLowerCase());
}

function parsePairs(text: string): Record<string, string> {
  const out: Record<string, string> = {};
  for (const part of text.split(",")) {
    const at = part.indexOf("=");
    if (at > 0) {
      out[decodeURIComponent(part.slice(0, at).trim())] = decodeURIComponent(part.slice(at + 1).trim());
    }
  }
  return out;
}

function wholeNumber(env: Env, name: string, fallback: number): number {
  const value = env[name];
  if (value === undefined || value.trim() === "") {
    return fallback;
  }
  const n = Number(value);
  if (!Number.isInteger(n) || n < 1) {
    throw new RangeError(`${name} must be a whole number >= 1, got ${JSON.stringify(value)}`);
  }
  return n;
}

/**
 * Tracer options from the standard OpenTelemetry variables, as the Python SDK
 * reads them: `OTEL_SDK_DISABLED`, `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` (or
 * `OTEL_EXPORTER_OTLP_ENDPOINT` + `/v1/traces`), `OTEL_EXPORTER_OTLP_(TRACES_)HEADERS`,
 * `OTEL_SERVICE_NAME`, `OTEL_RESOURCE_ATTRIBUTES`, `OTEL_TRACES_SAMPLER(_ARG)`,
 * `OTEL_BSP_MAX_QUEUE_SIZE`, `OTEL_BSP_MAX_EXPORT_BATCH_SIZE` and
 * `OTEL_BSP_SCHEDULE_DELAY`; `EVALKIT_TRACE_TOKEN`, `EVALKIT_PROJECT` and
 * `EVALKIT_TRACE_CAPTURE_CONTENT`.
 */
export function optionsFromEnv(env: Env = process.env): TracerOptions {
  if (flag(env.OTEL_SDK_DISABLED, false)) {
    return {};
  }
  let endpoint = env.OTEL_EXPORTER_OTLP_TRACES_ENDPOINT || undefined;
  if (!endpoint && env.OTEL_EXPORTER_OTLP_ENDPOINT) {
    endpoint = env.OTEL_EXPORTER_OTLP_ENDPOINT.replace(/\/+$/, "") + "/v1/traces";
  }
  let sampleRate = 1;
  const sampler = (env.OTEL_TRACES_SAMPLER ?? "").trim().toLowerCase();
  if (sampler === "always_off" || sampler === "parentbased_always_off") {
    sampleRate = 0;
  } else if (sampler === "traceidratio" || sampler === "parentbased_traceidratio") {
    const arg = Number(env.OTEL_TRACES_SAMPLER_ARG ?? "1");
    if (!(arg >= 0 && arg <= 1)) {
      throw new RangeError(`OTEL_TRACES_SAMPLER_ARG must be between 0 and 1, got ${env.OTEL_TRACES_SAMPLER_ARG}`);
    }
    sampleRate = arg;
  }
  return {
    endpoint,
    token: env.EVALKIT_TRACE_TOKEN || undefined,
    project: env.EVALKIT_PROJECT || undefined,
    headers: parsePairs(env.OTEL_EXPORTER_OTLP_TRACES_HEADERS || env.OTEL_EXPORTER_OTLP_HEADERS || ""),
    serviceName: env.OTEL_SERVICE_NAME || undefined,
    resource: parsePairs(env.OTEL_RESOURCE_ATTRIBUTES ?? ""),
    sampleRate,
    captureContent: flag(env.EVALKIT_TRACE_CAPTURE_CONTENT, true),
    maxQueue: wholeNumber(env, "OTEL_BSP_MAX_QUEUE_SIZE", 2048),
    maxBatch: wholeNumber(env, "OTEL_BSP_MAX_EXPORT_BATCH_SIZE", 512),
    delayMs: wholeNumber(env, "OTEL_BSP_SCHEDULE_DELAY", 5000),
  };
}

let current: Tracer | undefined;
let exitHook = false;

/** Replace the process's tracer; the previous one is shut down. Spans are flushed before the process exits. */
export function configure(options: TracerOptions = optionsFromEnv()): Tracer {
  const previous = current;
  current = new Tracer(options);
  void previous?.shutdown();
  if (!exitHook && typeof process !== "undefined" && typeof process.once === "function") {
    exitHook = true;
    process.once("beforeExit", () => {
      void current?.shutdown();
    });
  }
  return current;
}

/** The process's tracer, configured from the environment on first use. */
export function getTracer(): Tracer {
  return current ?? configure();
}

/** `getTracer().trace(...)`. */
export function trace<T>(name: string, fn: (span: AnySpan) => T, options?: StartOptions): T {
  return getTracer().trace(name, fn, options);
}

/** `getTracer().currentSpan()`. */
export function currentSpan(): AnySpan | undefined {
  return getTracer().currentSpan();
}
