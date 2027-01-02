/**
 * The transport under every API method: `fetch`, the bearer token and
 * project header, a timeout per attempt, and retries with capped exponential
 * backoff and full jitter.
 *
 * Only what is safe to repeat is retried. A GET, PUT or DELETE is retried
 * after a connection failure, a timeout, or a 429, 502, 503 or 504. A POST or
 * PATCH may have been applied before its answer was lost, so it is retried
 * only when the server certainly did not act on it: a 429 or 503 answer, or
 * a connection that was refused before anything was sent, unless the call
 * says it is `idempotent`. `Retry-After` is
 * honoured; when it asks for a longer wait than `maxBackoffMs`, the error is
 * thrown at once (with `retryAfterMs` set) rather than retried early.
 */

import {
  AbortedError,
  ApiError,
  ConnectionError,
  EvalkitError,
  TimeoutError,
  errorFromResponse,
} from "./errors.js";

export const VERSION = "0.1.0";

/** A JSON object whose shape the API document does not describe. */
export type JsonObject = { [key: string]: unknown };

/** The part of `fetch` the client uses; pass your own to test or to proxy. */
export type FetchLike = (url: string, init: RequestInit) => Promise<Response>;

export interface ClientOptions {
  /** The server, such as `https://evalkit.internal`. Default: `EVALKIT_URL`, else `http://127.0.0.1:8080`. */
  baseUrl?: string;
  /** An operator token or an API key. Default: `EVALKIT_TOKEN`. */
  token?: string;
  /** The project's slug or id, sent as `Evalkit-Project`. Default: `EVALKIT_PROJECT`. */
  project?: string;
  /** Per attempt. Default 30 s. */
  timeoutMs?: number;
  /** Retries after the first attempt. Default 3. */
  maxRetries?: number;
  /** The first backoff; each retry doubles it, up to `maxBackoffMs`. Default 250 ms. */
  backoffMs?: number;
  /** Default 10 s. */
  maxBackoffMs?: number;
  /** Extra headers on every request. */
  headers?: Record<string, string>;
  fetch?: FetchLike;
  /** For tests: how to wait, and the jitter source in [0, 1). */
  sleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
  random?: () => number;
}

export interface RequestOptions {
  signal?: AbortSignal;
  timeoutMs?: number;
  maxRetries?: number;
  headers?: Record<string, string>;
  /** This call's project, instead of the client's. */
  project?: string;
  /**
   * The request is safe to repeat even though its method is POST or PATCH
   * (an OTLP export, which the receiver stores once however often it
   * arrives), so it is retried like a GET.
   */
  idempotent?: boolean;
}

/** What a generated method passes to `call`. */
export interface CallSpec {
  path?: Record<string, string | number>;
  query?: Record<string, unknown>;
  body?: unknown;
  /** The body's media type when it is not JSON; the body is then sent as is. */
  contentType?: string;
}

const IDEMPOTENT = new Set(["GET", "HEAD", "PUT", "DELETE", "OPTIONS"]);
const RETRYABLE = new Set([429, 502, 503, 504]);
// Answers that mean the request was not acted on, so even a POST may repeat.
const NOT_APPLIED = new Set([429, 503]);
// Connection errors raised before a request could reach the server.
const NOT_SENT = new Set(["ECONNREFUSED", "ENOTFOUND", "EAI_AGAIN"]);

type Env = Record<string, string | undefined>;

function env(): Env {
  const proc = (globalThis as { process?: { env?: Env } }).process;
  return proc?.env ?? {};
}

function nonNegative(name: string, value: number): number {
  if (!Number.isFinite(value) || value < 0) {
    throw new RangeError(`${name} must be a finite number >= 0, got ${value}`);
  }
  return value;
}

export function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason);
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal?.reason);
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

/** Milliseconds from a `Retry-After` header (seconds or an HTTP date). */
export function parseRetryAfter(value: string | null, now: number = Date.now()): number | undefined {
  if (value === null || value.trim() === "") {
    return undefined;
  }
  const trimmed = value.trim();
  if (/^\d+(\.\d+)?$/.test(trimmed)) {
    return Math.round(Number(trimmed) * 1000);
  }
  const at = Date.parse(trimmed);
  return Number.isNaN(at) ? undefined : Math.max(at - now, 0);
}

/** Fill `{name}` placeholders with percent-encoded values. */
export function expandPath(template: string, params: Record<string, string | number> = {}): string {
  return template.replace(/\{([^}]+)\}/g, (_, name: string) => {
    const value = params[name];
    if (value === undefined || value === null || String(value) === "") {
      throw new EvalkitError(`missing path parameter ${name} for ${template}`, 0, "invalid_argument");
    }
    return encodeURIComponent(String(value));
  });
}

/** A query string from an object: undefined and null are left out, arrays repeat their key. */
export function encodeQuery(query: Record<string, unknown> = {}): string {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    for (const item of Array.isArray(value) ? value : [value]) {
      if (item !== undefined && item !== null) {
        params.append(key, typeof item === "object" ? JSON.stringify(item) : String(item));
      }
    }
  }
  const text = params.toString();
  return text ? `?${text}` : "";
}

function causeCode(error: unknown): string {
  let current: unknown = error;
  for (let depth = 0; depth < 4 && current !== null && typeof current === "object"; depth++) {
    const code = (current as { code?: unknown }).code;
    if (typeof code === "string") {
      return code;
    }
    current = (current as { cause?: unknown }).cause;
  }
  return "";
}

export class HttpClient {
  readonly baseUrl: string;
  readonly project: string | undefined;
  readonly timeoutMs: number;
  readonly maxRetries: number;
  readonly backoffMs: number;
  readonly maxBackoffMs: number;
  readonly #token: string | undefined;
  readonly #headers: Record<string, string>;
  readonly #fetch: FetchLike;
  readonly #sleep: (ms: number, signal?: AbortSignal) => Promise<void>;
  readonly #random: () => number;

  constructor(options: ClientOptions = {}) {
    const vars = env();
    const base = options.baseUrl ?? vars.EVALKIT_URL ?? "http://127.0.0.1:8080";
    if (!/^https?:\/\//.test(base)) {
      throw new RangeError(`baseUrl must be an http(s) URL, got ${JSON.stringify(base)}`);
    }
    this.baseUrl = base.replace(/\/+$/, "");
    this.#token = options.token ?? (vars.EVALKIT_TOKEN || undefined);
    this.project = options.project ?? (vars.EVALKIT_PROJECT || undefined);
    this.timeoutMs = nonNegative("timeoutMs", options.timeoutMs ?? 30_000);
    this.maxRetries = Math.floor(nonNegative("maxRetries", options.maxRetries ?? 3));
    this.backoffMs = nonNegative("backoffMs", options.backoffMs ?? 250);
    this.maxBackoffMs = nonNegative("maxBackoffMs", options.maxBackoffMs ?? 10_000);
    this.#headers = { ...(options.headers ?? {}) };
    const globalFetch = (globalThis as { fetch?: FetchLike }).fetch;
    const chosen = options.fetch ?? globalFetch;
    if (chosen === undefined) {
      throw new EvalkitError("no fetch: use Node 18 or later, or pass options.fetch");
    }
    this.#fetch = chosen;
    this.#sleep = options.sleep ?? sleep;
    this.#random = options.random ?? Math.random;
  }

  /** The headers every request carries, before per-call ones. */
  headers(project?: string): Record<string, string> {
    const out: Record<string, string> = {
      Accept: "application/json",
      "User-Agent": `evalkit-client-ts/${VERSION}`,
      ...this.#headers,
    };
    if (this.#token) {
      out.Authorization = `Bearer ${this.#token}`;
    }
    const chosen = project ?? this.project;
    if (chosen) {
      out["Evalkit-Project"] = chosen;
    }
    return out;
  }

  /** Call one API operation and return its parsed answer. */
  async call<T>(method: string, template: string, spec: CallSpec = {}, options: RequestOptions = {}): Promise<T> {
    const url = this.baseUrl + expandPath(template, spec.path) + encodeQuery(spec.query);
    const headers = { ...this.headers(options.project), ...(options.headers ?? {}) };
    let body: BodyInit | undefined;
    if (spec.body !== undefined) {
      if (spec.contentType === undefined) {
        headers["Content-Type"] = "application/json";
        body = JSON.stringify(spec.body);
      } else {
        headers["Content-Type"] = spec.contentType;
        body = spec.body as BodyInit;
      }
    }
    const response = await this.send(method, url, headers, body, options);
    return (await readBody(response)) as T;
  }

  /** Send a request with this client's retries, timeout and errors; the caller reads the body. */
  async send(
    method: string,
    url: string,
    headers: Record<string, string>,
    body: BodyInit | undefined,
    options: RequestOptions = {},
  ): Promise<Response> {
    const verb = method.toUpperCase();
    const idempotent = options.idempotent ?? IDEMPOTENT.has(verb);
    const retries = options.maxRetries ?? this.maxRetries;
    const timeoutMs = options.timeoutMs ?? this.timeoutMs;
    for (let attempt = 0; ; attempt++) {
      if (options.signal?.aborted) {
        throw new AbortedError("request aborted", 0, "aborted", "", { cause: options.signal.reason });
      }
      const timeout = timeoutMs > 0 ? AbortSignal.timeout(timeoutMs) : undefined;
      const signals = [options.signal, timeout].filter((s): s is AbortSignal => s !== undefined);
      const signal = signals.length === 0 ? undefined : signals.length === 1 ? signals[0] : AbortSignal.any(signals);
      let failure: EvalkitError;
      let retryable: boolean;
      let wait: number | undefined;
      try {
        const response = await this.#fetch(url, { method: verb, headers, body, signal });
        if (response.ok) {
          return response;
        }
        const text = await response.text().catch(() => "");
        wait = parseRetryAfter(response.headers.get("retry-after"));
        failure = errorFromResponse(response.status, text, wait);
        retryable = idempotent ? RETRYABLE.has(response.status) : NOT_APPLIED.has(response.status);
      } catch (error) {
        if (options.signal?.aborted) {
          throw new AbortedError("request aborted", 0, "aborted", "", { cause: error });
        }
        if (timeout?.aborted) {
          failure = new TimeoutError(`no answer from ${verb} ${url} within ${timeoutMs} ms`, 0, "timeout", "", {
            cause: error,
          });
          retryable = idempotent;
        } else {
          const code = causeCode(error);
          const detail = code || (error instanceof Error ? error.message : String(error));
          failure = new ConnectionError(`${verb} ${url} failed: ${detail}`, 0, "connection", "", { cause: error });
          retryable = idempotent || NOT_SENT.has(code);
        }
      }
      if (!retryable || attempt >= retries) {
        throw failure;
      }
      if (wait !== undefined && wait > this.maxBackoffMs) {
        throw failure; // the server asked for a longer pause than this client waits
      }
      const backoff = this.#random() * Math.min(this.maxBackoffMs, this.backoffMs * 2 ** attempt);
      try {
        await this.#sleep(Math.max(backoff, wait ?? 0), options.signal);
      } catch (error) {
        throw new AbortedError("request aborted", 0, "aborted", "", { cause: error });
      }
    }
  }
}

/** JSON when the server says JSON, nothing for 204, text otherwise. */
export async function readBody(response: Response): Promise<unknown> {
  if (response.status === 204) {
    return undefined;
  }
  const text = await response.text();
  if (text === "") {
    return undefined;
  }
  const media = (response.headers.get("content-type") ?? "").split(";")[0]!.trim().toLowerCase();
  if (media === "application/json" || media.endsWith("+json")) {
    try {
      return JSON.parse(text);
    } catch (error) {
      throw new ApiError(`the server sent invalid JSON: ${String(error)}`, response.status, "invalid_response", "");
    }
  }
  return text;
}
