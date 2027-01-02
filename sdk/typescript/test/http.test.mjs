import assert from "node:assert/strict";
import { test } from "node:test";

import {
  AbortedError,
  ConflictError,
  ConnectionError,
  EvalkitClient,
  HttpClient,
  InternalError,
  InvalidArgumentError,
  NotFoundError,
  PermissionDeniedError,
  RateLimitedError,
  TimeoutError,
  UnauthenticatedError,
  UnavailableError,
  encodeQuery,
  errorFromResponse,
  expandPath,
  parseRetryAfter,
} from "../dist/index.js";
import { apiError, json, recordedSleep, refused, reset, scriptedFetch } from "./fake.mjs";

function client(steps, options = {}) {
  const fake = scriptedFetch(steps);
  const slept = recordedSleep();
  const http = new HttpClient({
    baseUrl: "http://evalkit.test/",
    token: "tok-123",
    fetch: fake.fetch,
    sleep: slept.sleep,
    random: () => 1,
    ...options,
  });
  return { http, fake, waits: slept.waits };
}

test("sends the token, project, user agent and JSON body", async () => {
  const { http, fake } = client([json({ ok: true })], { project: "team-a" });
  const out = await http.call("POST", "/v1/compare", { body: { baseline: "a", candidate: "b" } });
  assert.deepEqual(out, { ok: true });
  const [call] = fake.calls;
  assert.equal(call.url, "http://evalkit.test/v1/compare");
  assert.equal(call.init.method, "POST");
  assert.equal(call.headers.Authorization, "Bearer tok-123");
  assert.equal(call.headers["Evalkit-Project"], "team-a");
  assert.equal(call.headers["Content-Type"], "application/json");
  assert.match(call.headers["User-Agent"], /^evalkit-client-ts\//);
  assert.equal(call.init.body, '{"baseline":"a","candidate":"b"}');
});

test("a call's project and headers override the client's", async () => {
  const { http, fake } = client([json({})], { project: "team-a", headers: { "X-Extra": "1" } });
  await http.call("GET", "/v1/runs", {}, { project: "team-b", headers: { "X-Extra": "2" } });
  assert.equal(fake.calls[0].headers["Evalkit-Project"], "team-b");
  assert.equal(fake.calls[0].headers["X-Extra"], "2");
});

test("no token and no project send neither header", async () => {
  const { http, fake } = client([json({})], { token: "", project: "" });
  await http.call("GET", "/healthz");
  assert.equal(fake.calls[0].headers.Authorization, undefined);
  assert.equal(fake.calls[0].headers["Evalkit-Project"], undefined);
});

test("reads its defaults from the environment", async () => {
  const saved = { ...process.env };
  process.env.EVALKIT_URL = "https://from-env.test";
  process.env.EVALKIT_TOKEN = "env-token";
  process.env.EVALKIT_PROJECT = "env-project";
  try {
    const fake = scriptedFetch([json({})]);
    const http = new HttpClient({ fetch: fake.fetch });
    assert.equal(http.baseUrl, "https://from-env.test");
    await http.call("GET", "/v1/me");
    assert.equal(fake.calls[0].headers.Authorization, "Bearer env-token");
    assert.equal(fake.calls[0].headers["Evalkit-Project"], "env-project");
  } finally {
    process.env = saved;
  }
});

test("refuses bad options", () => {
  assert.throws(() => new HttpClient({ baseUrl: "ftp://x" }), RangeError);
  assert.throws(() => new HttpClient({ timeoutMs: -1 }), RangeError);
  assert.throws(() => new HttpClient({ maxRetries: Number.NaN }), RangeError);
});

test("path parameters are percent-encoded and required", () => {
  assert.equal(expandPath("/v1/runs/{run_id}/results/{case_id}", { run_id: "r 1", case_id: "a/b?c" }), "/v1/runs/r%201/results/a%2Fb%3Fc");
  assert.equal(expandPath("/v1/datasets/{name}/versions/{version}", { name: "qa", version: 3 }), "/v1/datasets/qa/versions/3");
  assert.throws(() => expandPath("/v1/runs/{run_id}", {}), /missing path parameter run_id/);
  assert.throws(() => expandPath("/v1/runs/{run_id}", { run_id: "" }), /missing path parameter/);
});

test("query strings skip empty values and repeat arrays", () => {
  assert.equal(encodeQuery({}), "");
  assert.equal(encodeQuery({ a: undefined, b: null }), "");
  assert.equal(encodeQuery({ label: "main build", limit: 5, ok: false }), "?label=main+build&limit=5&ok=false");
  assert.equal(encodeQuery({ metric: ["exact", "judge"] }), "?metric=exact&metric=judge");
  assert.equal(encodeQuery({ filter: { a: 1 } }), "?filter=%7B%22a%22%3A1%7D");
});

test("Retry-After is read as seconds or an HTTP date", () => {
  assert.equal(parseRetryAfter(null), undefined);
  assert.equal(parseRetryAfter(""), undefined);
  assert.equal(parseRetryAfter("2"), 2000);
  assert.equal(parseRetryAfter("0.5"), 500);
  const now = Date.parse("2027-01-01T00:00:00Z");
  assert.equal(parseRetryAfter("Fri, 01 Jan 2027 00:00:03 GMT", now), 3000);
  assert.equal(parseRetryAfter("Thu, 31 Dec 2026 23:00:00 GMT", now), 0);
  assert.equal(parseRetryAfter("soon"), undefined);
});

test("each API error code has its class", () => {
  const cases = [
    [400, "invalid_argument", InvalidArgumentError],
    [401, "unauthenticated", UnauthenticatedError],
    [403, "permission_denied", PermissionDeniedError],
    [404, "not_found", NotFoundError],
    [409, "conflict", ConflictError],
    [429, "rate_limited", RateLimitedError],
    [500, "internal", InternalError],
    [503, "unavailable", UnavailableError],
  ];
  for (const [status, code, Cls] of cases) {
    const err = errorFromResponse(status, JSON.stringify({ error: { code, message: "m", request_id: "r" } }));
    assert.ok(err instanceof Cls, `${code} -> ${Cls.name}`);
    assert.equal(err.status, status);
    assert.equal(err.code, code);
    assert.equal(err.requestId, "r");
    assert.equal(err.message, `${code}: m`);
    assert.equal(err.name, Cls.name);
  }
});

test("an error without an evalkit body is classed by its status", () => {
  const proxy = errorFromResponse(502, "<html>Bad Gateway</html>");
  assert.ok(proxy instanceof UnavailableError);
  assert.equal(proxy.message, "unavailable: <html>Bad Gateway</html>");
  const teapot = errorFromResponse(418, "");
  assert.equal(teapot.code, "unknown");
  assert.equal(teapot.message, "unknown: HTTP 418");
  const odd = errorFromResponse(599, JSON.stringify({ error: { code: "weird" } }));
  assert.ok(odd instanceof InternalError);
});

test("a typed error reaches the caller with the server's message", async () => {
  const { http } = client([apiError(404, "not_found", "run r1 not found")]);
  await assert.rejects(http.call("GET", "/v1/runs/{run_id}", { path: { run_id: "r1" } }), (err) => {
    assert.ok(err instanceof NotFoundError);
    assert.equal(err.message, "not_found: run r1 not found");
    return true;
  });
});

test("a GET is retried on 503 and 502, with doubling backoff", async () => {
  const { http, fake, waits } = client(
    [apiError(503, "unavailable"), { status: 502, body: "bad gateway" }, json({ ok: 1 })],
    { backoffMs: 100 },
  );
  assert.deepEqual(await http.call("GET", "/v1/runs"), { ok: 1 });
  assert.equal(fake.calls.length, 3);
  assert.deepEqual(waits, [100, 200]);
});

test("backoff is capped and jittered", async () => {
  const { http, waits } = client(
    [apiError(503, "unavailable"), apiError(503, "unavailable"), apiError(503, "unavailable"), json({})],
    { backoffMs: 400, maxBackoffMs: 1000, random: () => 0.5 },
  );
  await http.call("GET", "/v1/runs");
  assert.deepEqual(waits, [200, 400, 500]);
});

test("Retry-After is waited for, and a longer one than the cap is not", async () => {
  const first = client([apiError(429, "rate_limited", "slow down", { "retry-after": "3" }), json({})], {
    backoffMs: 10,
    maxBackoffMs: 5000,
  });
  await first.http.call("GET", "/v1/runs");
  assert.deepEqual(first.waits, [3000]);

  const second = client([apiError(429, "rate_limited", "slow down", { "retry-after": "60" })], { maxBackoffMs: 5000 });
  await assert.rejects(second.http.call("GET", "/v1/runs"), (err) => {
    assert.ok(err instanceof RateLimitedError);
    assert.equal(err.retryAfterMs, 60_000);
    return true;
  });
  assert.equal(second.fake.calls.length, 1);
});

test("gives up after maxRetries and throws the last error", async () => {
  const { http, fake } = client([apiError(503, "unavailable"), apiError(503, "unavailable"), apiError(503, "unavailable")], {
    maxRetries: 2,
  });
  await assert.rejects(http.call("GET", "/v1/runs"), UnavailableError);
  assert.equal(fake.calls.length, 3);
});

test("a call can turn retries off", async () => {
  const { http, fake } = client([apiError(503, "unavailable")]);
  await assert.rejects(http.call("GET", "/v1/runs", {}, { maxRetries: 0 }), UnavailableError);
  assert.equal(fake.calls.length, 1);
});

test("client errors are not retried", async () => {
  for (const [status, code] of [[400, "invalid_argument"], [401, "unauthenticated"], [409, "conflict"], [500, "internal"]]) {
    const { http, fake } = client([apiError(status, code)]);
    await assert.rejects(http.call("GET", "/v1/runs"));
    assert.equal(fake.calls.length, 1, `${status} is final`);
  }
});

test("a POST is retried only when the server did not act on it", async () => {
  const unavailable = client([apiError(503, "unavailable"), json({ run_id: "r1" })]);
  assert.deepEqual(await unavailable.http.call("POST", "/v1/runs", { body: {} }), { run_id: "r1" });
  assert.equal(unavailable.fake.calls.length, 2);

  const limited = client([apiError(429, "rate_limited"), json({ run_id: "r1" })]);
  await limited.http.call("POST", "/v1/runs", { body: {} });
  assert.equal(limited.fake.calls.length, 2);

  const gateway = client([{ status: 502, body: "bad gateway" }]);
  await assert.rejects(gateway.http.call("POST", "/v1/runs", { body: {} }), UnavailableError);
  assert.equal(gateway.fake.calls.length, 1, "a 502 may hide an applied POST");

  const timeout = client([{ status: 504, body: "" }]);
  await assert.rejects(timeout.http.call("PATCH", "/v1/datasets/qa", { body: {} }));
  assert.equal(timeout.fake.calls.length, 1);
});

test("a POST is retried after a refused connection but not after a reset", async () => {
  const before = client([refused(), json({ run_id: "r1" })]);
  assert.deepEqual(await before.http.call("POST", "/v1/runs", { body: {} }), { run_id: "r1" });
  assert.equal(before.fake.calls.length, 2);

  const after = client([reset()]);
  await assert.rejects(after.http.call("POST", "/v1/runs", { body: {} }), (err) => {
    assert.ok(err instanceof ConnectionError);
    assert.match(err.message, /ECONNRESET/);
    return true;
  });
  assert.equal(after.fake.calls.length, 1);
});

test("a GET is retried after a reset, and an idempotent POST like a GET", async () => {
  const get = client([reset(), json({ ok: true })]);
  assert.deepEqual(await get.http.call("GET", "/v1/runs"), { ok: true });
  assert.equal(get.fake.calls.length, 2);

  const post = client([reset(), { status: 502, body: "" }, json({})]);
  await post.http.call("POST", "/v1/traces", { body: {} }, { idempotent: true });
  assert.equal(post.fake.calls.length, 3);
});

test("a connection error names its cause even without a code", async () => {
  const { http } = client([new Error("boom")], { maxRetries: 0 });
  await assert.rejects(http.call("GET", "/v1/runs"), (err) => err instanceof ConnectionError && /boom/.test(err.message));
});

test("a slow answer times out, and a GET is retried", async () => {
  // AbortSignal.timeout does not keep Node alive; a real socket would.
  const hang = (_url, init) =>
    new Promise((_resolve, reject) => {
      const alive = setTimeout(() => {}, 10_000);
      init.signal.addEventListener(
        "abort",
        () => {
          clearTimeout(alive);
          reject(init.signal.reason);
        },
        { once: true },
      );
    });
  const { http, fake } = client([hang, json({ ok: true })], { timeoutMs: 20 });
  assert.deepEqual(await http.call("GET", "/v1/runs"), { ok: true });
  assert.equal(fake.calls.length, 2);

  const post = client([hang], { timeoutMs: 20 });
  await assert.rejects(post.http.call("POST", "/v1/runs", { body: {} }), (err) => {
    assert.ok(err instanceof TimeoutError);
    assert.match(err.message, /within 20 ms/);
    return true;
  });
  assert.equal(post.fake.calls.length, 1);
});

test("the caller's signal aborts the request and the backoff", async () => {
  const before = new AbortController();
  before.abort();
  const { http, fake } = client([json({})]);
  await assert.rejects(http.call("GET", "/v1/runs", {}, { signal: before.signal }), AbortedError);
  assert.equal(fake.calls.length, 0);

  const during = new AbortController();
  const hang = (_url, init) =>
    new Promise((_resolve, reject) => {
      init.signal.addEventListener("abort", () => reject(init.signal.reason), { once: true });
      during.abort();
    });
  const second = client([hang]);
  await assert.rejects(second.http.call("GET", "/v1/runs", {}, { signal: during.signal }), AbortedError);

  const waiting = new AbortController();
  const third = new HttpClient({
    baseUrl: "http://evalkit.test",
    fetch: scriptedFetch([apiError(503, "unavailable")]).fetch,
    backoffMs: 60_000,
    maxBackoffMs: 60_000,
    random: () => 1,
  });
  const pending = third.call("GET", "/v1/runs", {}, { signal: waiting.signal });
  setTimeout(() => waiting.abort(), 10);
  await assert.rejects(pending, AbortedError);
});

test("answers are JSON, text or nothing by their content type", async () => {
  const { http } = client([
    { status: 200, body: '{"a":1}\n{"a":2}\n', headers: { "content-type": "application/x-ndjson" } },
    { status: 204 },
    { status: 200, body: "" },
    { status: 200, body: "{not json", headers: { "content-type": "application/json" } },
    { status: 200, body: '{"b":2}', headers: { "content-type": "application/problem+json; charset=utf-8" } },
  ]);
  assert.equal(await http.call("GET", "/x"), '{"a":1}\n{"a":2}\n');
  assert.equal(await http.call("POST", "/x"), undefined);
  assert.equal(await http.call("GET", "/x"), undefined);
  await assert.rejects(http.call("GET", "/x"), /invalid JSON/);
  assert.deepEqual(await http.call("GET", "/x"), { b: 2 });
});

test("a raw body is sent as it is with its media type", async () => {
  const fake = scriptedFetch([json({ name: "qa" }, 201)]);
  const api = new EvalkitClient({ baseUrl: "http://evalkit.test", fetch: fake.fetch });
  await api.putDataset("qa", '{"id":"1"}\n', { description: "demo" });
  const [call] = fake.calls;
  assert.equal(call.url, "http://evalkit.test/v1/datasets/qa?description=demo");
  assert.equal(call.headers["Content-Type"], "application/x-ndjson");
  assert.equal(call.init.body, '{"id":"1"}\n');
});
