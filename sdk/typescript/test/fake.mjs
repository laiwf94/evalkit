// A scripted fetch: each call takes the next step and is recorded.
export function scriptedFetch(steps) {
  const calls = [];
  const queue = [...steps];
  const fetch = async (url, init) => {
    calls.push({ url, init, headers: { ...(init.headers ?? {}) } });
    const step = queue.shift();
    if (step === undefined) {
      throw new Error(`unexpected request ${init.method} ${url}`);
    }
    if (typeof step === "function") {
      return step(url, init);
    }
    if (step instanceof Error) {
      throw step;
    }
    const body = typeof step.body === "string" ? step.body : step.body === undefined ? "" : JSON.stringify(step.body);
    const headers = { ...(typeof step.body === "string" || step.body === undefined ? {} : { "content-type": "application/json" }), ...(step.headers ?? {}) };
    return new Response(step.status === 204 ? null : body, { status: step.status ?? 200, headers });
  };
  return { fetch, calls, remaining: () => queue.length };
}

export function json(body, status = 200, headers = {}) {
  return { status, body, headers };
}

export function apiError(status, code, message = "nope", headers = {}) {
  return { status, body: { error: { code, message, request_id: "req-1" } }, headers };
}

export function refused() {
  const err = new TypeError("fetch failed");
  err.cause = Object.assign(new Error("connect ECONNREFUSED 127.0.0.1:1"), { code: "ECONNREFUSED" });
  return err;
}

export function reset() {
  const err = new TypeError("fetch failed");
  err.cause = Object.assign(new Error("socket hang up"), { code: "ECONNRESET" });
  return err;
}

// Records the waits the client asks for, without waiting.
export function recordedSleep() {
  const waits = [];
  const sleep = async (ms, signal) => {
    if (signal?.aborted) {
      throw signal.reason;
    }
    waits.push(ms);
  };
  return { sleep, waits };
}
