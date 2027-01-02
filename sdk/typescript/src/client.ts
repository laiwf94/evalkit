/**
 * `EvalkitClient`: every generated API method over the fetch transport, plus
 * the few helpers the document cannot describe (uploading JSONL cases and
 * waiting for a run).
 */

import { EvalkitError } from "./errors.js";
import { EvalkitApi } from "./generated.js";
import { HttpClient, type ClientOptions, type JsonObject, type RequestOptions, sleep } from "./http.js";

/** Statuses after which a run changes no more without someone acting on it. */
export const SETTLED_STATUSES: ReadonlySet<string> = new Set([
  "completed",
  "cancelled",
  "stopped_early",
  "failed",
  "interrupted",
  "paused_budget",
]);

export interface WaitOptions {
  /** Between polls. Default 1 s. */
  pollMs?: number;
  /** Give up after this long. Default 1 hour. */
  timeoutMs?: number;
  signal?: AbortSignal;
  /** Called with every summary read, to show progress. */
  onProgress?: (summary: JsonObject) => void;
}

export class EvalkitClient extends EvalkitApi {
  constructor(options: ClientOptions = {}) {
    super(new HttpClient(options));
  }

  /** The transport, for requests the generated methods do not cover. */
  get transport(): HttpClient {
    return this.http;
  }

  /**
   * Import cases as a dataset's next version (or its first). `cases` is a
   * list of case objects, or JSONL text as it is.
   */
  uploadDataset(
    name: string,
    cases: Iterable<JsonObject> | string,
    query?: { description?: string },
    options?: RequestOptions,
  ): Promise<JsonObject> {
    const text =
      typeof cases === "string" ? cases : Array.from(cases, (c) => JSON.stringify(c)).join("\n") + "\n";
    return this.putDataset(name, text, query, options);
  }

  /** Poll a run until it settles, and return its last summary. */
  async waitForRun(runId: string, wait: WaitOptions = {}): Promise<JsonObject> {
    const pollMs = wait.pollMs ?? 1000;
    const timeoutMs = wait.timeoutMs ?? 3_600_000;
    const deadline = Date.now() + timeoutMs;
    for (;;) {
      const summary = await this.getRun(runId, { signal: wait.signal });
      wait.onProgress?.(summary);
      if (SETTLED_STATUSES.has(String(summary.status))) {
        return summary;
      }
      const left = deadline - Date.now();
      if (left <= 0) {
        throw new EvalkitError(
          `run ${runId} is still ${String(summary.status)} after ${timeoutMs} ms`,
          0,
          "timeout",
        );
      }
      await sleep(Math.min(pollMs, left), wait.signal);
    }
  }
}
