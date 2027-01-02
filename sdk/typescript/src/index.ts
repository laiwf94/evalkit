/**
 * @evalkit/client: a typed client for the evalkit API over `fetch`, with no
 * runtime dependencies. Tracing for Node is in `@evalkit/client/tracing`.
 */

export { EvalkitClient, SETTLED_STATUSES, type WaitOptions } from "./client.js";
export * from "./errors.js";
export { EXIT, formatReport, gate, markdownReport, resolveRun, type GateOptions, type GateResult } from "./gate.js";
export * from "./generated.js";
export {
  HttpClient,
  VERSION,
  encodeQuery,
  expandPath,
  parseRetryAfter,
  readBody,
  type CallSpec,
  type ClientOptions,
  type FetchLike,
  type JsonObject,
  type RequestOptions,
} from "./http.js";
