/**
 * Typed errors. Every error the API answers with has the shape
 * `{"error": {"code": "...", "message": "...", "request_id": "..."}}` and a
 * stable code; each code has its own class, so callers can write
 * `if (err instanceof NotFoundError)` instead of comparing strings.
 */

/** Anything that went wrong talking to evalkit. */
export class EvalkitError extends Error {
  /** The HTTP status, or 0 when no response arrived. */
  readonly status: number;
  /** The API's stable error code (`not_found`, `conflict`, ...), or a client-side one. */
  readonly code: string;
  /** The server's request id, to find the request in its logs. */
  readonly requestId: string;

  constructor(message: string, status = 0, code = "unknown", requestId = "", options?: { cause?: unknown }) {
    super(message, options);
    this.name = new.target.name;
    this.status = status;
    this.code = code;
    this.requestId = requestId;
  }
}

/** The API refused the request with an error response. */
export class ApiError extends EvalkitError {
  /** How long the server asked the client to wait before trying again, in ms. */
  readonly retryAfterMs: number | undefined;

  constructor(message: string, status: number, code: string, requestId: string, retryAfterMs?: number) {
    super(message, status, code, requestId);
    this.retryAfterMs = retryAfterMs;
  }
}

export class InvalidArgumentError extends ApiError {}
export class UnauthenticatedError extends ApiError {}
export class PermissionDeniedError extends ApiError {}
export class NotFoundError extends ApiError {}
export class MethodNotAllowedError extends ApiError {}
export class ConflictError extends ApiError {}
export class FailedPreconditionError extends ApiError {}
export class PayloadTooLargeError extends ApiError {}
export class UnsupportedMediaTypeError extends ApiError {}
export class RateLimitedError extends ApiError {}
export class InternalError extends ApiError {}
export class UnavailableError extends ApiError {}

/** No response: the connection failed or was reset. */
export class ConnectionError extends EvalkitError {}

/** No response within the request's timeout. */
export class TimeoutError extends EvalkitError {}

/** The caller's AbortSignal cancelled the request. */
export class AbortedError extends EvalkitError {}

type ApiErrorClass = new (
  message: string,
  status: number,
  code: string,
  requestId: string,
  retryAfterMs?: number,
) => ApiError;

const BY_CODE: Record<string, ApiErrorClass> = {
  invalid_argument: InvalidArgumentError,
  unauthenticated: UnauthenticatedError,
  permission_denied: PermissionDeniedError,
  not_found: NotFoundError,
  method_not_allowed: MethodNotAllowedError,
  conflict: ConflictError,
  failed_precondition: FailedPreconditionError,
  payload_too_large: PayloadTooLargeError,
  unsupported_media_type: UnsupportedMediaTypeError,
  rate_limited: RateLimitedError,
  internal: InternalError,
  unavailable: UnavailableError,
};

const BY_STATUS: Record<number, string> = {
  400: "invalid_argument",
  401: "unauthenticated",
  403: "permission_denied",
  404: "not_found",
  405: "method_not_allowed",
  409: "conflict",
  412: "failed_precondition",
  413: "payload_too_large",
  415: "unsupported_media_type",
  429: "rate_limited",
  500: "internal",
  502: "unavailable",
  503: "unavailable",
  504: "unavailable",
};

/**
 * The error for a non-2xx response. The body's code picks the class when it
 * is one the API documents; otherwise the status does (a proxy's 502 has no
 * evalkit body).
 */
export function errorFromResponse(status: number, body: string, retryAfterMs?: number): ApiError {
  let code = "";
  let message = "";
  let requestId = "";
  try {
    const parsed: unknown = JSON.parse(body);
    const error = (parsed as { error?: unknown } | null)?.error;
    if (error !== null && typeof error === "object") {
      const e = error as Record<string, unknown>;
      code = typeof e.code === "string" ? e.code : "";
      message = typeof e.message === "string" ? e.message : "";
      requestId = typeof e.request_id === "string" ? e.request_id : "";
    }
  } catch {
    // Not JSON: keep the start of the text as the message.
  }
  if (!(code in BY_CODE)) {
    code = BY_STATUS[status] ?? (status >= 500 ? "internal" : code || "unknown");
  }
  if (!message) {
    message = body.trim().slice(0, 200) || `HTTP ${status}`;
  }
  const Cls = BY_CODE[code] ?? ApiError;
  return new Cls(`${code}: ${message}`, status, code, requestId, retryAfterMs);
}
