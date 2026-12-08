/**
 * Error types raised by the RAGCore SDK.
 *
 * Every non-2xx response RAGCore returns is an RFC7807
 * `application/problem+json` body shaped like
 * `ragcore.api.v1.control.schemas.ProblemDetails`. The SDK parses that body
 * once, here, rather than leaving every call site to re-parse raw JSON.
 */

export interface ProblemDetails {
  type: string;
  title: string;
  status: number;
  code: string;
  detail: string | null;
  trace_id: string;
  errors: Array<Record<string, string>>;
}

export function problemFromJson(body: unknown): ProblemDetails {
  const record = typeof body === "object" && body !== null ? (body as Record<string, unknown>) : {};
  return {
    type: typeof record["type"] === "string" ? record["type"] : "about:blank",
    title: typeof record["title"] === "string" ? record["title"] : "Error",
    status: typeof record["status"] === "number" ? record["status"] : 0,
    code: typeof record["code"] === "string" ? record["code"] : "UNKNOWN",
    detail: typeof record["detail"] === "string" ? record["detail"] : null,
    trace_id: typeof record["trace_id"] === "string" ? record["trace_id"] : "",
    errors: Array.isArray(record["errors"]) ? (record["errors"] as Array<Record<string, string>>) : [],
  };
}

/** Base class for every error this SDK raises. */
export class RAGCoreError extends Error {}

/**
 * A request never got a response, even after exhausting retries. Never
 * carries request headers or the auth token in its message.
 */
export class RAGCoreConnectionError extends RAGCoreError {
  constructor(cause: unknown) {
    super(`connection failed: ${cause instanceof Error ? cause.message : String(cause)}`);
    this.name = "RAGCoreConnectionError";
  }
}

/** RAGCore answered with a non-2xx `application/problem+json` response. */
export class RAGCoreAPIError extends RAGCoreError {
  readonly problem: ProblemDetails;

  constructor(problem: ProblemDetails) {
    super(`${problem.status} ${problem.code}: ${problem.detail ?? problem.title}`);
    this.name = "RAGCoreAPIError";
    this.problem = problem;
  }
}
