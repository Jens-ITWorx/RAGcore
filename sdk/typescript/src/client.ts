/**
 * A single client for RAGCore's real, implemented `/v1/search`,
 * `/v1/context`, and `/v1/answers` routes. Uses global `fetch`, so it works
 * unmodified in a browser or in Node (18+) -- no Node-only APIs.
 *
 * Unlike the Python SDK there's no separate sync/async pair: `fetch` is
 * inherently async in both browser and Node, so one class covers both.
 *
 * Retries only ever apply to the non-streaming request path, and only on a
 * network failure or a `503` response -- these three endpoints are
 * read-only queries with no side effects, so replaying the whole request
 * is safe. A `4xx` response is never retried. A started SSE stream
 * (`answerStream`) is never retried by this SDK: once bytes have been read
 * from a partially-consumed stream, silently restarting it could
 * double-attribute events to the caller, so a failed stream surfaces
 * immediately instead.
 *
 * The bearer token is held only in a true private class field (`#token`,
 * not TypeScript's compile-time-only `private`), so it is never
 * JSON-serializable, enumerable, or visible via `console.log`/spread on the
 * client instance, and it is never written to `localStorage`,
 * `sessionStorage`, or a cookie by this SDK.
 */

import { problemFromJson, RAGCoreAPIError, RAGCoreConnectionError } from "./errors.js";
import type {
  AnswerResponse,
  AnswerStreamEvent,
  AnswerStreamEventType,
  ContextResponse,
  SearchFilter,
  SearchResponse,
} from "./models.js";

const DEFAULT_TIMEOUT_MS = 30_000;
const DEFAULT_MAX_RETRIES = 3;
const BACKOFF_BASE_MS = 500;
const RETRYABLE_STATUS = new Set([503]);
// Kept in sync with package.json's own "version" by hand (a small,
// hand-maintained SDK, not worth a build-time version-injection step).
// A custom header, not `User-Agent`: browsers silently drop attempts to
// set `User-Agent` via fetch, so it would work in Node but not browsers.
const _SDK_VERSION = "1.2.1";

export interface RAGCoreClientOptions {
  timeoutMs?: number;
  maxRetries?: number;
  fetchImpl?: typeof fetch;
}

interface QueryOptions {
  requestedSpaceIds?: string[];
  profile?: string;
  maxResults?: number;
  filters?: SearchFilter;
  includeDebug?: boolean;
}

interface ContextOptions extends QueryOptions {
  maxContextTokens?: number;
}

interface AnswerOptions extends ContextOptions {
  generationProfile?: string;
}

function searchBody(
  query: string,
  opts: QueryOptions & { maxContextTokens?: number; generationProfile?: string; stream?: boolean }
): Record<string, unknown> {
  const body: Record<string, unknown> = {
    query,
    requested_space_ids: opts.requestedSpaceIds ?? [],
    profile: opts.profile ?? "hybrid-v1",
    max_results: opts.maxResults ?? 10,
    include_debug: opts.includeDebug ?? false,
  };
  if (opts.filters !== undefined) {
    body["filters"] = opts.filters;
  }
  if (opts.maxContextTokens !== undefined) {
    body["max_context_tokens"] = opts.maxContextTokens;
  }
  if (opts.generationProfile !== undefined) {
    body["generation_profile"] = opts.generationProfile;
  }
  if (opts.stream !== undefined) {
    body["stream"] = opts.stream;
  }
  return body;
}

function isRetryableStatus(status: number): boolean {
  return RETRYABLE_STATUS.has(status);
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function problemFromResponse(response: Response): Promise<ReturnType<typeof problemFromJson>> {
  try {
    return problemFromJson(await response.json());
  } catch {
    return problemFromJson({
      type: "about:blank",
      title: "Error",
      status: response.status,
      code: "NON_PROBLEM_RESPONSE",
      trace_id: "",
    });
  }
}

async function raiseForProblem(response: Response): Promise<void> {
  if (response.status < 400) {
    return;
  }
  throw new RAGCoreAPIError(await problemFromResponse(response));
}

async function* parseSseLines(lines: AsyncIterable<string>): AsyncGenerator<AnswerStreamEvent> {
  let eventType: string | null = null;
  let dataLines: string[] = [];
  for await (const line of lines) {
    if (line === "") {
      if (eventType !== null) {
        const data = dataLines.length > 0 ? (JSON.parse(dataLines.join("")) as Record<string, unknown>) : {};
        yield { type: eventType as AnswerStreamEventType, data };
      }
      eventType = null;
      dataLines = [];
      continue;
    }
    if (line.startsWith("event:")) {
      eventType = line.slice("event:".length).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice("data:".length).trim());
    }
  }
  if (eventType !== null && dataLines.length > 0) {
    const data = JSON.parse(dataLines.join("")) as Record<string, unknown>;
    yield { type: eventType as AnswerStreamEventType, data };
  }
}

/** Splits a byte stream into text lines, the way `iter_lines`/`aiter_lines` do. */
async function* streamLines(body: ReadableStream<Uint8Array>): AsyncGenerator<string> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      let newlineIndex: number;
      while ((newlineIndex = buffer.indexOf("\n")) !== -1) {
        yield buffer.slice(0, newlineIndex).replace(/\r$/, "");
        buffer = buffer.slice(newlineIndex + 1);
      }
    }
    if (buffer.length > 0) {
      yield buffer;
    }
  } finally {
    reader.releaseLock();
  }
}

export class RAGCoreClient {
  readonly #baseUrl: string;
  readonly #token: string;
  readonly #fetchImpl: typeof fetch;
  readonly #timeoutMs: number;
  readonly #maxRetries: number;

  constructor(baseUrl: string, token: string, options: RAGCoreClientOptions = {}) {
    this.#baseUrl = baseUrl.replace(/\/+$/, "");
    this.#token = token;
    this.#fetchImpl = options.fetchImpl ?? fetch;
    this.#timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    this.#maxRetries = options.maxRetries ?? DEFAULT_MAX_RETRIES;
  }

  toString(): string {
    return `RAGCoreClient(baseUrl=${this.#baseUrl})`;
  }

  async #post(path: string, body: Record<string, unknown>): Promise<Response> {
    let attempt = 0;
    for (;;) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), this.#timeoutMs);
      try {
        let response: Response;
        try {
          response = await this.#fetchImpl(`${this.#baseUrl}${path}`, {
            method: "POST",
            headers: {
              "content-type": "application/json",
              authorization: `Bearer ${this.#token}`,
              "x-ragcore-sdk-version": _SDK_VERSION,
            },
            body: JSON.stringify(body),
            signal: controller.signal,
          });
        } catch (error) {
          if (attempt >= this.#maxRetries) {
            throw new RAGCoreConnectionError(error);
          }
          await sleep(BACKOFF_BASE_MS * 2 ** attempt);
          attempt += 1;
          continue;
        }
        if (!isRetryableStatus(response.status) || attempt >= this.#maxRetries) {
          return response;
        }
        await sleep(BACKOFF_BASE_MS * 2 ** attempt);
        attempt += 1;
      } finally {
        clearTimeout(timer);
      }
    }
  }

  async search(query: string, opts: QueryOptions = {}): Promise<SearchResponse> {
    const response = await this.#post("/v1/search", searchBody(query, opts));
    await raiseForProblem(response);
    return (await response.json()) as SearchResponse;
  }

  async context(query: string, opts: ContextOptions = {}): Promise<ContextResponse> {
    const response = await this.#post("/v1/context", searchBody(query, opts));
    await raiseForProblem(response);
    return (await response.json()) as ContextResponse;
  }

  async answer(query: string, opts: AnswerOptions = {}): Promise<AnswerResponse> {
    const response = await this.#post("/v1/answers", searchBody(query, { ...opts, stream: false }));
    await raiseForProblem(response);
    return (await response.json()) as AnswerResponse;
  }

  async *answerStream(query: string, opts: AnswerOptions = {}): AsyncGenerator<AnswerStreamEvent> {
    let response: Response;
    try {
      response = await this.#fetchImpl(`${this.#baseUrl}/v1/answers`, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          authorization: `Bearer ${this.#token}`,
          "x-ragcore-sdk-version": _SDK_VERSION,
        },
        body: JSON.stringify(searchBody(query, { ...opts, stream: true })),
      });
    } catch (error) {
      throw new RAGCoreConnectionError(error);
    }
    if (response.status >= 400) {
      await raiseForProblem(response);
    }
    if (response.body === null) {
      return;
    }
    yield* parseSseLines(streamLines(response.body));
  }
}
