/**
 * A minimal, real local HTTP server standing in for RAGCore's own
 * `/v1/{search,context,answers}` routes, used only to test the TypeScript
 * SDK's own HTTP layer (request shape, response typing, SSE parsing,
 * Problem Details mapping, retries) -- not to re-prove RAGCore's
 * authorization/retrieval business logic, which the real Python contract
 * tests (`tests/contract/api/**`) and the Python SDK's own real-backend
 * tests (`tests/contract/sdk/python/**`, M7-01) already cover against the
 * actual FastAPI app.
 *
 * Response shapes here are copied verbatim from the real Pydantic schemas
 * (`ragcore.api.v1.{search,context,answers}.schemas`) and the real SSE wire
 * format (`ragcore.api.v1.answers.routes._sse_body`:
 * `event: <type>\ndata: <json>\n\n`), including the real (fixed) RFC7807
 * Problem Details shape with a populated `errors` array on a 422.
 */
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import { randomUUID } from "node:crypto";

export interface FixtureServerOptions {
  /** Return a synthetic 503 for this many requests before serving normally. */
  failFirstNRequests?: number;
}

export interface FixtureServer {
  url: string;
  requestCount: () => number;
  close: () => Promise<void>;
}

const FORBIDDEN_SPACE_ID = "00000000-0000-0000-0000-000000000fff";
const TRIGGER_ANSWER_ERROR = "TRIGGER_ERROR";

function readBody(req: IncomingMessage): Promise<unknown> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    req.on("data", (chunk: Buffer) => chunks.push(chunk));
    req.on("end", () => {
      const raw = Buffer.concat(chunks).toString("utf8");
      if (raw.length === 0) {
        resolve({});
        return;
      }
      try {
        resolve(JSON.parse(raw));
      } catch (error) {
        reject(error);
      }
    });
    req.on("error", reject);
  });
}

function sendJson(res: ServerResponse, status: number, body: unknown, contentType = "application/json"): void {
  const payload = JSON.stringify(body);
  res.writeHead(status, { "content-type": contentType });
  res.end(payload);
}

function sendValidationProblem(res: ServerResponse, field: string, message: string): void {
  sendJson(
    res,
    422,
    {
      type: "https://ragcore.example.test/problems/validation_error",
      title: "Request validation failed",
      status: 422,
      code: "VALIDATION_ERROR",
      detail: "The request did not satisfy the API contract.",
      trace_id: randomUUID(),
      errors: [{ field, message }],
    },
    "application/problem+json"
  );
}

function fixtureCitation(id: string): Record<string, unknown> {
  return {
    id,
    document_id: randomUUID(),
    document_version_id: randomUUID(),
    title: "Refund policy",
    section: "Refunds",
    page_start: 4,
    page_end: 4,
    line_start: null,
    line_end: null,
    excerpt: "The refund window is thirty days from the original purchase date.",
    excerpt_sha256: "a".repeat(64),
    source_uri: "https://example.test/policy.md",
  };
}

export function startFixtureServer(options: FixtureServerOptions = {}): Promise<FixtureServer> {
  let requestCount = 0;
  let failuresRemaining = options.failFirstNRequests ?? 0;

  const server: Server = createServer((req, res) => {
    void (async () => {
      requestCount += 1;
      if (failuresRemaining > 0) {
        failuresRemaining -= 1;
        sendJson(
          res,
          503,
          {
            type: "https://ragcore.example.test/problems/search_unavailable",
            title: "Search unavailable",
            status: 503,
            code: "SEARCH_UNAVAILABLE",
            detail: "synthetic failure for retry test",
            trace_id: randomUUID(),
            errors: [],
          },
          "application/problem+json"
        );
        return;
      }

      const auth = req.headers["authorization"];
      if (typeof auth !== "string" || !auth.startsWith("Bearer ")) {
        sendJson(
          res,
          401,
          {
            type: "https://ragcore.example.test/problems/authentication_required",
            title: "Authentication required",
            status: 401,
            code: "AUTHENTICATION_REQUIRED",
            detail: "Authentication is required.",
            trace_id: randomUUID(),
            errors: [],
          },
          "application/problem+json"
        );
        return;
      }

      const body = (await readBody(req)) as Record<string, unknown>;
      const query = typeof body["query"] === "string" ? body["query"] : "";
      if (query.trim() === "") {
        sendValidationProblem(res, "body.query", "String should match pattern '.*\\S.*'");
        return;
      }

      const requestedSpaceIds = Array.isArray(body["requested_space_ids"])
        ? (body["requested_space_ids"] as string[])
        : [];
      const forbidden = requestedSpaceIds.includes(FORBIDDEN_SPACE_ID);
      const effectiveSpaceIds = forbidden ? [] : requestedSpaceIds.length > 0 ? requestedSpaceIds : [randomUUID()];
      const retrievalRunId = randomUUID();
      const citationId = randomUUID();

      if (req.url === "/v1/search") {
        sendJson(res, 200, {
          retrieval_run_id: retrievalRunId,
          effective_space_ids: effectiveSpaceIds,
          results:
            effectiveSpaceIds.length === 0
              ? []
              : [
                  {
                    chunk_id: randomUUID(),
                    parent_chunk_id: null,
                    text: "The refund window is thirty days from the original purchase date.",
                    rank: 1,
                    scores: { dense: 0.87, sparse: 0.41, fused: 1 / 61, rerank: null },
                    citation: fixtureCitation(citationId),
                  },
                ],
          degraded: false,
          degradation_codes: [],
          timings_ms: { dense: 12.5 },
        });
        return;
      }

      if (req.url === "/v1/context") {
        sendJson(res, 200, {
          retrieval_run_id: retrievalRunId,
          answerability: effectiveSpaceIds.length === 0 ? "not_answerable" : "partially_answerable",
          answerability_reasons: [],
          blocks:
            effectiveSpaceIds.length === 0
              ? []
              : [{ text: "Refund evidence.", citation_ids: [citationId], token_count: 4 }],
          citations: effectiveSpaceIds.length === 0 ? [] : [fixtureCitation(citationId)],
          token_count: effectiveSpaceIds.length === 0 ? 0 : 4,
        });
        return;
      }

      if (req.url === "/v1/answers") {
        const stream = body["stream"] === true;
        const answerable = effectiveSpaceIds.length > 0;
        const errored = query.includes(TRIGGER_ANSWER_ERROR);

        if (!stream) {
          if (errored) {
            sendJson(
              res,
              503,
              {
                type: "https://ragcore.example.test/problems/generation_unavailable",
                title: "Answers unavailable",
                status: 503,
                code: "GENERATION_UNAVAILABLE",
                detail: "The answer service is temporarily unavailable.",
                trace_id: randomUUID(),
                errors: [],
              },
              "application/problem+json"
            );
            return;
          }
          sendJson(res, 200, {
            answer_id: randomUUID(),
            retrieval_run_id: retrievalRunId,
            answerability: answerable ? "partially_answerable" : "not_answerable",
            answer: answerable ? "The refund window is thirty days from purchase." : "",
            citations: answerable ? [fixtureCitation(citationId)] : [],
            claims: answerable ? [{ text: "Thirty days.", citation_ids: [citationId] }] : [],
            degraded: false,
          });
          return;
        }

        res.writeHead(200, { "content-type": "text/event-stream" });
        const metadata = {
          retrieval_run_id: retrievalRunId,
          effective_space_ids: effectiveSpaceIds,
          answerability: answerable ? "partially_answerable" : "not_answerable",
          answerability_reasons: [],
        };
        res.write(`event: retrieval_metadata\ndata: ${JSON.stringify(metadata)}\n\n`);
        if (errored) {
          res.write(`event: error\ndata: ${JSON.stringify({ code: "validation_retries_exhausted" })}\n\n`);
        } else {
          const done = {
            answer_id: randomUUID(),
            retrieval_run_id: retrievalRunId,
            answerability: answerable ? "partially_answerable" : "not_answerable",
            answer: answerable ? "The refund window is thirty days from purchase." : "",
            citations: answerable ? [fixtureCitation(citationId)] : [],
            claims: answerable ? [{ text: "Thirty days.", citation_ids: [citationId] }] : [],
            degraded: false,
          };
          res.write(`event: done\ndata: ${JSON.stringify(done)}\n\n`);
        }
        res.end();
        return;
      }

      sendJson(res, 404, {
        type: "about:blank",
        title: "Not Found",
        status: 404,
        code: "NOT_FOUND",
        detail: null,
        trace_id: randomUUID(),
        errors: [],
      });
    })();
  });

  return new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const address = server.address();
      if (address === null || typeof address === "string") {
        reject(new Error("failed to bind fixture server"));
        return;
      }
      resolve({
        url: `http://127.0.0.1:${address.port}`,
        requestCount: () => requestCount,
        close: () => new Promise((res) => server.close(() => res())),
      });
    });
  });
}

export const FIXTURE_FORBIDDEN_SPACE_ID = FORBIDDEN_SPACE_ID;
export const FIXTURE_TRIGGER_ANSWER_ERROR = TRIGGER_ANSWER_ERROR;
