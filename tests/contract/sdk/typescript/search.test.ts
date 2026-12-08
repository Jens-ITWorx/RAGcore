import { randomUUID } from "node:crypto";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { RAGCoreAPIError, RAGCoreClient } from "../../../../sdk/typescript/src/index.js";
import { FIXTURE_FORBIDDEN_SPACE_ID, startFixtureServer, type FixtureServer } from "./fixtureServer.js";

describe("search", () => {
  let server: FixtureServer;
  let client: RAGCoreClient;

  beforeEach(async () => {
    server = await startFixtureServer();
    client = new RAGCoreClient(server.url, "sdk-test-token");
  });

  afterEach(async () => {
    await server.close();
  });

  it("returns typed results", async () => {
    const spaceId = randomUUID();
    const response = await client.search("refund", { requestedSpaceIds: [spaceId] });

    expect(response.effective_space_ids).toEqual([spaceId]);
    expect(response.results[0]?.citation.excerpt_sha256).toBeTruthy();
    expect(response.results[0]?.rank).toBe(1);
    expect(response.degraded).toBe(false);
  });

  it("narrows a forbidden space to an empty result silently", async () => {
    const response = await client.search("refund", { requestedSpaceIds: [FIXTURE_FORBIDDEN_SPACE_ID] });

    expect(response.effective_space_ids).toEqual([]);
    expect(response.results).toEqual([]);
  });

  it("raises a typed problem with populated errors on a validation failure", async () => {
    let caught: unknown;
    try {
      await client.search("   ");
    } catch (error) {
      caught = error;
    }

    expect(caught).toBeInstanceOf(RAGCoreAPIError);
    const problem = (caught as RAGCoreAPIError).problem;
    expect(problem.status).toBe(422);
    expect(problem.code).toBe("VALIDATION_ERROR");
    expect(problem.trace_id).toBeTruthy();
    expect(problem.errors.length).toBeGreaterThan(0);
  });

  it("never leaks the bearer token through the client or a thrown error", async () => {
    const secretToken = "super-secret-bearer-value-should-never-leak";
    const secretClient = new RAGCoreClient(server.url, secretToken);

    expect(String(secretClient)).not.toContain(secretToken);
    expect(JSON.stringify(secretClient)).not.toContain(secretToken);

    try {
      await secretClient.search("   ");
      throw new Error("expected search to reject");
    } catch (error) {
      expect(String(error)).not.toContain(secretToken);
      expect(JSON.stringify((error as RAGCoreAPIError).problem)).not.toContain(secretToken);
    }
  });
});
