import { randomUUID } from "node:crypto";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { RAGCoreAPIError, RAGCoreClient } from "../../../../sdk/typescript/src/index.js";
import { startFixtureServer, type FixtureServer } from "./fixtureServer.js";

describe("context", () => {
  let server: FixtureServer;
  let client: RAGCoreClient;

  beforeEach(async () => {
    server = await startFixtureServer();
    client = new RAGCoreClient(server.url, "sdk-test-token");
  });

  afterEach(async () => {
    await server.close();
  });

  it("returns typed blocks and citations", async () => {
    const spaceId = randomUUID();
    const response = await client.context("refund", { requestedSpaceIds: [spaceId] });

    expect(["answerable", "partially_answerable", "not_answerable", "conflicting_evidence"]).toContain(
      response.answerability
    );
    expect(response.token_count).toBeGreaterThanOrEqual(0);
    if (response.blocks.length > 0) {
      expect(response.blocks[0]?.citation_ids.length).toBeGreaterThan(0);
      expect(response.citations.length).toBeGreaterThan(0);
    }
  });

  it("raises a typed problem on a validation failure", async () => {
    let caught: unknown;
    try {
      await client.context("   ");
    } catch (error) {
      caught = error;
    }

    expect(caught).toBeInstanceOf(RAGCoreAPIError);
    expect((caught as RAGCoreAPIError).problem.status).toBe(422);
  });
});
