import { randomUUID } from "node:crypto";
import { describe, expect, it } from "vitest";
import { RAGCoreAPIError, RAGCoreClient, RAGCoreConnectionError } from "../../../../sdk/typescript/src/index.js";
import { startFixtureServer } from "./fixtureServer.js";

describe("retries", () => {
  it("retries a 503 twice then succeeds", async () => {
    const server = await startFixtureServer({ failFirstNRequests: 2 });
    try {
      const client = new RAGCoreClient(server.url, "sdk-test-token", { maxRetries: 3 });
      const response = await client.search("refund", { requestedSpaceIds: [randomUUID()] });

      expect(server.requestCount()).toBe(3);
      expect(response.results.length).toBeGreaterThan(0);
    } finally {
      await server.close();
    }
  });

  it("never retries a real 4xx client error", async () => {
    const server = await startFixtureServer();
    try {
      const client = new RAGCoreClient(server.url, "sdk-test-token", { maxRetries: 3 });
      let caught: unknown;
      try {
        await client.search("   ");
      } catch (error) {
        caught = error;
      }

      expect(caught).toBeInstanceOf(RAGCoreAPIError);
      expect((caught as RAGCoreAPIError).problem.status).toBe(422);
      expect(server.requestCount()).toBe(1);
    } finally {
      await server.close();
    }
  });

  it("exhausts retries on a connection failure and raises RAGCoreConnectionError", async () => {
    // Port 1 is a privileged port nothing is listening on in this sandbox --
    // fetch fails at the connection stage every time, deterministically.
    const client = new RAGCoreClient("http://127.0.0.1:1", "sdk-test-token", { maxRetries: 2, timeoutMs: 2000 });

    let caught: unknown;
    try {
      await client.search("refund");
    } catch (error) {
      caught = error;
    }

    expect(caught).toBeInstanceOf(RAGCoreConnectionError);
  });
});
