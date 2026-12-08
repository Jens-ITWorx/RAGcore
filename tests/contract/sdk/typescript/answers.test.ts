import { randomUUID } from "node:crypto";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { asDoneAnswer, RAGCoreClient } from "../../../../sdk/typescript/src/index.js";
import { FIXTURE_TRIGGER_ANSWER_ERROR, startFixtureServer, type FixtureServer } from "./fixtureServer.js";

describe("answers", () => {
  let server: FixtureServer;
  let client: RAGCoreClient;

  beforeEach(async () => {
    server = await startFixtureServer();
    client = new RAGCoreClient(server.url, "sdk-test-token");
  });

  afterEach(async () => {
    await server.close();
  });

  it("returns a typed response for a non-streaming answer", async () => {
    const spaceId = randomUUID();
    const response = await client.answer("refund window", { requestedSpaceIds: [spaceId] });

    expect(response.answer).toBeTruthy();
    expect(response.citations.length).toBeGreaterThan(0);
    expect(response.claims.every((claim) => claim.citation_ids.length > 0)).toBe(true);
  });

  it("streams retrieval_metadata then done in order", async () => {
    const spaceId = randomUUID();
    const events = [];
    for await (const event of client.answerStream("refund window", { requestedSpaceIds: [spaceId] })) {
      events.push(event);
    }

    expect(events.map((event) => event.type)).toEqual(["retrieval_metadata", "done"]);
    const doneAnswer = asDoneAnswer(events[1]!);
    expect(doneAnswer).not.toBeNull();
    expect(doneAnswer?.citations.length).toBeGreaterThan(0);
    expect(asDoneAnswer(events[0]!)).toBeNull();
  });

  it("streams a terminal error event on a generation failure", async () => {
    const spaceId = randomUUID();
    const events = [];
    for await (const event of client.answerStream(`refund window ${FIXTURE_TRIGGER_ANSWER_ERROR}`, {
      requestedSpaceIds: [spaceId],
    })) {
      events.push(event);
    }

    expect(events.map((event) => event.type)).toEqual(["retrieval_metadata", "error"]);
    expect(events[1]?.data["code"]).toBe("validation_retries_exhausted");
  });
});
