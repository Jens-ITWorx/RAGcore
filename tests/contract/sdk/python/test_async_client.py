from __future__ import annotations

import httpx
from ragcore_sdk import AnswerStreamEventType, AsyncRAGCoreClient

from conftest import build_answer_app, build_search_app


def _async_client(app: object) -> AsyncRAGCoreClient:
    return AsyncRAGCoreClient(
        base_url="http://testserver",
        token="sdk-test-token",
        transport=httpx.ASGITransport(app=app),  # type: ignore[arg-type]
    )


async def test_async_search_returns_typed_results() -> None:
    fixture = build_search_app()
    async with _async_client(fixture.app) as client:
        response = await client.search(query="refund", requested_space_ids=[fixture.space_id])

    assert response.results[0].citation.excerpt_sha256


async def test_async_answer_stream_emits_metadata_then_done() -> None:
    fixture = build_answer_app()
    async with _async_client(fixture.app) as client:
        events = [
            event
            async for event in client.answer_stream(
                query="refund window", requested_space_ids=[fixture.space_id]
            )
        ]

    assert [event.type for event in events] == [
        AnswerStreamEventType.RETRIEVAL_METADATA,
        AnswerStreamEventType.DONE,
    ]
    assert events[1].as_done_answer() is not None
