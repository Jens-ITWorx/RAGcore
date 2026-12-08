"""OllamaRerankAdapter: local-host validation, retries, and response-shape checks."""

from __future__ import annotations

import asyncio
import json
from uuid import uuid4

import httpx
import pytest

from ragcore.application.limits import ConcurrencyBudget
from ragcore.domain.control import DataPolicy
from ragcore.infrastructure.models.reranker import RerankerProfile, RerankerProvider
from ragcore.infrastructure.models.reranker.ollama import OllamaRerankAdapter
from ragcore.retrieval.rerank import RerankProviderError

pytestmark = pytest.mark.integration


def profile(**changes: object) -> RerankerProfile:
    value: dict[str, object] = {
        "id": uuid4(),
        "profile": "local",
        "version": "v1",
        "provider": RerankerProvider.OLLAMA,
        "model_identifier": "bge-reranker-v2-m3",
        "model_digest": "a" * 64,
        "context_limit": 512,
        "data_policy": DataPolicy.LOCAL_ONLY,
        "timeout_seconds": 1.0,
        "max_candidates": 4,
        "max_retries": 2,
    }
    value.update(changes)
    return RerankerProfile(**value)


class FakeClient:
    def __init__(self, responses: list[httpx.Response]) -> None:
        self.responses = responses
        self.requests: list[dict[str, object]] = []

    async def post(self, url: str, **kwargs: object) -> httpx.Response:
        self.requests.append({"url": url, **kwargs})
        return self.responses.pop(0)


async def no_sleep(_: float) -> None:
    return None


def response(status: int, body: object) -> httpx.Response:
    return httpx.Response(status, json=body, request=httpx.Request("POST", "http://test"))


def test_adapter_rejects_nonlocal_provider_hosts() -> None:
    with pytest.raises(ValueError, match="allowlisted local"):
        OllamaRerankAdapter(
            profile(),
            FakeClient([]),  # type: ignore[arg-type]
            base_url="http://169.254.169.254",
        )


def test_profile_is_immutable_and_rejects_floating_identifiers() -> None:
    value = profile()
    with pytest.raises(AttributeError):
        value.model_identifier = "bge-reranker:latest"  # type: ignore[misc]
    with pytest.raises(ValueError, match="floating"):
        profile(model_identifier="bge-reranker:latest")
    with pytest.raises(ValueError, match="digest"):
        profile(model_digest="not-a-digest")
    with pytest.raises(ValueError, match="context_limit"):
        profile(context_limit=0)


async def test_adapter_sends_query_and_documents_and_reorders_by_index() -> None:
    client = FakeClient(
        [
            response(
                200,
                {
                    "results": [
                        {"index": 1, "relevance_score": 0.9},
                        {"index": 0, "relevance_score": 0.1},
                    ]
                },
            )
        ]
    )
    adapter = OllamaRerankAdapter(profile(), client, base_url="http://ollama", sleep=no_sleep)  # type: ignore[arg-type]

    scores = await adapter.score("a query", ("doc one", "doc two"))

    assert scores == (0.1, 0.9)
    assert client.requests[0]["json"] == {
        "model": "bge-reranker-v2-m3",
        "query": "a query",
        "documents": ["doc one", "doc two"],
    }


async def test_adapter_retries_on_retryable_status_then_succeeds() -> None:
    client = FakeClient(
        [
            response(503, {"error": "busy"}),
            response(429, {"error": "busy"}),
            response(200, {"results": [{"index": 0, "relevance_score": 0.5}]}),
        ]
    )
    adapter = OllamaRerankAdapter(profile(), client, base_url="http://ollama", sleep=no_sleep)  # type: ignore[arg-type]

    assert await adapter.score("q", ("one",)) == (0.5,)
    assert len(client.requests) == 3


async def test_adapter_raises_after_exhausting_retries() -> None:
    client = FakeClient([response(503, {}), response(503, {}), response(503, {})])
    adapter = OllamaRerankAdapter(
        profile(max_retries=2), client, base_url="http://ollama", sleep=no_sleep  # type: ignore[arg-type]
    )
    with pytest.raises(RerankProviderError, match="rerank_unavailable"):
        await adapter.score("q", ("one",))


async def test_adapter_rejects_cardinality_mismatch_and_duplicate_index() -> None:
    mismatch = OllamaRerankAdapter(
        profile(),
        FakeClient([response(200, {"results": [{"index": 0, "relevance_score": 0.5}]})]),  # type: ignore[arg-type]
        base_url="http://ollama",
        sleep=no_sleep,
    )
    with pytest.raises(RerankProviderError, match="rerank_cardinality_mismatch"):
        await mismatch.score("q", ("one", "two"))

    duplicate = OllamaRerankAdapter(
        profile(),
        FakeClient(
            [
                response(
                    200,
                    {
                        "results": [
                            {"index": 0, "relevance_score": 0.1},
                            {"index": 0, "relevance_score": 0.9},
                        ]
                    },
                )
            ]
        ),  # type: ignore[arg-type]
        base_url="http://ollama",
        sleep=no_sleep,
    )
    with pytest.raises(RerankProviderError, match="rerank_result_duplicate_index"):
        await duplicate.score("q", ("one", "two"))


async def test_adapter_rejects_nonfinite_score() -> None:
    # json.dumps allows NaN by default (unlike httpx's stricter json= encoder), so a raw
    # content body is used here to construct an out-of-spec response body deterministically.
    body = json.dumps({"results": [{"index": 0, "relevance_score": float("nan")}]}).encode()
    non_finite_response = httpx.Response(
        200, content=body, request=httpx.Request("POST", "http://test")
    )
    adapter = OllamaRerankAdapter(
        profile(),
        FakeClient([non_finite_response]),  # type: ignore[arg-type]
        base_url="http://ollama",
        sleep=no_sleep,
    )
    with pytest.raises(RerankProviderError, match="rerank_result_score_invalid"):
        await adapter.score("q", ("one",))


async def test_adapter_rejects_input_exceeding_profile_bounds() -> None:
    adapter = OllamaRerankAdapter(
        profile(max_candidates=1), FakeClient([]), base_url="http://ollama", sleep=no_sleep  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="candidate limit"):
        await adapter.score("q", ("one", "two"))

    empty_query = OllamaRerankAdapter(
        profile(), FakeClient([]), base_url="http://ollama", sleep=no_sleep  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="query"):
        await empty_query.score("", ("one",))


async def test_adapter_returns_empty_tuple_for_no_documents() -> None:
    adapter = OllamaRerankAdapter(
        profile(), FakeClient([]), base_url="http://ollama", sleep=no_sleep  # type: ignore[arg-type]
    )
    assert await adapter.score("q", ()) == ()


async def test_adapter_surfaces_concurrency_exhaustion_as_a_provider_error() -> None:
    budget = ConcurrencyBudget(name="rerank-calls", max_concurrent=1, max_queued=0)
    release = asyncio.Event()

    async def occupy() -> None:
        async with budget.acquire():
            await release.wait()

    holder = asyncio.create_task(occupy())
    await asyncio.sleep(0)

    adapter = OllamaRerankAdapter(
        profile(),
        FakeClient([]),  # type: ignore[arg-type]
        base_url="http://ollama",
        sleep=no_sleep,
        concurrency_budget=budget,
    )
    with pytest.raises(RerankProviderError, match="rerank_concurrency_exhausted"):
        await adapter.score("q", ("one",))

    release.set()
    await holder
