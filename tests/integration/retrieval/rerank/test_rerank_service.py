"""RerankService: bounded reranking, deterministic ordering and degraded fallback."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from uuid import uuid4

import pytest

from ragcore.domain.control import DataPolicy
from ragcore.infrastructure.models.reranker import RerankerProfile, RerankerProvider
from ragcore.retrieval.ranking.rrf import FusedCandidate
from ragcore.retrieval.rerank import (
    MAX_RERANK_CANDIDATES,
    RerankCandidateInput,
    RerankOutcomeState,
    RerankProviderError,
    RerankService,
)
from ragcore.retrieval.search.models import Candidate, CandidateBackendKind, CandidateProvenance

pytestmark = pytest.mark.integration


def reranker_profile(**changes: object) -> RerankerProfile:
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
        "max_candidates": 40,
        "max_retries": 1,
    }
    value.update(changes)
    return RerankerProfile(**value)


def _candidate(index: int) -> Candidate:
    chunk_id = uuid4()
    return Candidate(
        point_id=uuid4(),
        score=1.0 / (index + 1),
        rank=index + 1,
        backend=CandidateBackendKind.DENSE,
        provenance=CandidateProvenance(
            workspace_id=uuid4(),
            space_id=uuid4(),
            document_id=uuid4(),
            document_version_id=uuid4(),
            chunk_id=chunk_id,
            source_id=uuid4(),
            parent_chunk_id=None,
            status="published",
            content_type="text/markdown",
            language="en",
            trust_level="source",
        ),
    )


def _fused(index: int) -> FusedCandidate:
    return FusedCandidate(
        candidate=_candidate(index),
        rrf_score=1.0 / (60 + index + 1),
        dense_rank=index + 1,
        sparse_rank=None,
    )


def _inputs(count: int) -> tuple[RerankCandidateInput, ...]:
    return tuple(
        RerankCandidateInput(fused=_fused(index), text=f"passage {index}") for index in range(count)
    )


class FixtureReranker:
    """Deterministic fixture: score is simply the reverse of input order."""

    def __init__(self, scores: Sequence[float] | None = None) -> None:
        self._scores = scores

    async def score(self, query: str, documents: Sequence[str]) -> tuple[float, ...]:
        if self._scores is not None:
            return tuple(self._scores)
        count = len(documents)
        return tuple(float(count - index) for index in range(count))


class HangingReranker:
    async def score(self, query: str, documents: Sequence[str]) -> tuple[float, ...]:
        await asyncio.sleep(10)
        return tuple(0.0 for _ in documents)


class FailingReranker:
    def __init__(self, code: str) -> None:
        self._code = code

    async def score(self, query: str, documents: Sequence[str]) -> tuple[float, ...]:
        raise RerankProviderError(self._code)


async def test_rerank_reorders_by_score_deterministically() -> None:
    service = RerankService(reranker_profile(), FixtureReranker())
    result = await service.rerank("query", _inputs(5))

    assert result.state is RerankOutcomeState.RERANKED
    assert not result.degraded
    # FixtureReranker scores highest for the first document, so order is preserved.
    assert [item.fused.candidate.rank for item in result.candidates] == [1, 2, 3, 4, 5]
    assert [item.rerank_rank for item in result.candidates] == [1, 2, 3, 4, 5]
    assert all(item.rerank_score is not None for item in result.candidates)


async def test_rerank_ties_break_deterministically_by_input_order() -> None:
    service = RerankService(reranker_profile(), FixtureReranker(scores=[1.0, 1.0, 1.0]))
    result = await service.rerank("query", _inputs(3))

    assert [item.fused.candidate.rank for item in result.candidates] == [1, 2, 3]


async def test_rerank_enforces_result_limit() -> None:
    service = RerankService(reranker_profile(), FixtureReranker())
    result = await service.rerank("query", _inputs(8), result_limit=3)

    assert len(result.candidates) == 3
    assert [item.fused.candidate.rank for item in result.candidates] == [1, 2, 3]


async def test_rerank_rejects_candidate_input_over_the_bound() -> None:
    service = RerankService(reranker_profile(), FixtureReranker())
    with pytest.raises(ValueError, match="bounded limit"):
        await service.rerank("query", _inputs(MAX_RERANK_CANDIDATES + 1))


async def test_rerank_rejects_result_limit_outside_bound() -> None:
    service = RerankService(reranker_profile(), FixtureReranker())
    with pytest.raises(ValueError, match="result_limit"):
        await service.rerank("query", _inputs(3), result_limit=0)


async def test_rerank_timeout_leaves_fused_order_with_degraded_flag() -> None:
    service = RerankService(reranker_profile(timeout_seconds=0.1), HangingReranker())
    result = await service.rerank("query", _inputs(5), result_limit=3)

    assert result.state is RerankOutcomeState.DEGRADED
    assert result.degraded
    assert result.degradation_code == "rerank_timeout"
    assert len(result.candidates) == 3
    assert [item.fused.candidate.rank for item in result.candidates] == [1, 2, 3]
    assert all(item.rerank_score is None for item in result.candidates)


async def test_rerank_provider_failure_degrades_with_its_error_code() -> None:
    service = RerankService(reranker_profile(), FailingReranker("rerank_unavailable"))
    result = await service.rerank("query", _inputs(4))

    assert result.degraded
    assert result.degradation_code == "rerank_unavailable"
    assert [item.fused.candidate.rank for item in result.candidates] == [1, 2, 3, 4]


async def test_rerank_malformed_response_degrades() -> None:
    wrong_count = RerankService(reranker_profile(), FixtureReranker(scores=[1.0, 2.0]))
    result = await wrong_count.rerank("query", _inputs(3))
    assert result.degraded
    assert result.degradation_code == "rerank_response_invalid"

    non_finite = RerankService(
        reranker_profile(), FixtureReranker(scores=[float("nan"), 1.0, 2.0])
    )
    result = await non_finite.rerank("query", _inputs(3))
    assert result.degraded
    assert result.degradation_code == "rerank_response_invalid"


async def test_rerank_empty_candidates_returns_empty_reranked_result() -> None:
    service = RerankService(reranker_profile(), FixtureReranker())
    result = await service.rerank("query", ())

    assert result.candidates == ()
    assert result.state is RerankOutcomeState.RERANKED
