"""M11-07: only currently searchable document versions may leave candidate search.

Qdrant is derived: after a document gets a new version, is retired or its
source item disappears, the old points stay in the collection with a
``published`` payload until something prunes them. PostgreSQL is the authority
on which versions are searchable, so candidate search asks it -- once per
search, bounded -- and fails closed when it cannot answer.
"""

from __future__ import annotations

import asyncio
from collections.abc import Collection
from uuid import UUID, uuid4

from ragcore.application.retrieval import CandidateSearchRequest, CandidateSearchService
from ragcore.application.retrieval.authorization import AuthorizedRetrievalScope
from ragcore.infrastructure.qdrant.filters import compile_retrieval_filter
from ragcore.infrastructure.qdrant.models import CollectionKind, CollectionProfile
from ragcore.retrieval.search import (
    BackendSearchRequest,
    Candidate,
    CandidateBackendError,
    CandidateBackendKind,
    CandidateBackendState,
    CandidateProvenance,
    DenseQuery,
)
from ragcore.retrieval.sparse import SparseEncoder

WORKSPACE_ID = uuid4()
SPACE_ID = uuid4()
PROFILE = CollectionProfile(
    kind=CollectionKind.DENSE, profile="hybrid", version="v1", dimensions=2, model_digest="0" * 64
)


def _candidate(backend: CandidateBackendKind, version_id: UUID, rank: int = 1) -> Candidate:
    return Candidate(
        point_id=uuid4(),
        score=1.0 / rank,
        rank=rank,
        backend=backend,
        provenance=CandidateProvenance(
            workspace_id=WORKSPACE_ID,
            space_id=SPACE_ID,
            document_id=uuid4(),
            document_version_id=version_id,
            chunk_id=uuid4(),
            source_id=uuid4(),
            parent_chunk_id=None,
            status="published",
            content_type="text/plain",
            language="en",
            trust_level="source",
        ),
    )


class Backend:
    def __init__(self, *candidates: Candidate) -> None:
        self.candidates = candidates

    async def search(self, request: BackendSearchRequest) -> tuple[Candidate, ...]:
        return self.candidates


class FailingBackend:
    async def search(self, request: BackendSearchRequest) -> tuple[Candidate, ...]:
        raise CandidateBackendError("backend_unavailable")


class Versions:
    """PostgreSQL stand-in: which of the asked versions are searchable now."""

    def __init__(self, *searchable: UUID, error: Exception | None = None, delay: float = 0.0):
        self.searchable = set(searchable)
        self.error = error
        self.delay = delay
        self.calls: list[frozenset[UUID]] = []

    async def searchable_version_ids(self, version_ids: Collection[UUID]) -> frozenset[UUID]:
        self.calls.append(frozenset(version_ids))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return frozenset(self.searchable)


def _request() -> CandidateSearchRequest:
    return CandidateSearchRequest(
        profile=PROFILE,
        dense_query=DenseQuery((0.1, 0.2)),
        sparse_query=SparseEncoder().encode_query("payment failover"),
        filter_plan=compile_retrieval_filter(
            AuthorizedRetrievalScope(WORKSPACE_ID, frozenset({SPACE_ID}))
        ),
    )


CURRENT, SUPERSEDED, RETIRED = uuid4(), uuid4(), uuid4()


async def test_superseded_and_retired_candidates_never_leave_candidate_search() -> None:
    dense = Backend(
        _candidate(CandidateBackendKind.DENSE, SUPERSEDED, 1),
        _candidate(CandidateBackendKind.DENSE, CURRENT, 2),
    )
    sparse = Backend(
        _candidate(CandidateBackendKind.SPARSE, RETIRED, 1),
        _candidate(CandidateBackendKind.SPARSE, CURRENT, 2),
    )
    versions = Versions(CURRENT)

    result = await CandidateSearchService(dense, sparse, searchable_versions=versions).search(
        _request()
    )

    assert {c.provenance.document_version_id for c in result.dense.candidates} == {CURRENT}
    assert {c.provenance.document_version_id for c in result.sparse.candidates} == {CURRENT}
    assert result.degraded is False
    # One bounded authoritative query for the union of both backends.
    assert versions.calls == [frozenset({CURRENT, SUPERSEDED, RETIRED})]


async def test_ranks_are_renumbered_after_stale_candidates_are_removed() -> None:
    dense = Backend(
        _candidate(CandidateBackendKind.DENSE, SUPERSEDED, 1),
        _candidate(CandidateBackendKind.DENSE, CURRENT, 2),
    )
    result = await CandidateSearchService(
        dense, Backend(), searchable_versions=Versions(CURRENT)
    ).search(_request())
    assert [c.rank for c in result.dense.candidates] == [1]
    assert result.dense.timing.candidate_count == 1


async def test_an_unanswerable_authority_fails_closed() -> None:
    dense = Backend(_candidate(CandidateBackendKind.DENSE, CURRENT))
    sparse = Backend(_candidate(CandidateBackendKind.SPARSE, CURRENT))
    for versions in (
        Versions(CURRENT, error=RuntimeError("postgres unavailable")),
        Versions(CURRENT, delay=1.0),
    ):
        result = await CandidateSearchService(
            dense, sparse, searchable_versions=versions, searchable_versions_timeout=0.05
        ).search(_request())
        for backend in (result.dense, result.sparse):
            assert backend.candidates == ()
            assert backend.timing.state is CandidateBackendState.DEGRADED
            assert backend.timing.error_code == "searchable_versions_unavailable"


async def test_versions_the_authority_was_not_asked_about_are_never_admitted() -> None:
    dense = Backend(_candidate(CandidateBackendKind.DENSE, SUPERSEDED))
    # A misbehaving lookup answering with more than it was asked.
    result = await CandidateSearchService(
        dense, Backend(), searchable_versions=Versions(CURRENT)
    ).search(_request())
    assert result.dense.candidates == ()


async def test_no_candidates_means_no_authority_round_trip() -> None:
    versions = Versions(CURRENT)
    result = await CandidateSearchService(
        Backend(), Backend(), searchable_versions=versions
    ).search(_request())
    assert versions.calls == []
    assert result.degraded is False


async def test_a_degraded_backend_keeps_its_own_error_and_the_other_is_still_gated() -> None:
    dense = Backend(
        _candidate(CandidateBackendKind.DENSE, SUPERSEDED, 1),
        _candidate(CandidateBackendKind.DENSE, CURRENT, 2),
    )
    result = await CandidateSearchService(
        dense, FailingBackend(), searchable_versions=Versions(CURRENT)
    ).search(_request())
    assert result.sparse.timing.error_code == "backend_unavailable"
    assert {c.provenance.document_version_id for c in result.dense.candidates} == {CURRENT}


class TimeoutBackend:
    async def search(self, request: BackendSearchRequest) -> tuple[Candidate, ...]:
        await asyncio.sleep(10)
        return ()


async def test_an_earlier_backend_failure_keeps_its_own_cause_when_the_authority_fails() -> None:
    dense = Backend(_candidate(CandidateBackendKind.DENSE, CURRENT))
    request = CandidateSearchRequest(
        profile=PROFILE,
        dense_query=DenseQuery((0.1, 0.2)),
        sparse_query=SparseEncoder().encode_query("payment failover"),
        filter_plan=compile_retrieval_filter(
            AuthorizedRetrievalScope(WORKSPACE_ID, frozenset({SPACE_ID}))
        ),
        timeout_seconds=0.05,
    )
    result = await CandidateSearchService(
        dense,
        TimeoutBackend(),
        searchable_versions=Versions(CURRENT, error=RuntimeError("postgres unavailable")),
    ).search(request)
    assert result.sparse.timing.error_code == "backend_timeout"
    assert result.sparse.timing.state is CandidateBackendState.TIMEOUT
    assert result.dense.timing.error_code == "searchable_versions_unavailable"
    assert result.dense.candidates == ()
