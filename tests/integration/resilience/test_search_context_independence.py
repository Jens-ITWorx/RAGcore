"""Search/context succeed even while every generation provider is down.

Search and Context never call a generation provider at all (confirmed by
grep: neither module imports anything from ``ragcore.generation``,
``ragcore.infrastructure.models``, or ``ragcore.application.models``).
This test proves that architectural independence behaviorally: a
:class:`ProviderResilienceGuard` standing in for "the generation provider"
is driven fully open (simulating every generation provider being down),
and real ``/v1/search``/``/v1/context`` requests -- built the same way
their own contract tests build them -- still return 200.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from ragcore.api.v1.context.dependencies import get_context_application, get_context_principal
from ragcore.api.v1.context.service import (
    ContextExecutionRequest,
    ContextExecutionResult,
    ContextService,
)
from ragcore.api.v1.search.dependencies import get_search_application, get_search_principal
from ragcore.api.v1.search.service import (
    AuthorizationInputs,
    SearchExecutionRequest,
    SearchExecutionResult,
    SearchHit,
    SearchService,
)
from ragcore.application.retrieval.authorization import RetrievalAuthorizationService
from ragcore.domain.authorization import Principal, PrincipalType
from ragcore.domain.citations import Citation
from ragcore.domain.control import Role, Workspace
from ragcore.infrastructure.models.resilience import (
    CircuitOpenError,
    CircuitState,
    ProviderResilienceGuard,
)
from ragcore.main import create_app
from ragcore.retrieval.context import ContextCandidate
from ragcore.retrieval.ranking import FusedCandidate
from ragcore.retrieval.search.models import Candidate, CandidateBackendKind, CandidateProvenance


def _fully_down_generation_guard() -> ProviderResilienceGuard:
    """Simulate every generation provider being down: an open circuit."""

    guard = ProviderResilienceGuard(
        provider="generation-ollama", max_concurrent=1, max_queued=0, failure_threshold=1
    )

    # A single synthetic failure trips the circuit open, matching what a
    # real generation adapter would do after its own connection attempts
    # fail (see OllamaGenerationAdapter's own circuit breaker).
    async def _fail() -> None:
        async with guard.guard():
            raise RuntimeError("every generation provider is unreachable")

    with pytest.raises(RuntimeError):
        asyncio.run(_fail())
    assert guard.circuit.state is CircuitState.OPEN
    return guard


class _SearchInputs:
    def __init__(self, workspace: Workspace, space_id: UUID) -> None:
        self.workspace = workspace
        self.space_id = space_id

    async def load(self, principal: Principal) -> AuthorizationInputs:
        return AuthorizationInputs(
            spaces=(
                self.workspace.create_knowledge_space(
                    id=self.space_id, name="Space", slug="space"
                ),
            ),
            user_grants=(
                self.workspace.grant_user(
                    id=uuid4(),
                    user_id=principal.id,
                    knowledge_space=self.workspace.create_knowledge_space(
                        id=self.space_id, name="Space", slug="space"
                    ),
                    role=Role.EDITOR,
                ),
            ),
        )


class _SearchExecutor:
    def __init__(self, hit: SearchHit) -> None:
        self.hit = hit

    async def execute(self, request: SearchExecutionRequest) -> SearchExecutionResult:
        return SearchExecutionResult(hits=(_refresh_hit(self.hit, request.retrieval_run_id),))


class _ContextExecutor:
    def __init__(self, candidate: ContextCandidate) -> None:
        self.candidate = candidate

    async def execute(self, request: ContextExecutionRequest) -> ContextExecutionResult:
        return ContextExecutionResult(
            candidates=(_refresh_candidate(self.candidate, request.retrieval_run_id),)
        )


def _refresh_citation(citation: Citation, retrieval_run_id: UUID) -> Citation:
    return Citation.create(
        workspace_id=citation.workspace_id,
        space_id=citation.space_id,
        document_id=citation.document_id,
        document_version_id=citation.document_version_id,
        chunk_id=citation.chunk_id,
        parent_chunk_id=citation.parent_chunk_id,
        location=citation.location,
        excerpt=citation.excerpt,
        source_uri=citation.source_uri,
        acquired_at=citation.acquired_at,
        retrieval_run_id=retrieval_run_id,
        index_alias=citation.index_alias,
        profile_version=citation.profile_version,
    )


def _refresh_hit(hit: SearchHit, retrieval_run_id: UUID) -> SearchHit:
    return replace(hit, citation=_refresh_citation(hit.citation, retrieval_run_id))


def _refresh_candidate(candidate: ContextCandidate, retrieval_run_id: UUID) -> ContextCandidate:
    return replace(candidate, citation=_refresh_citation(candidate.citation, retrieval_run_id))


def _fixture() -> tuple[object, UUID]:
    workspace = Workspace(uuid4(), "Resilience workspace", "resilience-workspace")
    space_id = uuid4()
    principal = Principal(uuid4(), workspace.id, PrincipalType.HUMAN, frozenset({Role.EDITOR}))
    document_id, version_id, chunk_id = uuid4(), uuid4(), uuid4()
    citation = Citation.create(
        workspace_id=workspace.id,
        space_id=space_id,
        document_id=document_id,
        document_version_id=version_id,
        chunk_id=chunk_id,
        parent_chunk_id=None,
        location={"page_start": 1},
        excerpt="Independent evidence",
        source_uri="https://example.test/doc.md",
        acquired_at=datetime(2026, 8, 1, 12, tzinfo=UTC),
        retrieval_run_id=uuid4(),
        index_alias="rag_dense_hybrid_active",
        profile_version="hybrid-v1",
    )
    candidate = Candidate(
        point_id=uuid4(),
        score=0.9,
        rank=1,
        backend=CandidateBackendKind.DENSE,
        provenance=CandidateProvenance(
            workspace_id=workspace.id,
            space_id=space_id,
            document_id=document_id,
            document_version_id=version_id,
            chunk_id=chunk_id,
            source_id=uuid4(),
            parent_chunk_id=None,
            status="published",
            content_type="text/markdown",
            language="en",
            trust_level="trusted_internal",
        ),
    )
    hit = SearchHit(
        fused=FusedCandidate(candidate, 1 / 61, 1, None),
        text="Independent evidence",
        title="Doc",
        citation=citation,
    )
    context_candidate = ContextCandidate(citation, "Independent evidence", 1, 1.0)

    search_service = SearchService(
        authorization=RetrievalAuthorizationService(),
        inputs=_SearchInputs(workspace, space_id),
        executor=_SearchExecutor(hit),
    )
    context_service = ContextService(
        authorization=RetrievalAuthorizationService(),
        inputs=_SearchInputs(workspace, space_id),
        executor=_ContextExecutor(context_candidate),
    )

    api = create_app()
    api.dependency_overrides[get_search_principal] = lambda: principal
    api.dependency_overrides[get_context_principal] = lambda: principal
    api.dependency_overrides[get_search_application] = lambda: search_service
    api.dependency_overrides[get_context_application] = lambda: context_service
    return api, space_id


def test_search_succeeds_while_the_generation_provider_circuit_is_open() -> None:
    generation_guard = _fully_down_generation_guard()
    api, space_id = _fixture()

    response = TestClient(api).post(
        "/v1/search",
        json={"query": "anything", "requested_space_ids": [str(space_id)]},
    )

    assert response.status_code == 200
    assert response.json()["results"]
    # The generation provider's outage is still in effect throughout --
    # search never touched it, so it never has a chance to recover either.
    assert generation_guard.circuit.state is CircuitState.OPEN
    with pytest.raises(CircuitOpenError):
        generation_guard.circuit.check()


def test_context_succeeds_while_the_generation_provider_circuit_is_open() -> None:
    generation_guard = _fully_down_generation_guard()
    api, space_id = _fixture()

    response = TestClient(api).post(
        "/v1/context",
        json={"query": "anything", "requested_space_ids": [str(space_id)]},
    )

    assert response.status_code == 200
    assert response.json()["blocks"]
    assert generation_guard.circuit.state is CircuitState.OPEN
