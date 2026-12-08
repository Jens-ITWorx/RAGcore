"""Query Lab productization: selector-first form, no stale capability copy,
reranking shown only when active, fused-stage explainability."""

from __future__ import annotations

from uuid import uuid4

from fastapi.testclient import TestClient

from ragcore.api.v1.control.dependencies import get_principal
from ragcore.domain.authorization import Principal, PrincipalType
from ragcore.domain.control import Role
from ragcore.main import create_app
from ragcore.web.query_lab.dependencies import get_query_lab_service
from ragcore.web.query_lab.models import (
    AnswerabilityTrace,
    CandidateBackendLabel,
    CandidateTrace,
    CitationTrace,
    ContextTrace,
    EffectiveFilterTrace,
    FusionTrace,
    InclusionState,
    ParentExpansionTrace,
    QueryLabQuery,
    QueryLabTrace,
    RerankTrace,
    RevisionTrace,
)
from ragcore.web.query_lab.routes import QueryLabCatalog, get_query_lab_catalog

WORKSPACE_ID = uuid4()
SPACE_ID = uuid4()
SOURCE_ID = uuid4()
DOCUMENT_ID = uuid4()


class StubService:
    def __init__(self, trace: QueryLabTrace) -> None:
        self.trace = trace
        self.calls: list[QueryLabQuery] = []

    def can_use(self, principal: Principal) -> bool:
        return True

    async def run(self, principal: Principal, query: QueryLabQuery) -> QueryLabTrace:
        self.calls.append(query)
        return self.trace


def _fused_candidate() -> CandidateTrace:
    return CandidateTrace(
        rank=1,
        chunk_id=uuid4(),
        document_id=DOCUMENT_ID,
        space_id=SPACE_ID,
        backend=CandidateBackendLabel.FUSED,
        score=0.0325,
        score_label="rrf_score_not_a_probability",
        content_type="text/markdown",
        trust_level="trusted_internal",
        language="en",
        text_preview="restart the service after the breaker",
        text_truncated=False,
        inclusion=InclusionState.INCLUDED,
        reason="fused_rank",
        dense_rank=2,
        dense_score=0.87,
        sparse_rank=1,
        sparse_score=12.5,
        rrf_dense=1 / 62,
        rrf_sparse=1 / 61,
        document_title="Gateway runbook",
        source_name="Infra runbooks",
    )


def _trace(*, rerank_state: str = "skipped") -> QueryLabTrace:
    return QueryLabTrace(
        retrieval_run_id=uuid4(),
        query="restart breaker",
        profile="hybrid-v1",
        effective_filters=EffectiveFilterTrace(
            requested_space_ids=(SPACE_ID,),
            effective_space_ids=(SPACE_ID,),
            denied_space_ids=(),
            trust_required_space_ids=(),
            requested_content_types=(),
            applied_content_types=(),
            requested_languages=("en",),
            applied_languages=("en",),
            unsupported_filter_fields=(),
        ),
        dense_candidates=(),
        sparse_candidates=(),
        fusion=FusionTrace(candidates=(_fused_candidate(),), suppressed_count=1),
        rerank=RerankTrace(
            state=rerank_state, degradation_code=None, candidates=(), elapsed_ms=0.0
        ),
        parent_expansion=ParentExpansionTrace(1, 0, 40),
        context=ContextTrace(
            token_count=120, max_context_tokens=4000, block_count=1, citation_ids=()
        ),
        answerability=AnswerabilityTrace(
            status="answerable",
            reasons=("sufficient_evidence",),
            evidence_count=1,
            document_diversity=1,
            source_independence=1,
            facet_coverage_ratio=1.0,
            thresholds_version="v1",
        ),
        citations=(
            CitationTrace(
                id=uuid4(),
                document_id=DOCUMENT_ID,
                document_version_id=uuid4(),
                chunk_id=uuid4(),
                excerpt_preview="restart the service after the breaker",
                excerpt_truncated=False,
                excerpt_sha256="0" * 64,
                location={"section": "Failover", "line_start": 12, "line_end": 14},
                source_uri=f"ragcore://source/{SOURCE_ID}",
                document_title="Gateway runbook",
                source_name="Infra runbooks",
                display="Gateway runbook · Failover · lines 12-14",
            ),
        ),
        timings_ms={"embed_query": 18.0, "dense_search": 8.0, "sparse_search": 6.0, "fusion": 1.0},
        revisions=RevisionTrace("hybrid/v1", None, "technical/v1", "rag_dense_hybrid_active", "v1"),
        degraded=False,
        degradation_codes=(),
    )


def _catalog() -> QueryLabCatalog:
    return QueryLabCatalog(
        spaces=((SPACE_ID, "Production Knowledge Base"),),
        sources=((SOURCE_ID, "Infra runbooks", "Production Knowledge Base"),),
        documents=((DOCUMENT_ID, "Gateway runbook", "Production Knowledge Base"),),
        languages=("de", "en", "fr", "nl"),
        content_types=("text/markdown", "text/plain"),
        trust_levels=("trusted_internal", "user_uploaded"),
    )


def _client(service: StubService, catalog: QueryLabCatalog | None = None) -> TestClient:
    app = create_app()
    principal = Principal(
        uuid4(), WORKSPACE_ID, PrincipalType.HUMAN, frozenset({Role.SPACE_MANAGER})
    )
    app.dependency_overrides[get_principal] = lambda: principal
    app.dependency_overrides[get_query_lab_service] = lambda: service
    app.dependency_overrides[get_query_lab_catalog] = lambda: catalog or _catalog()
    return TestClient(app)


def test_form_offers_selectors_from_the_catalog_and_an_advanced_section() -> None:
    client = _client(StubService(_trace()))
    body = client.get("/admin/query-lab").text
    assert "Production Knowledge Base" in body
    assert "Infra runbooks" in body
    assert "Gateway runbook" in body
    assert '<select id="space_ids" name="space_ids" multiple' in body
    assert '<select id="source_ids" name="source_ids" multiple' in body
    assert '<select id="document_ids" name="document_ids" multiple' in body
    assert '<select id="languages" name="languages" multiple' in body
    assert '<select id="trust_levels" name="trust_levels" multiple' in body
    assert '<select id="profile" name="profile"' in body
    assert "Advanced: raw identifiers" in body
    # Stale copy is gone.
    assert "Narrowing only" not in body
    assert "not yet applied server-side" not in body
    assert "not yet supported by the filter compiler" not in body


def test_selected_values_become_server_side_filters() -> None:
    service = StubService(_trace())
    client = _client(service)
    response = client.post(
        "/admin/query-lab/run",
        data={
            "query": "restart breaker",
            "profile": "hybrid-v1",
            "max_results": 5,
            "space_ids": [str(SPACE_ID)],
            "source_ids": [str(SOURCE_ID)],
            "document_ids": [str(DOCUMENT_ID)],
            "languages": ["en", "nl"],
            "trust_levels": ["trusted_internal"],
        },
    )
    assert response.status_code == 200
    [query] = service.calls
    assert query.requested_space_ids == (SPACE_ID,)
    assert query.filters.source_ids == (SOURCE_ID,)
    assert query.filters.document_ids == (DOCUMENT_ID,)
    assert query.filters.languages == ("en", "nl")
    assert query.filters.trust_levels == ("trusted_internal",)


def test_advanced_raw_ids_merge_with_selectors() -> None:
    service = StubService(_trace())
    client = _client(service)
    extra_source = uuid4()
    response = client.post(
        "/admin/query-lab/run",
        data={
            "query": "restart breaker",
            "source_ids": [str(SOURCE_ID)],
            "raw_source_ids": f"{extra_source}, {SOURCE_ID}",
        },
    )
    assert response.status_code == 200
    [query] = service.calls
    assert set(query.filters.source_ids) == {SOURCE_ID, extra_source}
    assert len(query.filters.source_ids) == 2


def test_inspector_explains_fused_ranking_and_hides_inactive_reranking() -> None:
    client = _client(StubService(_trace()))
    body = client.post("/admin/query-lab/run", data={"query": "restart breaker"}).text
    assert "Retrieval inspector" in body
    assert "Fusion — RRF ranking" in body
    assert "Final rank" in body
    assert "#2 · 0.870" in body  # dense rank + score
    assert "#1 · 12.500" in body  # sparse rank + score
    assert "+0.0161" in body  # RRF contribution 1/62
    assert "Gateway runbook" in body and "Infra runbooks" in body
    assert "Gateway runbook · Failover · lines 12-14" in body
    assert "no reranker is active" in body
    assert "Reranking (" not in body
    assert "Reranker profile" not in body
    assert "Generation is not run by Query Lab" in body
    assert "18.0 ms" in body and "embed_query" in body


def test_reranking_section_appears_only_when_the_stage_is_active() -> None:
    client = _client(StubService(_trace(rerank_state="reranked")))
    body = client.post("/admin/query-lab/run", data={"query": "restart breaker"}).text
    assert "Reranking (reranked)" in body


def test_unavailable_catalog_degrades_to_advanced_fields() -> None:
    client = _client(StubService(_trace()), QueryLabCatalog(available=False, languages=("en",)))
    body = client.get("/admin/query-lab").text
    assert "Selector lists could not be loaded" in body
    assert 'name="requested_space_ids"' in body
