"""Query Lab pipeline orchestration.

``PipelineQueryLabExecutor`` composes the already-validated M3/M4 retrieval
building blocks (candidate search, RRF fusion, parent expansion, context
assembly, answerability classification) into one inspectable run. It does
not reimplement any ranking, filtering or authorization logic -- every
stage delegates to the exact class that stage's own task built and tested;
this module only wires them together and records a bounded trace.

``QueryLabExecutor`` is a narrow seam (mirroring ``SearchExecutor`` /
``ContextExecutor`` in the versioned search/context APIs) so tests can
substitute a deterministic fake without touching the service or HTTP layer.

Reranking was removed (M8-01): the deployed Ollama has no ``/api/rerank``
endpoint (confirmed live, plain HTTP 404). The trace still reports a
``rerank`` section for shape-compatibility with the ``QueryLabTrace``
contract, always in the ``skipped`` state.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol, TypedDict
from uuid import UUID

import httpx
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse

from ragcore.api.v1.search.presentation import (
    CitationDetailLookup,
    CitationDetails,
    citation_response,
)
from ragcore.application.models.selection import (
    ActiveEmbeddingSelectionProvider,
    EmbeddingSelectionError,
    ResolvedEmbeddingSelection,
)
from ragcore.application.retrieval import (
    CandidateSearchRequest,
    CandidateSearchService,
    SearchableVersionLookup,
)
from ragcore.application.retrieval.authorization import AuthorizedRetrievalScope
from ragcore.domain.authorization import Principal
from ragcore.domain.citations import Citation
from ragcore.infrastructure.models.embedding_factory import (
    EmbeddingAdapterFactory,
    adapter_for_selection,
)
from ragcore.infrastructure.models.persistence import JsonEmbeddingProfileStore
from ragcore.infrastructure.qdrant.filters import compile_retrieval_filter
from ragcore.infrastructure.qdrant.models import CollectionKind, CollectionProfile
from ragcore.infrastructure.retrieval.production_executor import (
    QdrantParentChunkLookup,
    source_uri,
)
from ragcore.platform.telemetry import TelemetryMetrics
from ragcore.retrieval.answerability import (
    AnswerabilityClassifier,
    AnswerabilityThresholds,
    EvidenceSignal,
)
from ragcore.retrieval.context import (
    ContextAssembler,
    ContextCandidate,
    ParentExpansionService,
    WordTokenCounter,
)
from ragcore.retrieval.ranking import DEFAULT_RRF_K, fuse_candidates
from ragcore.retrieval.rerank import MAX_RERANK_CANDIDATES
from ragcore.retrieval.search import (
    Candidate,
    CandidateBackendKind,
    DenseQuery,
    QdrantCandidateBackend,
)
from ragcore.retrieval.sparse import SparseEncoder

from .models import (
    MAX_CITATIONS,
    MAX_EXCERPT_PREVIEW_CHARS,
    MAX_TEXT_PREVIEW_CHARS,
    MAX_TRACE_CANDIDATES,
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
    preview,
)

Clock = Callable[[], float]


class _PointPayload(TypedDict):
    """Only the fields Query Lab reads out of a Qdrant point payload."""

    text: str
    location: Mapping[str, int | str]


@dataclass(frozen=True, slots=True)
class _BackendScores:
    """Raw per-backend scores of one run, keyed by point id."""

    dense: Mapping[UUID, float]
    sparse: Mapping[UUID, float]


DEFAULT_ANSWERABILITY_THRESHOLDS = AnswerabilityThresholds(version="v1")
DEFAULT_MAX_CONTEXT_TOKENS = 4_000
_CANDIDATE_SEARCH_LIMIT = MAX_TRACE_CANDIDATES * 2
_MAX_PAYLOAD_FETCH = MAX_TRACE_CANDIDATES * 6


@dataclass(frozen=True, slots=True)
class QueryLabExecutionRequest:
    """Everything one pipeline run needs; authorization is already resolved."""

    principal: Principal
    query: QueryLabQuery
    scope: AuthorizedRetrievalScope
    retrieval_run_id: UUID


class QueryLabExecutor(Protocol):
    async def execute(self, request: QueryLabExecutionRequest) -> QueryLabTrace: ...


# Both QdrantParentChunkLookup and the source_uri placeholder are shared with
# the production /v1/search and /v1/context executors and live in
# infrastructure/retrieval/production_executor.py, not here, since they
# concretely wire a real Qdrant client -- an infrastructure-layer concern
# (see tests/architecture/test_module_boundaries.py).
_source_uri = source_uri


class PipelineQueryLabExecutor:
    """Run one query through the real dense+sparse+fusion+context pipeline."""

    def __init__(
        self,
        *,
        qdrant_client: AsyncQdrantClient,
        embedding_profile_store: JsonEmbeddingProfileStore,
        embedding_adapter_factory: EmbeddingAdapterFactory,
        searchable_versions: SearchableVersionLookup,
        embedding_selection_resolver: ActiveEmbeddingSelectionProvider | None = None,
        sparse_encoder: SparseEncoder | None = None,
        answerability_thresholds: AnswerabilityThresholds = DEFAULT_ANSWERABILITY_THRESHOLDS,
        collection_kind: CollectionKind = CollectionKind.DENSE,
        max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
        clock: Clock = time.monotonic,
        metrics: TelemetryMetrics | None = None,
        detail_lookup: CitationDetailLookup | None = None,
    ) -> None:
        # Optional registry lookup so candidates/citations can be labelled
        # with document titles and source names (human-first presentation);
        # absent in tests, never required for correctness.
        self._detail_lookup = detail_lookup
        # Same authoritative version check as production retrieval (M11-07):
        # Query Lab must not show superseded or retired content either.
        self._searchable_versions = searchable_versions
        self._client = qdrant_client
        self._embedding_profile_store = embedding_profile_store
        self._embedding_adapter_factory = embedding_adapter_factory
        self._embedding_selection_resolver = embedding_selection_resolver
        self._sparse_encoder = sparse_encoder or SparseEncoder()
        self._answerability_thresholds = answerability_thresholds
        self._collection_kind = collection_kind
        self._max_context_tokens = max_context_tokens
        self._clock = clock
        self._metrics = metrics if metrics is not None else TelemetryMetrics()

    async def execute(self, request: QueryLabExecutionRequest) -> QueryLabTrace:
        query = request.query
        scope = request.scope
        retrieval_run_id = request.retrieval_run_id
        timings: dict[str, float] = {}
        degradation_codes: list[str] = []

        compiled = compile_retrieval_filter(
            scope,
            content_types=query.filters.content_types,
            languages=query.filters.languages,
            source_ids=query.filters.source_ids,
            document_ids=query.filters.document_ids,
            trust_levels=query.filters.trust_levels,
        )
        # Every typed filter field compiles into the Qdrant plan now; nothing
        # a caller can request here is silently dropped anymore.
        unsupported: tuple[str, ...] = ()
        effective_filters = EffectiveFilterTrace(
            requested_space_ids=tuple(sorted(query.requested_space_ids, key=str)),
            effective_space_ids=tuple(sorted(scope.effective_space_ids, key=str)),
            denied_space_ids=tuple(
                sorted(set(query.requested_space_ids) - scope.effective_space_ids, key=str)
            ),
            trust_required_space_ids=tuple(sorted(scope.trust_required_space_ids, key=str)),
            requested_content_types=tuple(sorted(query.filters.content_types)),
            applied_content_types=compiled.content_types,
            requested_languages=tuple(sorted(query.filters.languages)),
            applied_languages=compiled.languages,
            unsupported_filter_fields=unsupported,
        )

        started = self._clock()
        resolved_selection: ResolvedEmbeddingSelection | None = None
        if self._embedding_selection_resolver is not None:
            try:
                resolved_selection = await self._embedding_selection_resolver.resolve_active()
            except EmbeddingSelectionError:
                return self._degraded_trace(
                    retrieval_run_id,
                    query,
                    effective_filters,
                    timings,
                    ["embedding_selection_unavailable"],
                )
            embedding_profile = resolved_selection.profile
        else:
            active_profile = await self._embedding_profile_store.get_active()
            if active_profile is None:
                timings["embedding_profile_lookup"] = self._elapsed_ms(started)
                return self._degraded_trace(
                    retrieval_run_id,
                    query,
                    effective_filters,
                    timings,
                    ["no_active_embedding_profile"],
                )
            embedding_profile = active_profile
        timings["embedding_profile_lookup"] = self._elapsed_ms(started)

        collection_profile = CollectionProfile(
            kind=self._collection_kind,
            profile=embedding_profile.profile,
            version=embedding_profile.version,
            dimensions=embedding_profile.dimensions,
            model_digest=embedding_profile.model_digest,
            embedding_space_id=embedding_profile.embedding_space_id,
        )

        started = self._clock()
        try:
            embedding_adapter = (
                adapter_for_selection(self._embedding_adapter_factory, resolved_selection)
                if resolved_selection is not None
                else self._embedding_adapter_factory(embedding_profile)
            )
            vectors = await embedding_adapter.embed([query.query], query=True)
            dense_query = DenseQuery(values=vectors[0])
        except Exception:
            return self._degraded_trace(
                retrieval_run_id,
                query,
                effective_filters,
                timings,
                ["embedding_provider_unavailable"],
            )
        timings["embed_query"] = self._elapsed_ms(started)

        sparse_query = self._sparse_encoder.encode_query(query.query)

        selected_collection = (
            resolved_selection.selection.collection_name if resolved_selection is not None else None
        )
        dense_backend = QdrantCandidateBackend(
            self._client,
            CandidateBackendKind.DENSE,
            collection_name=selected_collection,
            validate_active_alias=resolved_selection is None,
        )
        sparse_backend = QdrantCandidateBackend(
            self._client,
            CandidateBackendKind.SPARSE,
            collection_name=selected_collection,
            validate_active_alias=resolved_selection is None,
        )
        search_result = await CandidateSearchService(
            dense_backend, sparse_backend, searchable_versions=self._searchable_versions
        ).search(
            CandidateSearchRequest(
                profile=collection_profile,
                dense_query=dense_query,
                sparse_query=sparse_query,
                filter_plan=compiled,
                dense_limit=_CANDIDATE_SEARCH_LIMIT,
                sparse_limit=_CANDIDATE_SEARCH_LIMIT,
            )
        )
        timings["dense_search"] = search_result.dense.timing.elapsed_ms
        timings["sparse_search"] = search_result.sparse.timing.elapsed_ms
        if search_result.dense.timing.error_code:
            degradation_codes.append(search_result.dense.timing.error_code)
        if search_result.sparse.timing.error_code:
            degradation_codes.append(search_result.sparse.timing.error_code)

        fused = fuse_candidates(search_result.dense.candidates, search_result.sparse.candidates)
        fused_point_ids = {item.candidate.point_id for item in fused}
        scores = _BackendScores(
            dense={c.point_id: c.score for c in search_result.dense.candidates},
            sparse={c.point_id: c.score for c in search_result.sparse.candidates},
        )
        details = await self._load_details(
            {c.provenance.document_id for c in search_result.dense.candidates}
            | {c.provenance.document_id for c in search_result.sparse.candidates}
        )
        total_raw = len(
            {c.provenance.chunk_id for c in search_result.dense.candidates}
            | {c.provenance.chunk_id for c in search_result.sparse.candidates}
        )
        suppressed_count = max(0, total_raw - len(fused))

        point_ids = {c.point_id for c in search_result.dense.candidates}
        point_ids |= {c.point_id for c in search_result.sparse.candidates}
        payloads = await self._fetch_payloads(collection_profile.collection_name, point_ids)

        dense_trace = tuple(
            self._candidate_trace(
                candidate, CandidateBackendLabel.DENSE, payloads, fused_point_ids, details
            )
            for candidate in search_result.dense.candidates[:MAX_TRACE_CANDIDATES]
        )
        sparse_trace = tuple(
            self._candidate_trace(
                candidate, CandidateBackendLabel.SPARSE, payloads, fused_point_ids, details
            )
            for candidate in search_result.sparse.candidates[:MAX_TRACE_CANDIDATES]
        )
        fusion_trace = FusionTrace(
            candidates=tuple(
                self._fused_trace(rank, item, payloads, scores, details)
                for rank, item in enumerate(fused[:MAX_TRACE_CANDIDATES], start=1)
            ),
            suppressed_count=suppressed_count,
        )

        # Reranking removed (M8-01): the deployed Ollama has no /api/rerank
        # endpoint (confirmed live, plain HTTP 404). The top-N fused
        # candidates are the ranking, not a degraded fallback.
        result_limit = max(1, min(query.max_results, MAX_RERANK_CANDIDATES))
        ranked = fused[:result_limit]
        rerank_trace = RerankTrace(
            state="skipped",
            degradation_code=None,
            candidates=tuple(
                self._fused_trace(rank, item, payloads, scores, details)
                for rank, item in enumerate(ranked[:MAX_TRACE_CANDIDATES], start=1)
            ),
            elapsed_ms=0.0,
        )
        timings["rerank"] = 0.0

        now = datetime.now(UTC)
        context_candidates: list[ContextCandidate] = []
        evidence_by_chunk: dict[UUID, EvidenceSignal] = {}
        for rank, item in enumerate(ranked, start=1):
            provenance = item.candidate.provenance
            payload = payloads.get(item.candidate.point_id)
            if payload is None or not payload.get("text"):
                continue
            citation = Citation.create(
                workspace_id=scope.workspace_id,
                space_id=provenance.space_id,
                document_id=provenance.document_id,
                document_version_id=provenance.document_version_id,
                chunk_id=provenance.chunk_id,
                parent_chunk_id=provenance.parent_chunk_id,
                location=payload["location"],
                excerpt=payload["text"],
                source_uri=_source_uri(provenance.source_id),
                acquired_at=now,
                retrieval_run_id=retrieval_run_id,
                index_alias=collection_profile.alias_name,
                profile_version=query.profile,
            )
            context_candidates.append(
                ContextCandidate(
                    citation=citation,
                    text=payload["text"],
                    rank=rank,
                    score=item.rrf_score,
                )
            )
            evidence_by_chunk[provenance.chunk_id] = EvidenceSignal(
                document_id=provenance.document_id,
                source_id=provenance.source_id,
                trust_level=provenance.trust_level,
                fused_score=item.rrf_score,
                rerank_score=None,
                covers_distinct_facet=True,
                is_fresh=True,
                exact_identifier_match=False,
            )

        started = self._clock()
        parent_lookup = QdrantParentChunkLookup(
            self._client, collection_name=collection_profile.collection_name
        )
        expanded = await ParentExpansionService(parent_lookup).expand(
            context_candidates,
            scope=scope,
            retrieval_run_id=retrieval_run_id,
            index_alias=collection_profile.alias_name,
            profile_version=query.profile,
        )
        timings["parent_expansion"] = self._elapsed_ms(started)
        expanded_count = sum(1 for candidate in expanded if candidate.parent_text is not None)
        expansion_tokens = sum(
            WordTokenCounter().count(candidate.parent_text)
            for candidate in expanded
            if candidate.parent_text is not None
        )
        parent_expansion_trace = ParentExpansionTrace(
            expanded_count=expanded_count,
            skipped_count=len(expanded) - expanded_count,
            total_expansion_tokens=expansion_tokens,
        )

        started = self._clock()
        context_package = ContextAssembler().assemble(
            expanded,
            scope=scope,
            retrieval_run_id=retrieval_run_id,
            max_context_tokens=self._max_context_tokens,
            profile=query.profile,
        )
        timings["context_assembly"] = self._elapsed_ms(started)
        context_trace = ContextTrace(
            token_count=context_package.token_count,
            max_context_tokens=self._max_context_tokens,
            block_count=len(context_package.blocks),
            citation_ids=tuple(citation.id for citation in context_package.citations),
        )

        evidence = tuple(
            evidence_by_chunk[candidate.citation.chunk_id]
            for candidate in expanded
            if candidate.citation.chunk_id in evidence_by_chunk
        )
        started = self._clock()
        decision = AnswerabilityClassifier(self._answerability_thresholds).classify(
            evidence, total_query_facets=1
        )
        timings["answerability"] = self._elapsed_ms(started)
        answerability_trace = AnswerabilityTrace(
            status=decision.status.value,
            reasons=tuple(reason.value for reason in decision.reasons),
            evidence_count=decision.evidence_count,
            document_diversity=decision.document_diversity,
            source_independence=decision.source_independence,
            facet_coverage_ratio=decision.facet_coverage_ratio,
            thresholds_version=decision.thresholds_version,
        )

        citation_traces = tuple(
            self._citation_trace(citation, details)
            for citation in context_package.citations[:MAX_CITATIONS]
        )
        revisions = RevisionTrace(
            embedding_profile=f"{embedding_profile.profile}/{embedding_profile.version}",
            reranker_profile=None,
            sparse_profile=f"{self._sparse_encoder.profile.name}/{self._sparse_encoder.profile.version}",
            collection_alias=collection_profile.alias_name,
            answerability_thresholds_version=decision.thresholds_version,
        )

        return QueryLabTrace(
            retrieval_run_id=retrieval_run_id,
            query=query.query,
            profile=query.profile,
            effective_filters=effective_filters,
            dense_candidates=dense_trace,
            sparse_candidates=sparse_trace,
            fusion=fusion_trace,
            rerank=rerank_trace,
            parent_expansion=parent_expansion_trace,
            context=context_trace,
            answerability=answerability_trace,
            citations=citation_traces,
            timings_ms=timings,
            revisions=revisions,
            degraded=bool(degradation_codes),
            degradation_codes=tuple(dict.fromkeys(degradation_codes)),
        )

    def _degraded_trace(
        self,
        retrieval_run_id: UUID,
        query: QueryLabQuery,
        effective_filters: EffectiveFilterTrace,
        timings: Mapping[str, float],
        degradation_codes: list[str],
    ) -> QueryLabTrace:
        empty_answerability = AnswerabilityClassifier(self._answerability_thresholds).classify(
            (), total_query_facets=1
        )
        return QueryLabTrace(
            retrieval_run_id=retrieval_run_id,
            query=query.query,
            profile=query.profile,
            effective_filters=effective_filters,
            dense_candidates=(),
            sparse_candidates=(),
            fusion=FusionTrace(candidates=(), suppressed_count=0),
            rerank=RerankTrace(
                state="skipped", degradation_code=None, candidates=(), elapsed_ms=0.0
            ),
            parent_expansion=ParentExpansionTrace(0, 0, 0),
            context=ContextTrace(
                token_count=0,
                max_context_tokens=self._max_context_tokens,
                block_count=0,
                citation_ids=(),
            ),
            answerability=AnswerabilityTrace(
                status=empty_answerability.status.value,
                reasons=tuple(reason.value for reason in empty_answerability.reasons),
                evidence_count=0,
                document_diversity=0,
                source_independence=0,
                facet_coverage_ratio=empty_answerability.facet_coverage_ratio,
                thresholds_version=empty_answerability.thresholds_version,
            ),
            citations=(),
            timings_ms=dict(timings),
            revisions=RevisionTrace(
                embedding_profile=None,
                reranker_profile=None,
                sparse_profile=f"{self._sparse_encoder.profile.name}/{self._sparse_encoder.profile.version}",
                collection_alias=None,
                answerability_thresholds_version=empty_answerability.thresholds_version,
            ),
            degraded=True,
            degradation_codes=tuple(dict.fromkeys(degradation_codes)),
        )

    async def _fetch_payloads(
        self, collection_name: str, point_ids: set[UUID]
    ) -> dict[UUID, _PointPayload]:
        if not point_ids:
            return {}
        bounded_ids = list(point_ids)[:_MAX_PAYLOAD_FETCH]
        try:
            records = await self._client.retrieve(
                collection_name=collection_name,
                ids=[str(point_id) for point_id in bounded_ids],
                with_payload=True,
                with_vectors=False,
            )
        except (httpx.TimeoutException, httpx.RequestError, UnexpectedResponse):
            return {}
        result: dict[UUID, _PointPayload] = {}
        for record in records:
            try:
                point_id = UUID(str(record.id))
            except ValueError:
                continue
            payload = record.payload or {}
            result[point_id] = {
                "text": str(payload.get("text") or payload.get("excerpt") or ""),
                "location": payload.get("location") or {},
            }
        return result

    def _candidate_trace(
        self,
        candidate: Candidate,
        backend: CandidateBackendLabel,
        payloads: Mapping[UUID, _PointPayload],
        fused_point_ids: set[UUID],
        details: CitationDetails,
    ) -> CandidateTrace:
        payload = payloads.get(candidate.point_id)
        text, truncated = preview(payload["text"] if payload else "", MAX_TEXT_PREVIEW_CHARS)
        included = candidate.point_id in fused_point_ids
        detail = details.documents.get(candidate.provenance.document_id)
        return CandidateTrace(
            rank=candidate.rank,
            chunk_id=candidate.provenance.chunk_id,
            document_id=candidate.provenance.document_id,
            space_id=candidate.provenance.space_id,
            backend=backend,
            score=candidate.score,
            score_label="similarity_score",
            content_type=candidate.provenance.content_type,
            trust_level=candidate.provenance.trust_level,
            language=candidate.provenance.language,
            text_preview=text,
            text_truncated=truncated,
            inclusion=InclusionState.INCLUDED if included else InclusionState.EXCLUDED,
            reason="selected_for_fusion" if included else "not_selected_by_fusion",
            document_title=detail.title if detail else None,
            source_name=detail.source_name if detail else None,
            document_version_id=candidate.provenance.document_version_id,
        )

    def _fused_trace(
        self,
        rank: int,
        item: object,
        payloads: Mapping[UUID, _PointPayload],
        scores: _BackendScores,
        details: CitationDetails,
    ) -> CandidateTrace:
        candidate = item.candidate  # type: ignore[attr-defined]
        dense_rank: int | None = item.dense_rank  # type: ignore[attr-defined]
        sparse_rank: int | None = item.sparse_rank  # type: ignore[attr-defined]
        payload = payloads.get(candidate.point_id)
        text, truncated = preview(payload["text"] if payload else "", MAX_TEXT_PREVIEW_CHARS)
        detail = details.documents.get(candidate.provenance.document_id)
        return CandidateTrace(
            rank=rank,
            chunk_id=candidate.provenance.chunk_id,
            document_id=candidate.provenance.document_id,
            space_id=candidate.provenance.space_id,
            backend=CandidateBackendLabel.FUSED,
            score=item.rrf_score,  # type: ignore[attr-defined]
            score_label="rrf_score_not_a_probability",
            content_type=candidate.provenance.content_type,
            trust_level=candidate.provenance.trust_level,
            language=candidate.provenance.language,
            text_preview=text,
            text_truncated=truncated,
            inclusion=InclusionState.INCLUDED,
            reason="fused_rank",
            dense_rank=dense_rank,
            dense_score=scores.dense.get(candidate.point_id),
            sparse_rank=sparse_rank,
            sparse_score=scores.sparse.get(candidate.point_id),
            rrf_dense=(1.0 / (DEFAULT_RRF_K + dense_rank)) if dense_rank else None,
            rrf_sparse=(1.0 / (DEFAULT_RRF_K + sparse_rank)) if sparse_rank else None,
            document_title=detail.title if detail else None,
            source_name=detail.source_name if detail else None,
            document_version_id=candidate.provenance.document_version_id,
        )

    async def _load_details(self, document_ids: set[UUID]) -> CitationDetails:
        if self._detail_lookup is None or not document_ids:
            return CitationDetails()
        try:
            return await self._detail_lookup.lookup(document_ids, set())
        except Exception:
            return CitationDetails()

    def _citation_trace(self, citation: Citation, details: CitationDetails) -> CitationTrace:
        excerpt, truncated = preview(citation.excerpt, MAX_EXCERPT_PREVIEW_CHARS)
        detail = details.documents.get(citation.document_id)
        presented = citation_response(citation, detail=detail)
        return CitationTrace(
            id=citation.id,
            document_id=citation.document_id,
            document_version_id=citation.document_version_id,
            chunk_id=citation.chunk_id,
            excerpt_preview=excerpt,
            excerpt_truncated=truncated,
            excerpt_sha256=citation.excerpt_checksum,
            location=citation.location,
            source_uri=citation.source_uri,
            index_alias=citation.index_alias,
            profile_version=citation.profile_version,
            document_title=detail.title if detail else None,
            source_name=detail.source_name if detail else None,
            display=presented.display,
        )

    def _elapsed_ms(self, started: float) -> float:
        return max(0.0, (self._clock() - started) * 1000)


__all__ = [
    "DEFAULT_ANSWERABILITY_THRESHOLDS",
    "DEFAULT_MAX_CONTEXT_TOKENS",
    "PipelineQueryLabExecutor",
    "QdrantParentChunkLookup",
    "QueryLabExecutionRequest",
    "QueryLabExecutor",
]
