"""Production ``SearchExecutor``/``ContextExecutor`` implementations.

Composes the same already-validated M3/M4 retrieval building blocks
``PipelineQueryLabExecutor`` (``web/query_lab/executor.py``) already runs in
production -- dense+sparse candidate search, RRF fusion, parent expansion
-- but emits the versioned ``/v1/search`` and ``/v1/context`` Protocol
shapes instead of a debug trace. No ranking, filtering or authorization
logic is reimplemented here; every stage delegates to the exact class Query
Lab already uses.

Reranking was removed from this pipeline (M8-01): the deployed Ollama has
no ``/api/rerank`` endpoint (confirmed live, plain HTTP 404), so every
rerank call was failing closed to fused RRF ranking anyway. Fusion order is
now the real ranking, not a fallback.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TypedDict
from uuid import UUID

import httpx
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.api.v1.context.service import ContextExecutionRequest, ContextExecutionResult
from ragcore.api.v1.search.service import (
    SearchExecutionRequest,
    SearchExecutionResult,
    SearchHit,
)
from ragcore.application.models.selection import (
    ActiveEmbeddingSelectionProvider,
    EmbeddingSelectionError,
    ResolvedEmbeddingSelection,
)
from ragcore.application.retrieval.authorization import AuthorizedRetrievalScope
from ragcore.application.retrieval.candidates import (
    CandidateSearchRequest,
    CandidateSearchService,
    SearchableVersionLookup,
)
from ragcore.domain.citations import Citation
from ragcore.infrastructure.database.content.tables import documents as documents_table
from ragcore.infrastructure.models.embedding_factory import (
    EmbeddingAdapterFactory,
    adapter_for_selection,
)
from ragcore.infrastructure.models.persistence import JsonEmbeddingProfileStore
from ragcore.infrastructure.qdrant.filters import compile_retrieval_filter
from ragcore.infrastructure.qdrant.models import CollectionKind, CollectionProfile
from ragcore.platform.telemetry import TelemetryMetrics
from ragcore.retrieval.context import ContextCandidate, ParentChunkRecord, ParentExpansionService
from ragcore.retrieval.ranking import FusedCandidate, fuse_candidates
from ragcore.retrieval.rerank import MAX_RERANK_CANDIDATES
from ragcore.retrieval.search import CandidateBackendKind, DenseQuery, QdrantCandidateBackend
from ragcore.retrieval.sparse import SparseEncoder

logger = logging.getLogger(__name__)

_CANDIDATE_SEARCH_LIMIT = 40
_MAX_PAYLOAD_FETCH = 120


def _elapsed_ms(started: float) -> float:
    return max(0.0, (time.monotonic() - started) * 1000.0)


def source_uri(source_id: UUID | None) -> str:
    # No source-URI registry exists yet anywhere in the codebase (Qdrant
    # payloads and the Postgres content schema both omit it); this stable,
    # non-secret internal locator keeps citations valid until one is built.
    return f"ragcore://source/{source_id}" if source_id else "ragcore://source/unknown"


class QdrantParentChunkLookup:
    """Fetch one authorized parent chunk directly from the active collection.

    Re-verifies workspace/space/status against the caller's scope regardless
    of what the stored payload claims (defense in depth, matching how every
    other authorized read in this codebase re-checks scope at the boundary).
    """

    def __init__(self, client: AsyncQdrantClient, *, collection_name: str) -> None:
        self._client = client
        self._collection_name = collection_name

    async def get(
        self, parent_chunk_id: UUID, *, scope: AuthorizedRetrievalScope
    ) -> ParentChunkRecord | None:
        try:
            records = await self._client.retrieve(
                collection_name=self._collection_name,
                ids=[str(parent_chunk_id)],
                with_payload=True,
                with_vectors=False,
            )
        except (httpx.TimeoutException, httpx.RequestError, UnexpectedResponse):
            return None
        if not records:
            return None
        payload = records[0].payload or {}
        try:
            workspace_id = UUID(str(payload["workspace_id"]))
            space_id = UUID(str(payload["space_id"]))
            document_id = UUID(str(payload["document_id"]))
            document_version_id = UUID(str(payload["document_version_id"]))
            chunk_id = UUID(str(payload["chunk_id"]))
            status = str(payload["status"])
            text = str(payload.get("text") or payload.get("excerpt") or "")
        except (KeyError, TypeError, ValueError):
            return None
        if (
            workspace_id != scope.workspace_id
            or space_id not in scope.effective_space_ids
            or status != "published"
            or chunk_id != parent_chunk_id
            or not text
        ):
            return None
        raw_location = payload.get("location")
        location = (
            {str(key): value for key, value in raw_location.items()}
            if isinstance(raw_location, dict)
            else {}
        )
        raw_source_id = payload.get("source_id")
        source_id = None
        if isinstance(raw_source_id, str):
            try:
                source_id = UUID(raw_source_id)
            except ValueError:
                source_id = None
        return ParentChunkRecord(
            document_id=document_id,
            document_version_id=document_version_id,
            space_id=space_id,
            chunk_id=chunk_id,
            location=location,
            text=text,
            source_uri=source_uri(source_id),
            acquired_at=datetime.now(UTC),
        )


class _PointPayload(TypedDict):
    text: str
    location: Mapping[str, int | str]


@dataclass(frozen=True, slots=True)
class _PipelineHit:
    """One fused-ranking result, carrying everything either executor needs.

    ``SearchHit`` needs the raw ``FusedCandidate`` (``SearchService`` reads
    ``hit.fused.candidate.provenance`` as part of its own security
    validation); ``ContextCandidate`` only needs citation/text/rank/score.
    Building both from one shared loop keeps the citation-construction logic
    itself written exactly once.

    ``rerank_score`` is always ``None`` (M8-01: reranking was removed from
    this pipeline, not degraded) -- kept as a field rather than deleted
    since ``SearchHit.rerank_score`` is a documented, optional response
    field a caller may already read.
    """

    citation: Citation
    text: str
    rank: int
    score: float
    fused: FusedCandidate
    rerank_score: float | None
    dense_score: float | None = None
    sparse_score: float | None = None


@dataclass(frozen=True, slots=True)
class _RankedResult:
    hits: tuple[_PipelineHit, ...]
    degradation_codes: tuple[str, ...]
    collection_name: str | None = None
    timings_ms: Mapping[str, float] | None = None


class PostgresDocumentTitleLookup:
    """Read-only document-title lookup, used only to satisfy SearchHit.title."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def titles(self, document_ids: set[UUID]) -> dict[UUID, str]:
        if not document_ids:
            return {}
        async with self._session_factory() as session:
            rows = (
                await session.execute(
                    select(documents_table.c.id, documents_table.c.title).where(
                        documents_table.c.id.in_(document_ids)
                    )
                )
            ).all()
        return {row.id: row.title for row in rows}


class RetrievalPipeline:
    """Shared embed -> search -> fuse pipeline for search and context.

    Deliberately does not rerank (M8-01): the deployed Ollama has no
    ``/api/rerank`` endpoint (confirmed live, HTTP 404 -- the route was
    never implemented, not a version/config gap), and the fused dense/sparse
    RRF ranking was never actually improved on by it in practice since
    reranking has been failing closed since this pipeline existed. Fusion
    order is the real ranking here, not a degraded fallback.
    """

    def __init__(
        self,
        *,
        qdrant_client: AsyncQdrantClient,
        embedding_profile_store: JsonEmbeddingProfileStore,
        embedding_adapter_factory: EmbeddingAdapterFactory,
        searchable_versions: SearchableVersionLookup,
        embedding_selection_resolver: ActiveEmbeddingSelectionProvider | None = None,
        sparse_encoder: SparseEncoder | None = None,
        collection_kind: CollectionKind = CollectionKind.DENSE,
        metrics: TelemetryMetrics | None = None,
    ) -> None:
        self._client = qdrant_client
        # Required, not optional: a serving pipeline without the authoritative
        # version check would cite superseded and retired content (M11-07).
        self._searchable_versions = searchable_versions
        self._embedding_profile_store = embedding_profile_store
        self._embedding_adapter_factory = embedding_adapter_factory
        self._embedding_selection_resolver = embedding_selection_resolver
        self._sparse_encoder = sparse_encoder or SparseEncoder()
        self._collection_kind = collection_kind
        self._metrics = metrics if metrics is not None else TelemetryMetrics()

    async def run(
        self,
        *,
        query_text: str,
        content_types: tuple[str, ...],
        languages: tuple[str, ...],
        scope: AuthorizedRetrievalScope,
        max_results: int,
        profile: str,
        retrieval_run_id: UUID,
        source_ids: tuple[UUID, ...] = (),
        document_ids: tuple[UUID, ...] = (),
        trust_levels: tuple[str, ...] = (),
    ) -> _RankedResult:
        started = time.monotonic()
        result = await self._run(
            query_text=query_text,
            content_types=content_types,
            languages=languages,
            scope=scope,
            max_results=max_results,
            profile=profile,
            retrieval_run_id=retrieval_run_id,
            source_ids=source_ids,
            document_ids=document_ids,
            trust_levels=trust_levels,
        )
        self._metrics.record_retrieval(
            duration_seconds=time.monotonic() - started, zero_result=not result.hits
        )
        return result

    async def _run(
        self,
        *,
        query_text: str,
        content_types: tuple[str, ...],
        languages: tuple[str, ...],
        scope: AuthorizedRetrievalScope,
        max_results: int,
        profile: str,
        retrieval_run_id: UUID,
        source_ids: tuple[UUID, ...] = (),
        document_ids: tuple[UUID, ...] = (),
        trust_levels: tuple[str, ...] = (),
    ) -> _RankedResult:
        degradation_codes: list[str] = []
        timings: dict[str, float] = {}

        resolved_selection: ResolvedEmbeddingSelection | None = None
        if self._embedding_selection_resolver is not None:
            try:
                resolved_selection = await self._embedding_selection_resolver.resolve_active()
            except EmbeddingSelectionError:
                return _RankedResult((), ("embedding_selection_unavailable",))
            embedding_profile = resolved_selection.profile
        else:
            active_profile = await self._embedding_profile_store.get_active()
            if active_profile is None:
                return _RankedResult((), ("no_active_embedding_profile",))
            embedding_profile = active_profile

        collection_profile = CollectionProfile(
            kind=self._collection_kind,
            profile=embedding_profile.profile,
            version=embedding_profile.version,
            dimensions=embedding_profile.dimensions,
            model_digest=embedding_profile.model_digest,
            embedding_space_id=embedding_profile.embedding_space_id,
        )

        compiled = compile_retrieval_filter(
            scope,
            content_types=content_types,
            languages=languages,
            source_ids=source_ids,
            document_ids=document_ids,
            trust_levels=trust_levels,
        )

        stage_started = time.monotonic()
        try:
            embedding_adapter = (
                adapter_for_selection(self._embedding_adapter_factory, resolved_selection)
                if resolved_selection is not None
                else self._embedding_adapter_factory(embedding_profile)
            )
            vectors = await embedding_adapter.embed([query_text], query=True)
            dense_query = DenseQuery(values=vectors[0])
        except Exception:
            return _RankedResult((), ("embedding_provider_unavailable",))
        timings["query_embedding"] = _elapsed_ms(stage_started)

        stage_started = time.monotonic()
        sparse_query = self._sparse_encoder.encode_query(query_text)
        timings["sparse_encoding"] = _elapsed_ms(stage_started)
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

        stage_started = time.monotonic()
        fused = fuse_candidates(search_result.dense.candidates, search_result.sparse.candidates)
        timings["fusion"] = _elapsed_ms(stage_started)
        dense_scores = {c.point_id: c.score for c in search_result.dense.candidates}
        sparse_scores = {c.point_id: c.score for c in search_result.sparse.candidates}
        point_ids = {c.point_id for c in search_result.dense.candidates}
        point_ids |= {c.point_id for c in search_result.sparse.candidates}
        stage_started = time.monotonic()
        payloads = await self._fetch_payloads(collection_profile.collection_name, point_ids)
        timings["payload_fetch"] = _elapsed_ms(stage_started)

        result_limit = max(1, min(max_results, MAX_RERANK_CANDIDATES))
        now = datetime.now(UTC)
        hits: list[_PipelineHit] = []
        # A candidate the ranking placed in the result window, whose payload
        # the follow-up retrieve did not return, cannot become a citation --
        # there is no text to quote. Dropping it is the only thing this code
        # can do; staying silent about it is not. Four results where the
        # ranking found five reads exactly like "there were only four", and
        # the caller acts on that.
        missing_payloads = 0
        for item in fused:
            if len(hits) >= result_limit:
                break
            provenance = item.candidate.provenance
            payload = payloads.get(item.candidate.point_id)
            if payload is None or not payload.get("text"):
                missing_payloads += 1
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
                source_uri=source_uri(provenance.source_id),
                acquired_at=now,
                retrieval_run_id=retrieval_run_id,
                index_alias=collection_profile.alias_name,
                profile_version=profile,
            )
            hits.append(
                _PipelineHit(
                    citation=citation,
                    text=payload["text"],
                    rank=len(hits) + 1,
                    score=item.rrf_score,
                    fused=item,
                    rerank_score=None,
                    dense_score=dense_scores.get(item.candidate.point_id),
                    sparse_score=sparse_scores.get(item.candidate.point_id),
                )
            )

        if missing_payloads:
            degradation_codes.append("payload_unavailable")
            self._metrics.record_qdrant_error(operation="retrieve_payload_missing")
            # Once per query with a count, never once per hit: a collection
            # that lost a whole segment would otherwise write a log line per
            # candidate of every query that touches it.
            logger.warning(
                "retrieval_payload_unavailable",
                extra={
                    "collection_name": collection_profile.collection_name,
                    "missing_payloads": missing_payloads,
                },
            )

        return _RankedResult(
            tuple(hits),
            tuple(dict.fromkeys(degradation_codes)),
            collection_name=collection_profile.collection_name,
            timings_ms=timings,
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
            self._metrics.record_qdrant_error(operation="retrieve")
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


class ProductionSearchExecutor:
    """Real ``SearchExecutor``: reuses the shared pipeline, adds document titles."""

    def __init__(
        self, pipeline: RetrievalPipeline, title_lookup: PostgresDocumentTitleLookup
    ) -> None:
        self._pipeline = pipeline
        self._title_lookup = title_lookup

    async def execute(self, request: SearchExecutionRequest) -> SearchExecutionResult:
        query = request.query
        result = await self._pipeline.run(
            query_text=query.query,
            content_types=query.filters.content_types,
            languages=query.filters.languages,
            scope=request.scope,
            max_results=query.max_results,
            profile=query.profile,
            retrieval_run_id=request.retrieval_run_id,
            source_ids=query.filters.source_ids,
            document_ids=query.filters.document_ids,
            trust_levels=query.filters.trust_levels,
        )
        titles = await self._title_lookup.titles({hit.citation.document_id for hit in result.hits})
        search_hits = tuple(
            SearchHit(
                fused=hit.fused,
                text=hit.text,
                title=titles.get(hit.citation.document_id, "Untitled document"),
                citation=hit.citation,
                dense_score=hit.dense_score,
                sparse_score=hit.sparse_score,
                rerank_score=hit.rerank_score,
            )
            for hit in result.hits[: query.max_results]
        )
        return SearchExecutionResult(
            hits=search_hits,
            degraded=bool(result.degradation_codes),
            degradation_codes=result.degradation_codes,
            timings_ms=result.timings_ms,
        )


class ProductionContextExecutor:
    """Real ``ContextExecutor``: reuses the shared pipeline plus parent expansion."""

    def __init__(self, pipeline: RetrievalPipeline, qdrant_client: AsyncQdrantClient) -> None:
        self._pipeline = pipeline
        self._qdrant_client = qdrant_client

    async def execute(self, request: ContextExecutionRequest) -> ContextExecutionResult:
        query = request.query
        result = await self._pipeline.run(
            query_text=query.query.query,
            content_types=query.query.filters.content_types,
            languages=query.query.filters.languages,
            scope=request.scope,
            max_results=query.query.max_results,
            profile=query.query.profile,
            retrieval_run_id=request.retrieval_run_id,
            source_ids=query.query.filters.source_ids,
            document_ids=query.query.filters.document_ids,
            trust_levels=query.query.filters.trust_levels,
        )
        degraded = bool(result.degradation_codes)
        candidates = tuple(
            ContextCandidate(citation=hit.citation, text=hit.text, rank=hit.rank, score=hit.score)
            for hit in result.hits
        )
        if not candidates or result.collection_name is None:
            return ContextExecutionResult(
                candidates=candidates,
                degraded=degraded,
                degradation_codes=result.degradation_codes,
            )
        parent_lookup = QdrantParentChunkLookup(
            self._qdrant_client, collection_name=result.collection_name
        )
        expanded = await ParentExpansionService(parent_lookup).expand(
            candidates,
            scope=request.scope,
            retrieval_run_id=request.retrieval_run_id,
            index_alias=candidates[0].citation.index_alias,
            profile_version=query.query.profile,
        )
        return ContextExecutionResult(
            candidates=expanded, degraded=degraded, degradation_codes=result.degradation_codes
        )


__all__ = [
    "PostgresDocumentTitleLookup",
    "ProductionContextExecutor",
    "ProductionSearchExecutor",
    "RetrievalPipeline",
]
