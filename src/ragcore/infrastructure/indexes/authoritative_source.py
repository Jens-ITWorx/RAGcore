"""The production ``AuthoritativeIndexSource``: real published content, re-embedded.

One instance is scoped to a single candidate ``EmbeddingProfile`` (the exact
profile the target ``CollectionProfileLike`` was derived from), reads every
published, child-role chunk via ``DocumentRepository.iter_published_content``,
and yields ``IndexPoint``s built by the **same** ``IndexableChunk`` ->
``build_hybrid_point`` mapping ``IngestUploadHandler`` uses at ingest time. A
full reindex / profile migration therefore agrees with incremental ingest on
every logical payload field -- source identity, document/version/chunk
identity, language, content type, trust level and the complete citation
location -- and only the embedding vector (and the collection profile it is
written under) can differ.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

import httpx

from ragcore.application.documents.models import PublishedChunkRecord
from ragcore.application.documents.ports import DocumentRepository
from ragcore.application.indexes.models import (
    INDEX_BATCH_SIZE,
    CollectionProfileLike,
    IndexPointLike,
)
from ragcore.domain.models import EmbeddingProfile
from ragcore.infrastructure.indexes.points import IndexableChunk, build_hybrid_point
from ragcore.infrastructure.models.ollama import OllamaEmbeddingAdapter
from ragcore.infrastructure.qdrant.models import IndexPoint
from ragcore.retrieval.sparse import SparseEncoder

_CHILD_ROLE = "child"


class EmbeddingAdapter(Protocol):
    async def embed(
        self, texts: list[str], *, query: bool = False
    ) -> tuple[tuple[float, ...], ...]: ...


def indexable_chunk_from_record(record: PublishedChunkRecord) -> IndexableChunk:
    """The read-back side of the canonical mapping: a persisted published chunk
    row carries everything ``IndexableChunk`` needs."""

    return IndexableChunk(
        workspace_id=record.workspace_id,
        space_id=record.space_id,
        source_id=record.source_id,
        document_id=record.document_id,
        document_version_id=record.document_version_id,
        chunk_id=record.chunk_id,
        parent_chunk_id=record.parent_id,
        structure_path=record.structure_path,
        content=record.content,
        parser_version=record.parser_version,
        metadata=record.metadata,
    )


class ProductionAuthoritativeIndexSource:
    """Streams real, published child chunks from PostgreSQL and re-embeds them.

    Only chunks tagged ``role: "child"`` in their stored metadata are indexable
    (the same invariant ``IngestUploadHandler`` enforces at ingest time); parent
    chunks exist purely for structure/context and are never embedded or indexed.
    """

    def __init__(
        self,
        *,
        document_repository: DocumentRepository,
        embedding_profile: EmbeddingProfile,
        embedding_http_client: httpx.AsyncClient,
        embedding_base_url: str,
        embedding_adapter: EmbeddingAdapter | None = None,
        batch_size: int = INDEX_BATCH_SIZE,
        sparse_encoder: SparseEncoder | None = None,
    ) -> None:
        self._documents = document_repository
        self._embedder = embedding_adapter or OllamaEmbeddingAdapter(
            embedding_profile, embedding_http_client, base_url=embedding_base_url
        )
        self._batch_size = batch_size
        self._sparse_encoder = sparse_encoder or SparseEncoder()

    async def iter_points(self, profile: CollectionProfileLike) -> AsyncIterator[IndexPointLike]:
        batch: list[PublishedChunkRecord] = []
        async for record in self._documents.iter_published_content():
            if record.metadata.get("role") != _CHILD_ROLE:
                continue
            batch.append(record)
            if len(batch) >= self._batch_size:
                for point in await self._embed_batch(batch, profile):
                    yield point
                batch.clear()
        if batch:
            for point in await self._embed_batch(batch, profile):
                yield point

    async def _embed_batch(
        self, batch: list[PublishedChunkRecord], profile: CollectionProfileLike
    ) -> list[IndexPoint]:
        vectors = await self._embedder.embed([record.content for record in batch])
        return [
            build_hybrid_point(
                indexable_chunk_from_record(record),
                dense_vector=vector,
                chunk_profile_version=profile.version,
                embedding_model_digest=profile.model_digest,
                embedding_space_id=getattr(profile, "embedding_space_id", None),
                sparse_encoder=self._sparse_encoder,
            )
            for record, vector in zip(batch, vectors, strict=True)
        ]


__all__ = ["ProductionAuthoritativeIndexSource", "indexable_chunk_from_record"]
