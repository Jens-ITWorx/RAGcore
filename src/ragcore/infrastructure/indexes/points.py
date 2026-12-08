"""Canonical index-point construction shared by every indexing path.

There is exactly one mapping from *what RAGCore knows about a chunk* to *what
Qdrant stores about it*, and it lives here:

    document + version + chunk + source metadata  ->  IndexPayload  ->  IndexPoint

Normal incremental ingestion (``IngestUploadHandler``), authoritative rebuilds
and profile migrations (``ProductionAuthoritativeIndexSource``), per-space
reindexing and example/pilot scripts all build their points through
``IndexableChunk`` + ``build_hybrid_point``. That is what guarantees:

* identical hybrid shape -- dense vector *and* sparse lexical vector, encoded
  with the exact same ``SparseEncoder`` profile the query side uses;
* identical provenance -- the canonical ``source_id``, the document/version/
  chunk identities, language, content type, trust level and the full source
  *location* (structure path, section, heading, page and line ranges) survive a
  rebuild unchanged, so a citation obtained before a profile migration points
  at the same place afterwards;
* no second, slightly-poorer mapper anywhere.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from uuid import UUID

from ragcore.infrastructure.qdrant.models import IndexPayload, IndexPoint
from ragcore.retrieval.sparse import SparseEncoder

PUBLISHED_STATUS = "published"
DEFAULT_TRUST_LEVEL = "user_uploaded"
DEFAULT_LANGUAGE = "en"
DEFAULT_CONTENT_TYPE = "text/plain"
EXCERPT_CHARS = 500

# Location keys copied verbatim from chunk metadata when present. ``structure_path``
# is always present (it is a column, not metadata); ``section``/``heading`` are
# free text; the page/line keys must be positive integers.
_TEXT_LOCATION_KEYS = ("section", "heading")
_INT_LOCATION_KEYS = ("line_start", "line_end", "page_start", "page_end")
# Chunk-metadata keys that classify the chunk for retrieval filters. Both
# ingest and rebuild read them from the same persisted chunk metadata.
CONTENT_TYPE_KEY = "content_type"
LANGUAGE_KEY = "language"
TRUST_LEVEL_KEY = "trust_level"


def chunk_location(structure_path: str, metadata: Mapping[str, object]) -> dict[str, int | str]:
    """The citation location for one chunk, from its stored structure path and
    metadata. Tolerant of the string-typed metadata chunkers emit (``"12"``),
    strict about meaning (no non-positive pages/lines, no empty text)."""

    location: dict[str, int | str] = {"structure_path": structure_path}
    for key in _TEXT_LOCATION_KEYS:
        raw = metadata.get(key)
        if isinstance(raw, str) and raw.strip():
            location[key] = raw.strip()[:512]
    for key in _INT_LOCATION_KEYS:
        raw = metadata.get(key)
        if raw is None or isinstance(raw, bool):
            continue
        try:
            value = int(str(raw))
        except ValueError:
            continue
        if value >= 1:
            location[key] = value
    return location


@dataclass(frozen=True, slots=True)
class IndexableChunk:
    """Everything RAGCore knows about one published child chunk that belongs in
    the index -- independent of how the caller obtained it (fresh ingest or a
    read-back from PostgreSQL)."""

    workspace_id: UUID
    space_id: UUID
    source_id: UUID
    document_id: UUID
    document_version_id: UUID
    chunk_id: UUID
    parent_chunk_id: UUID | None
    structure_path: str
    content: str
    parser_version: str
    metadata: Mapping[str, object]

    @property
    def content_type(self) -> str:
        return _text(self.metadata.get(CONTENT_TYPE_KEY), DEFAULT_CONTENT_TYPE)

    @property
    def language(self) -> str:
        return _text(self.metadata.get(LANGUAGE_KEY), DEFAULT_LANGUAGE)

    @property
    def trust_level(self) -> str:
        return _text(self.metadata.get(TRUST_LEVEL_KEY), DEFAULT_TRUST_LEVEL)

    @property
    def location(self) -> dict[str, int | str]:
        return chunk_location(self.structure_path, self.metadata)


def build_index_payload(
    chunk: IndexableChunk,
    *,
    chunk_profile_version: str,
    embedding_model_digest: str,
    embedding_space_id: UUID | None = None,
) -> IndexPayload:
    """The one payload mapping. ``chunk_profile_version`` is the *collection
    profile* version the point is written under (what the Qdrant adapter and the
    candidate backend validate every point against), not the chunker's profile."""

    return IndexPayload(
        workspace_id=chunk.workspace_id,
        space_id=chunk.space_id,
        document_id=chunk.document_id,
        document_version_id=chunk.document_version_id,
        chunk_id=chunk.chunk_id,
        parent_chunk_id=chunk.parent_chunk_id,
        source_id=chunk.source_id,
        status=PUBLISHED_STATUS,
        content_type=chunk.content_type,
        language=chunk.language,
        trust_level=chunk.trust_level,
        location=chunk.location,
        parser_version=chunk.parser_version,
        chunk_profile_version=chunk_profile_version,
        embedding_model_digest=embedding_model_digest,
        embedding_space_id=embedding_space_id,
        text=chunk.content,
        excerpt=chunk.content[:EXCERPT_CHARS],
    )


def hybrid_index_point(
    *,
    point_id: UUID,
    dense_vector: tuple[float, ...],
    payload: IndexPayload,
    sparse_encoder: SparseEncoder,
) -> IndexPoint:
    """Build one dense+sparse point from a payload.

    The sparse vector is always derived from the payload's own indexed text
    (falling back to the excerpt exactly as retrieval does when reading it
    back), so the lexical representation can never drift from what the
    payload claims the chunk says.
    """

    sparse = sparse_encoder.encode_document(payload.text or payload.excerpt)
    return IndexPoint(
        point_id=point_id,
        dense_vector=dense_vector,
        payload=payload,
        sparse_indices=sparse.indices,
        sparse_values=sparse.values,
    )


def build_hybrid_point(
    chunk: IndexableChunk,
    *,
    dense_vector: tuple[float, ...],
    chunk_profile_version: str,
    embedding_model_digest: str,
    embedding_space_id: UUID | None = None,
    sparse_encoder: SparseEncoder,
) -> IndexPoint:
    """``IndexableChunk`` -> canonical payload -> hybrid point, in one call."""

    return hybrid_index_point(
        point_id=chunk.chunk_id,
        dense_vector=dense_vector,
        payload=build_index_payload(
            chunk,
            chunk_profile_version=chunk_profile_version,
            embedding_model_digest=embedding_model_digest,
            embedding_space_id=embedding_space_id,
        ),
        sparse_encoder=sparse_encoder,
    )


def _text(value: object, default: str) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return default


__all__ = [
    "CONTENT_TYPE_KEY",
    "DEFAULT_CONTENT_TYPE",
    "DEFAULT_LANGUAGE",
    "DEFAULT_TRUST_LEVEL",
    "LANGUAGE_KEY",
    "TRUST_LEVEL_KEY",
    "IndexableChunk",
    "build_hybrid_point",
    "build_index_payload",
    "chunk_location",
    "hybrid_index_point",
]
