"""Typed, server-owned values used by the Qdrant adapter."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID

_DIGEST = re.compile(r"^(?:sha256:)?[0-9a-f]{64}$")
_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
MAX_EMBEDDING_DIMENSIONS = 16_384
MAX_SPARSE_ENTRIES = 65_536
MAX_TEXT_BYTES = 1_048_576
MAX_EXCERPT_BYTES = 131_072


class CollectionKind(StrEnum):
    DENSE = "dense"
    CODE = "code"


@dataclass(frozen=True, slots=True)
class CollectionProfile:
    """Immutable collection identity and embedding contract."""

    kind: CollectionKind
    profile: str
    version: str
    dimensions: int
    model_digest: str
    embedding_space_id: UUID | None = None

    def __post_init__(self) -> None:
        if not _NAME.fullmatch(self.profile) or not _NAME.fullmatch(self.version):
            raise ValueError("collection profile and version must be safe identifiers")
        if self.dimensions < 1 or self.dimensions > MAX_EMBEDDING_DIMENSIONS:
            raise ValueError("embedding dimensions must be between 1 and 16384")
        if not _DIGEST.fullmatch(self.model_digest):
            raise ValueError("model_digest must be a SHA-256 digest")

    @property
    def collection_name(self) -> str:
        return f"rag_{self.kind.value}_{self.profile}_{self.version}"

    @property
    def alias_name(self) -> str:
        return f"rag_{self.kind.value}_{self.profile}_active"


@dataclass(frozen=True, slots=True)
class IndexPayload:
    """The complete payload contract; callers cannot inject raw payload keys."""

    workspace_id: UUID
    space_id: UUID
    document_id: UUID
    document_version_id: UUID
    chunk_id: UUID
    parent_chunk_id: UUID | None
    source_id: UUID
    status: str
    content_type: str
    language: str
    trust_level: str
    location: Mapping[str, int | str]
    parser_version: str
    chunk_profile_version: str
    embedding_model_digest: str
    text: str
    excerpt: str
    embedding_space_id: UUID | None = None

    def __post_init__(self) -> None:
        if not self.status or not self.content_type or not self.language or not self.trust_level:
            raise ValueError("payload classification fields must not be empty")
        if not _DIGEST.fullmatch(self.embedding_model_digest):
            raise ValueError("embedding_model_digest must be a SHA-256 digest")
        if not self.text and not self.excerpt:
            raise ValueError("payload must contain text or excerpt")
        if len(self.text.encode("utf-8")) > MAX_TEXT_BYTES:
            raise ValueError("text exceeds the indexed payload limit")
        if len(self.excerpt.encode("utf-8")) > MAX_EXCERPT_BYTES:
            raise ValueError("excerpt exceeds the indexed payload limit")

    def as_dict(self) -> dict[str, object]:
        return {
            "workspace_id": str(self.workspace_id),
            "space_id": str(self.space_id),
            "document_id": str(self.document_id),
            "document_version_id": str(self.document_version_id),
            "chunk_id": str(self.chunk_id),
            "parent_chunk_id": str(self.parent_chunk_id) if self.parent_chunk_id else None,
            "source_id": str(self.source_id),
            "status": self.status,
            "content_type": self.content_type,
            "language": self.language,
            "trust_level": self.trust_level,
            "location": dict(self.location),
            "parser_version": self.parser_version,
            "chunk_profile_version": self.chunk_profile_version,
            "embedding_model_digest": self.embedding_model_digest,
            "embedding_space_id": (
                str(self.embedding_space_id) if self.embedding_space_id is not None else None
            ),
            "text": self.text,
            "excerpt": self.excerpt,
        }


@dataclass(frozen=True, slots=True)
class IndexPoint:
    """A typed point with optional sparse lexical values."""

    point_id: UUID
    dense_vector: tuple[float, ...]
    payload: IndexPayload
    sparse_indices: tuple[int, ...] = ()
    sparse_values: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.point_id.int == 0:
            raise ValueError("point_id must not be nil")
        if len(self.sparse_indices) != len(self.sparse_values):
            raise ValueError("sparse indices and values must have equal lengths")
        if len(self.sparse_indices) > MAX_SPARSE_ENTRIES:
            raise ValueError("sparse vector exceeds the entry limit")
        if any(not math.isfinite(value) for value in self.dense_vector + self.sparse_values):
            raise ValueError("vectors must contain finite values")
        if any(index < 0 for index in self.sparse_indices):
            raise ValueError("sparse indices must not be negative")


__all__ = [
    "CollectionKind",
    "CollectionProfile",
    "IndexPayload",
    "IndexPoint",
]
