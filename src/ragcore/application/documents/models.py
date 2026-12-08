"""Typed document publication records."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from uuid import UUID

from ragcore.domain.sources import source_id_from_key


class DocumentVersionState(StrEnum):
    """Every state the enum names; production persistence uses the subset
    documented in :data:`PRODUCTION_VERSION_STATES`."""

    ACQUIRED = "acquired"
    SECURITY_CHECKED = "security_checked"
    PARSED = "parsed"
    NORMALIZED = "normalized"
    CHUNKED = "chunked"
    EMBEDDED = "embedded"
    INDEXED = "indexed"
    VALIDATED = "validated"
    PUBLISHED = "published"
    SUPERSEDED = "superseded"
    RETIRED = "retired"
    FAILED = "failed"


# The states the production ingest runtime really persists. The in-flight
# stages (parsed/chunked/embedded/...) are not checkpointed -- a job either
# reaches VALIDATED (content persisted, indexing about to run), PUBLISHED
# (indexed and searchable), or FAILED (terminal, with a failure code); later
# lifecycle moves a version to SUPERSEDED or RETIRED. Screens and docs
# describe exactly this model, never the unused intermediate names.
PRODUCTION_VERSION_STATES: frozenset[DocumentVersionState] = frozenset(
    {
        DocumentVersionState.VALIDATED,
        DocumentVersionState.PUBLISHED,
        DocumentVersionState.SUPERSEDED,
        DocumentVersionState.RETIRED,
        DocumentVersionState.FAILED,
    }
)


class DocumentFailureCode(StrEnum):
    """Content-free, user-safe reasons an ingest ended terminally."""

    MALFORMED_REQUEST = "malformed_request"
    BLOB_MISSING = "blob_missing"
    SECURITY_QUARANTINED = "security_quarantined"
    UNSUPPORTED_MEDIA_TYPE = "unsupported_media_type"
    PARSE_FAILED = "parse_failed"
    PARSE_TIMEOUT = "parse_timeout"
    NO_INDEXABLE_CONTENT = "no_indexable_content"
    EMBEDDING_FAILED = "embedding_failed"
    INDEX_FAILED = "index_failed"
    INDEX_PROFILE_MISMATCH = "index_profile_mismatch"
    NO_EMBEDDING_PROFILE = "no_embedding_profile"
    SOURCE_OWNERSHIP_CONFLICT = "source_ownership_conflict"
    UNEXPECTED = "unexpected"


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    id: UUID
    workspace_id: UUID
    space_id: UUID
    source_key: str
    external_id: str
    title: str
    source_deleted: bool = False
    # The canonical source this document belongs to (see
    # ``domain.sources.identity``). Always a real UUID after construction: a
    # caller that does not pass it gets the deterministic derivation from
    # ``source_key``/``space_id`` -- the same rule the backfill migration used.
    source_id: UUID = field(default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.source_id is None:
            object.__setattr__(
                self,
                "source_id",
                source_id_from_key(self.source_key, space_id=self.space_id),
            )


@dataclass(frozen=True, slots=True)
class DocumentVersionRecord:
    id: UUID
    document_id: UUID
    source_fingerprint: str
    content_hash: str
    parser_version: str
    chunk_profile_version: str
    state: DocumentVersionState
    created_at: datetime | None = None
    updated_at: datetime | None = None
    # The ingest job that produced (or failed to produce) this version --
    # what makes a failed document traceable to its job from either side.
    job_id: UUID | None = None
    # Connector-level revision of the item this version came from (a Git
    # commit, for instance); None for sources without one.
    source_revision: str | None = None
    failure_code: str | None = None
    failure_retryable: bool | None = None
    failed_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    id: UUID
    document_version_id: UUID
    kind: str
    content_hash: str
    storage_key: str
    size_bytes: int
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    id: UUID
    document_version_id: UUID
    structure_path: str
    content_hash: str
    chunk_profile_version: str
    content: str
    token_count: int
    parent_id: UUID | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DocumentStatusRecord:
    """One document plus the real state of its most recent version.

    What list screens must show instead of pretending every stored document
    is searchable: a version that failed indexing, is mid-pipeline, or was
    never published is visibly not "Searchable".
    """

    document: DocumentRecord
    latest_state: DocumentVersionState | None
    parser_version: str | None
    chunk_profile_version: str | None
    updated_at: datetime | None
    failure_code: str | None = None
    failure_retryable: bool | None = None
    latest_version_id: UUID | None = None
    latest_job_id: UUID | None = None

    @property
    def searchable(self) -> bool:
        return (
            self.latest_state is DocumentVersionState.PUBLISHED and not self.document.source_deleted
        )

    @property
    def failed(self) -> bool:
        return self.latest_state is DocumentVersionState.FAILED


@dataclass(frozen=True, slots=True)
class PublishedChunkRecord:
    """One indexable chunk from the currently-published version of a
    non-source-deleted document, joined with the identity fields an
    authoritative reindex needs (workspace/space/source scope, parser version)."""

    workspace_id: UUID
    space_id: UUID
    document_id: UUID
    document_version_id: UUID
    chunk_id: UUID
    parent_id: UUID | None
    structure_path: str
    content: str
    parser_version: str
    metadata: Mapping[str, object] = field(default_factory=dict)
    source_id: UUID = field(default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.source_id is None:
            raise ValueError("published chunk records must carry their canonical source_id")


@dataclass(frozen=True, slots=True)
class DocumentListFilter:
    """Bounded, typed listing filter for workspace-wide document screens."""

    space_id: UUID | None = None
    source_id: UUID | None = None
    state: str | None = None
    search: str | None = None
    include_retired: bool = False
    limit: int = 50
    offset: int = 0

    def __post_init__(self) -> None:
        if not 1 <= self.limit <= 500 or self.offset < 0:
            raise ValueError("document listing bounds are outside the allowed range")
        if self.search is not None and len(self.search) > 200:
            raise ValueError("document search text is too long")


@dataclass(frozen=True, slots=True)
class DocumentListPage:
    items: tuple[DocumentStatusRecord, ...]
    total: int
    limit: int
    offset: int


@dataclass(frozen=True, slots=True)
class DocumentDetail:
    """Everything the document detail screen shows, loaded in one round trip
    per concern (document, versions, chunks of the shown version)."""

    document: DocumentRecord
    versions: tuple[DocumentVersionRecord, ...]
    shown_version: DocumentVersionRecord | None
    chunks: tuple[ChunkRecord, ...]
    artifacts: tuple[ArtifactRecord, ...]


__all__ = [
    "PRODUCTION_VERSION_STATES",
    "ArtifactRecord",
    "ChunkRecord",
    "DocumentDetail",
    "DocumentFailureCode",
    "DocumentListFilter",
    "DocumentListPage",
    "DocumentRecord",
    "DocumentStatusRecord",
    "DocumentVersionRecord",
    "DocumentVersionState",
    "PublishedChunkRecord",
]
