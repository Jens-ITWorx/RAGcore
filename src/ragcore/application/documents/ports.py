"""Persistence port for transactional document publication."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import datetime
from typing import Protocol
from uuid import UUID

from ragcore.application.documents.models import (
    ArtifactRecord,
    ChunkRecord,
    DocumentDetail,
    DocumentListFilter,
    DocumentListPage,
    DocumentRecord,
    DocumentStatusRecord,
    DocumentVersionRecord,
    PublishedChunkRecord,
)


class DocumentRepository(Protocol):
    async def create_document(self, document: DocumentRecord) -> DocumentRecord: ...

    async def get_document(self, document_id: UUID) -> DocumentRecord | None: ...

    async def create_version(self, version: DocumentVersionRecord) -> DocumentVersionRecord: ...

    async def get_version(self, version_id: UUID) -> DocumentVersionRecord | None: ...

    async def publish_validated(
        self,
        version_id: UUID,
        artifacts: tuple[ArtifactRecord, ...],
        chunks: tuple[ChunkRecord, ...],
    ) -> DocumentVersionRecord: ...

    async def mark_version_failed(
        self,
        version_id: UUID,
        *,
        failure_code: str,
        retryable: bool,
        failed_at: datetime,
    ) -> DocumentVersionRecord | None:
        """Move an existing, not-yet-published version to FAILED with its
        content-free failure code. A PUBLISHED version is never touched
        (returns it unchanged); an unknown version returns ``None``."""
        ...

    async def record_failed_version(self, version: DocumentVersionRecord) -> DocumentVersionRecord:
        """Persist a FAILED version for an ingest that never got far enough to
        create one (parse/embed failed). Idempotent on the version identity:
        the same content failing the same way again updates the existing row's
        failure fields instead of violating the identity constraint."""
        ...

    async def mark_source_deleted(self, document_id: UUID) -> None: ...

    async def reactivate_source(self, document_id: UUID) -> None:
        """Undo ``mark_source_deleted`` because the sync source presented the item
        again; previously retired versions stay retired, the next published
        version becomes searchable."""
        ...

    async def get_document_by_source(
        self, workspace_id: UUID, source_key: str, external_id: str
    ) -> DocumentRecord | None: ...

    async def list_versions(self, document_id: UUID) -> tuple[DocumentVersionRecord, ...]:
        """Every version of a document regardless of state, newest first."""
        ...

    async def list_searchable_versions(
        self, document_id: UUID
    ) -> tuple[DocumentVersionRecord, ...]: ...

    async def list_documents_by_space(self, space_id: UUID) -> tuple[DocumentRecord, ...]: ...

    async def list_documents_by_space_with_status(
        self, space_id: UUID
    ) -> tuple[DocumentStatusRecord, ...]:
        """Documents in one space with the real state of their newest version."""
        ...

    async def list_documents_by_source(
        self, workspace_id: UUID, source_id: UUID
    ) -> tuple[DocumentRecord, ...]:
        """Every document (active AND retired) a canonical source owns in a
        workspace — the sync client's authoritative 'what do I currently have'."""
        ...

    async def list_documents(
        self, workspace_id: UUID, filters: DocumentListFilter
    ) -> DocumentListPage:
        """Workspace-wide, bounded, filterable document listing with status."""
        ...

    async def get_document_detail(
        self, document_id: UUID, *, version_id: UUID | None = None
    ) -> DocumentDetail | None:
        """One document with its versions and the chunks/artifacts of the
        requested (default: newest) version."""
        ...

    async def count_documents_by_source(self, source_ids: tuple[UUID, ...]) -> dict[UUID, int]:
        """Active (non-retired) document counts per canonical source."""
        ...

    def iter_published_content(self) -> AsyncIterator[PublishedChunkRecord]:
        """Stream every chunk of every currently-published, non-source-deleted
        document version -- the authoritative content a full reindex must cover."""
        ...


__all__ = ["DocumentRepository"]
