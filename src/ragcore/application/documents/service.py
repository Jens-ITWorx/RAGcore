"""Application use cases for safe publication and source deletion."""

from __future__ import annotations

from uuid import UUID

from ragcore.application.documents.models import (
    ArtifactRecord,
    ChunkRecord,
    DocumentVersionRecord,
    DocumentVersionState,
)
from ragcore.application.documents.ports import DocumentRepository


class DocumentPublicationError(RuntimeError):
    """Raised when a document version cannot make an atomic state transition."""


class DocumentPublicationService:
    """Keep validated publication and source deletion behind one application boundary."""

    def __init__(self, repository: DocumentRepository) -> None:
        self._repository = repository

    async def publish_validated(
        self,
        version_id: UUID,
        *,
        artifacts: tuple[ArtifactRecord, ...],
        chunks: tuple[ChunkRecord, ...],
    ) -> DocumentVersionRecord:
        version = await self._repository.get_version(version_id)
        if version is None:
            raise DocumentPublicationError("document version was not found")
        if version.state is DocumentVersionState.PUBLISHED:
            return version
        if version.state is not DocumentVersionState.VALIDATED:
            raise DocumentPublicationError("only validated versions can be published")
        return await self._repository.publish_validated(version_id, artifacts, chunks)

    async def mark_source_deleted(self, document_id: UUID) -> None:
        await self._repository.mark_source_deleted(document_id)

    async def reactivate_source(self, document_id: UUID) -> None:
        await self._repository.reactivate_source(document_id)


__all__ = ["DocumentPublicationError", "DocumentPublicationService"]
