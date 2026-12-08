"""Transport schemas for document read/retire routes."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel

from ragcore.application.documents import DocumentRecord, DocumentVersionRecord
from ragcore.application.indexes.space_reconcile import SpaceReconciliationReport


class DocumentVersionOut(BaseModel):
    id: UUID
    document_id: UUID
    status: str
    source_fingerprint: str
    content_sha256: str
    created_at: datetime | None = None


class DocumentOut(BaseModel):
    id: UUID
    space_id: UUID
    source_id: UUID | None
    external_id: str
    title: str
    status: str
    active_version: DocumentVersionOut | None = None


class DocumentPage(BaseModel):
    items: list[DocumentOut]
    next_cursor: str | None = None


class SpaceIndexReconciliationOut(BaseModel):
    """Outcome of one per-space index reconciliation (see ``SpaceIndexReconciler``)."""

    space_id: UUID
    documents_total: int
    documents_retired: int
    searchable_versions: int
    points_before: int
    deleted_points: int
    orphaned_documents: int
    points_after: int


def reconciliation_out(report: SpaceReconciliationReport) -> SpaceIndexReconciliationOut:
    return SpaceIndexReconciliationOut(
        space_id=report.space_id,
        documents_total=report.documents_total,
        documents_retired=report.documents_retired,
        searchable_versions=report.searchable_versions,
        points_before=report.points_before,
        deleted_points=report.deleted_points,
        orphaned_documents=report.orphaned_documents,
        points_after=report.points_after,
    )


class DocumentVersionPage(BaseModel):
    items: list[DocumentVersionOut]
    next_cursor: str | None = None


def version_out(version: DocumentVersionRecord) -> DocumentVersionOut:
    return DocumentVersionOut(
        id=version.id,
        document_id=version.document_id,
        status=version.state.value,
        source_fingerprint=version.source_fingerprint,
        content_sha256=version.content_hash,
        created_at=version.created_at,
    )


def document_out(
    document: DocumentRecord, active_version: DocumentVersionRecord | None
) -> DocumentOut:
    """``source_id`` reconstructs the UUID a sync client supplied as
    ``source_key``. It's ``None`` for a document ingested without one --
    these routes are also reachable (by id) for an ad hoc upload whose
    ``source_key`` is the content-hash fallback, not a UUID."""

    try:
        source_id = UUID(document.source_key)
    except ValueError:
        source_id = None
    return DocumentOut(
        id=document.id,
        space_id=document.space_id,
        source_id=source_id,
        external_id=document.external_id,
        title=document.title,
        status="source_deleted" if document.source_deleted else "active",
        active_version=version_out(active_version) if active_version is not None else None,
    )


__all__ = [
    "DocumentOut",
    "DocumentPage",
    "DocumentVersionOut",
    "DocumentVersionPage",
    "SpaceIndexReconciliationOut",
    "document_out",
    "reconciliation_out",
    "version_out",
]
