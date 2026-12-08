"""Per-space index reconciliation.

A sync client that uploads many small documents (one per source record) and
retires the ones its source no longer has needs one more primitive than
``POST /v1/uploads`` and ``POST /v1/documents/{id}/retire`` give it: a way to
make the *searchable index* of its space match the *published, non-retired*
document versions that Postgres says are current. Publishing a new version
marks the previous one ``superseded`` and retiring a document sets
``source_deleted``, but neither touches the vector points that were indexed
for the old content — until now they stayed searchable until a full collection
reconcile ran.

``SpaceIndexReconciler`` is deliberately narrow and generic:

* it only ever looks at points whose payload ``space_id`` is the requested
  space — other spaces/tenants in the same collection are never read or
  written;
* "expected" is derived from the document repository alone (every published
  version of every non-retired document in that space), never from content
  heuristics;
* it deletes only points whose ``document_version_id`` is not expected; it
  never re-embeds or re-inserts anything (a missing point is a job/ingest
  concern, not a reconciliation concern);
* it is idempotent and bounded (deletes in batches of the store's own limit).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from ragcore.application.documents import DocumentRepository
from ragcore.application.indexes.models import CollectionProfileLike

MAX_DELETE_BATCH = 256


@dataclass(frozen=True, slots=True)
class SpacePoint:
    """The minimum a reconciler needs to know about one indexed point."""

    point_id: UUID
    document_id: UUID
    document_version_id: UUID


class SpaceIndexStore(Protocol):
    """Subset of the derived-index store the reconciler depends on."""

    async def list_space_points(
        self, profile: CollectionProfileLike, space_id: UUID
    ) -> tuple[SpacePoint, ...]: ...

    async def delete_points(
        self, profile: CollectionProfileLike, point_ids: Sequence[UUID]
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class SpaceReconciliationReport:
    space_id: UUID
    documents_total: int
    documents_retired: int
    searchable_versions: int
    points_before: int
    deleted_points: int
    orphaned_documents: int
    points_after: int


class SpaceIndexReconciler:
    def __init__(self, store: SpaceIndexStore, profile: CollectionProfileLike) -> None:
        self._store = store
        self._profile = profile

    async def reconcile(
        self, space_id: UUID, documents: DocumentRepository
    ) -> SpaceReconciliationReport:
        records = await documents.list_documents_by_space(space_id)
        expected_versions: set[UUID] = set()
        retired = 0
        for record in records:
            if record.source_deleted:
                retired += 1
                continue
            for version in await documents.list_searchable_versions(record.id):
                expected_versions.add(version.id)

        points = await self._store.list_space_points(self._profile, space_id)
        orphaned = [point for point in points if point.document_version_id not in expected_versions]
        orphaned_documents = {point.document_id for point in orphaned}
        for start in range(0, len(orphaned), MAX_DELETE_BATCH):
            batch = orphaned[start : start + MAX_DELETE_BATCH]
            await self._store.delete_points(self._profile, [point.point_id for point in batch])

        return SpaceReconciliationReport(
            space_id=space_id,
            documents_total=len(records),
            documents_retired=retired,
            searchable_versions=len(expected_versions),
            points_before=len(points),
            deleted_points=len(orphaned),
            orphaned_documents=len(orphaned_documents),
            points_after=len(points) - len(orphaned),
        )


__all__ = [
    "MAX_DELETE_BATCH",
    "SpaceIndexReconciler",
    "SpaceIndexStore",
    "SpacePoint",
    "SpaceReconciliationReport",
]
