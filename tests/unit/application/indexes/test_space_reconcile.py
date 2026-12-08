from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID, uuid4

import pytest

from ragcore.application.documents import (
    DocumentRecord,
    DocumentVersionRecord,
    DocumentVersionState,
)
from ragcore.application.indexes.space_reconcile import (
    MAX_DELETE_BATCH,
    SpaceIndexReconciler,
    SpacePoint,
)


class _Profile:
    collection_name = "rag_dense_test_v1"
    alias_name = "rag_dense_test_active"
    version = "v1"
    model_digest = "a" * 64


class FakeDocuments:
    def __init__(self) -> None:
        self.documents: list[DocumentRecord] = []
        self.versions: dict[UUID, list[DocumentVersionRecord]] = {}

    def add(self, document: DocumentRecord, *versions: DocumentVersionRecord) -> None:
        self.documents.append(document)
        self.versions[document.id] = list(versions)

    async def list_documents_by_space(self, space_id: UUID) -> tuple[DocumentRecord, ...]:
        return tuple(d for d in self.documents if d.space_id == space_id)

    async def list_searchable_versions(
        self, document_id: UUID
    ) -> tuple[DocumentVersionRecord, ...]:
        document = next(d for d in self.documents if d.id == document_id)
        if document.source_deleted:
            return ()
        return tuple(
            v
            for v in self.versions.get(document_id, ())
            if v.state is DocumentVersionState.PUBLISHED
        )


class FakeStore:
    def __init__(self, points: dict[UUID, list[SpacePoint]]) -> None:
        self.points = points
        self.deleted: list[list[UUID]] = []

    async def list_space_points(self, profile: object, space_id: UUID) -> tuple[SpacePoint, ...]:
        return tuple(self.points.get(space_id, ()))

    async def delete_points(self, profile: object, point_ids: Sequence[UUID]) -> None:
        self.deleted.append(list(point_ids))


def _document(space_id: UUID, *, retired: bool = False) -> DocumentRecord:
    return DocumentRecord(
        id=uuid4(),
        workspace_id=uuid4(),
        space_id=space_id,
        source_key=str(uuid4()),
        external_id=f"record-{uuid4()}",
        title="record",
        source_deleted=retired,
    )


def _version(document_id: UUID, state: DocumentVersionState) -> DocumentVersionRecord:
    return DocumentVersionRecord(
        id=uuid4(),
        document_id=document_id,
        source_fingerprint="a" * 64,
        content_hash="b" * 64,
        parser_version="text-v1",
        chunk_profile_version="prose-v1",
        state=state,
    )


def _points(document: DocumentRecord, version: DocumentVersionRecord, n: int) -> list[SpacePoint]:
    return [
        SpacePoint(point_id=uuid4(), document_id=document.id, document_version_id=version.id)
        for _ in range(n)
    ]


@pytest.mark.asyncio
async def test_reconcile_drops_superseded_and_retired_points_only_in_the_space() -> None:
    space, other_space = uuid4(), uuid4()
    documents = FakeDocuments()
    current = _document(space)
    published = _version(current.id, DocumentVersionState.PUBLISHED)
    superseded = _version(current.id, DocumentVersionState.SUPERSEDED)
    documents.add(current, published, superseded)
    retired = _document(space, retired=True)
    retired_version = _version(retired.id, DocumentVersionState.PUBLISHED)
    documents.add(retired, retired_version)
    foreign = _document(other_space)
    foreign_version = _version(foreign.id, DocumentVersionState.PUBLISHED)
    documents.add(foreign, foreign_version)

    keep = _points(current, published, 3)
    stale = _points(current, superseded, 2)
    gone = _points(retired, retired_version, 4)
    store = FakeStore(
        {space: keep + stale + gone, other_space: _points(foreign, foreign_version, 5)}
    )

    report = await SpaceIndexReconciler(store, _Profile()).reconcile(space, documents)  # type: ignore[arg-type]

    deleted = {point_id for batch in store.deleted for point_id in batch}
    assert deleted == {p.point_id for p in stale + gone}
    assert report.points_before == 9
    assert report.deleted_points == 6
    assert report.points_after == 3
    assert report.searchable_versions == 1
    assert report.documents_total == 2
    assert report.documents_retired == 1
    assert report.orphaned_documents == 2
    # The other space was never touched.
    assert store.points[other_space] and all(
        p.point_id not in deleted for p in store.points[other_space]
    )


@pytest.mark.asyncio
async def test_reconcile_is_idempotent_and_batches_deletes() -> None:
    space = uuid4()
    documents = FakeDocuments()
    document = _document(space)
    old = _version(document.id, DocumentVersionState.SUPERSEDED)
    new = _version(document.id, DocumentVersionState.PUBLISHED)
    documents.add(document, old, new)
    stale = _points(document, old, MAX_DELETE_BATCH + 10)
    store = FakeStore({space: stale + _points(document, new, 1)})

    first = await SpaceIndexReconciler(store, _Profile()).reconcile(space, documents)  # type: ignore[arg-type]
    assert first.deleted_points == MAX_DELETE_BATCH + 10
    assert [len(batch) for batch in store.deleted] == [MAX_DELETE_BATCH, 10]

    store.points[space] = [p for p in store.points[space] if p.document_version_id == new.id]
    second = await SpaceIndexReconciler(store, _Profile()).reconcile(space, documents)  # type: ignore[arg-type]
    assert second.deleted_points == 0
    assert second.points_after == 1
