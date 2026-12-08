"""Malformed/legacy Qdrant points must be detected, excluded, repaired or quarantined."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Iterable
from uuid import uuid4

import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models
from sqlalchemy.ext.asyncio import AsyncEngine

from ragcore.application.indexes import IndexBuildService
from ragcore.config import Settings
from ragcore.infrastructure.database import create_database_engine, create_session_factory
from ragcore.infrastructure.database.indexes import PostgresIndexOperationStore
from ragcore.infrastructure.qdrant import (
    CollectionKind,
    CollectionProfile,
    IndexPayload,
    IndexPoint,
)
from ragcore.infrastructure.qdrant.rebuild import QdrantRebuildStore

pytestmark = pytest.mark.integration


class FixtureSource:
    def __init__(self, points: Iterable[IndexPoint]) -> None:
        self.points = tuple(points)

    async def iter_points(self, profile: CollectionProfile) -> AsyncIterator[IndexPoint]:
        for point in self.points:
            yield point


class PassingSmoke:
    async def run(self, profile: CollectionProfile) -> None:
        return None


def make_profile() -> CollectionProfile:
    return CollectionProfile(
        kind=CollectionKind.DENSE,
        profile="malformed-test",
        version=uuid4().hex[:12],
        dimensions=4,
        model_digest="a" * 64,
    )


def make_point(profile: CollectionProfile, index: int) -> IndexPoint:
    point_id = uuid4()
    return IndexPoint(
        point_id=point_id,
        dense_vector=(0.1 + index, 0.2, 0.3, 0.4),
        sparse_indices=(index + 1, index + 9),
        sparse_values=(0.8, 0.3),
        payload=IndexPayload(
            workspace_id=uuid4(),
            space_id=uuid4(),
            document_id=uuid4(),
            document_version_id=uuid4(),
            chunk_id=point_id,
            parent_chunk_id=None,
            source_id=uuid4(),
            status="published",
            content_type="text/markdown",
            language="en",
            trust_level="source",
            location={"page": index + 1},
            parser_version="text-v1",
            chunk_profile_version=profile.version,
            embedding_model_digest=profile.model_digest,
            text=f"A safe indexed passage {index}.",
            excerpt=f"A safe indexed passage {index}.",
        ),
    )


@pytest.fixture
async def qdrant() -> AsyncIterator[AsyncQdrantClient]:
    client = AsyncQdrantClient(
        url=os.getenv("RAGCORE_QDRANT_URL", "http://qdrant:6333"),
        api_key=os.getenv("RAGCORE_QDRANT_API_KEY", "replace-me"),
        timeout=60,
    )
    try:
        yield client
    finally:
        await client.close()


@pytest.fixture
async def db_engine() -> AsyncIterator[AsyncEngine]:
    engine = create_database_engine(Settings(env="test"))
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest.fixture
def operations(db_engine: AsyncEngine) -> PostgresIndexOperationStore:
    return PostgresIndexOperationStore(create_session_factory(db_engine))


def _legacy_point_struct(point_id: object, profile: CollectionProfile) -> models.PointStruct:
    """A point written without the fingerprint fields our adapter now requires."""

    return models.PointStruct(
        id=point_id,
        vector={
            "dense": [0.5, 0.5, 0.5, 0.5],
            "sparse": models.SparseVector(indices=[1], values=[1.0]),
        },
        payload={
            "workspace_id": str(uuid4()),
            "space_id": str(uuid4()),
            "document_id": str(uuid4()),
            "status": "published",
            "text": "a legacy point written before fingerprinting existed",
        },
    )


async def test_malformed_point_matching_expected_id_is_repaired_not_served(
    qdrant: AsyncQdrantClient, operations: PostgresIndexOperationStore
) -> None:
    profile = make_profile()
    keep, repairable = make_point(profile, 0), make_point(profile, 1)
    store = QdrantRebuildStore(qdrant)
    service = IndexBuildService(store, operations)
    try:
        await service.build(profile, FixtureSource((keep, repairable)), PassingSmoke())

        # Simulate a corrupted/legacy point sharing the deterministic id of a real,
        # currently-published chunk: the fingerprint fields fail the wire-integrity
        # shape check.
        await qdrant.set_payload(
            collection_name=profile.collection_name,
            payload={"index_fingerprint": "not-a-valid-fingerprint"},
            points=[str(repairable.point_id)],
            wait=True,
            timeout=30,
        )

        valid_before, malformed_before = await store.list_points(profile)
        assert {item.point_id for item in valid_before} == {keep.point_id}
        assert {item.point_id for item in malformed_before} == {repairable.point_id}

        report = await service.reconcile(profile, FixtureSource((keep, repairable)))

        assert report.repairable_malformed_point_ids == (repairable.point_id,)
        assert report.quarantined_raw_ids == ()

        valid_after, malformed_after = await store.list_points(profile)
        assert malformed_after == ()
        assert {item.point_id for item in valid_after} == {keep.point_id, repairable.point_id}
    finally:
        await store.rollback(profile.alias_name, None)
        await qdrant.delete_collection(profile.collection_name)


async def test_malformed_point_with_no_matching_expected_id_is_quarantined(
    qdrant: AsyncQdrantClient, operations: PostgresIndexOperationStore
) -> None:
    profile = make_profile()
    keep = make_point(profile, 0)
    orphan_id = uuid4()
    store = QdrantRebuildStore(qdrant)
    service = IndexBuildService(store, operations)
    try:
        await service.build(profile, FixtureSource((keep,)), PassingSmoke())
        await qdrant.upsert(
            collection_name=profile.collection_name,
            points=[_legacy_point_struct(str(orphan_id), profile)],
            wait=True,
        )

        report = await service.reconcile(profile, FixtureSource((keep,)))

        assert report.repairable_malformed_point_ids == ()
        assert report.quarantined_raw_ids == (str(orphan_id),)

        valid_after, malformed_after = await store.list_points(profile)
        assert malformed_after == ()
        assert {item.point_id for item in valid_after} == {keep.point_id}
        assert await store.count_points(profile) == 1
    finally:
        await store.rollback(profile.alias_name, None)
        await qdrant.delete_collection(profile.collection_name)


async def test_point_with_non_deterministic_id_is_quarantined_by_raw_id(
    qdrant: AsyncQdrantClient, operations: PostgresIndexOperationStore
) -> None:
    profile = make_profile()
    keep = make_point(profile, 0)
    store = QdrantRebuildStore(qdrant)
    service = IndexBuildService(store, operations)
    try:
        await service.build(profile, FixtureSource((keep,)), PassingSmoke())
        # Qdrant accepts unsigned-integer ids too; our contract only issues UUIDv5
        # chunk ids, so an integer id can only be a foreign/legacy point.
        await qdrant.upsert(
            collection_name=profile.collection_name,
            points=[_legacy_point_struct(424242, profile)],
            wait=True,
        )

        _valid_before, malformed_before = await store.list_points(profile)
        assert len(malformed_before) == 1
        assert malformed_before[0].point_id is None
        assert malformed_before[0].raw_id == "424242"

        report = await service.reconcile(profile, FixtureSource((keep,)))

        assert report.quarantined_raw_ids == ("424242",)
        assert await store.count_points(profile) == 1
    finally:
        await store.rollback(profile.alias_name, None)
        await qdrant.delete_collection(profile.collection_name)


async def test_repeated_reconcile_after_repair_is_idempotent(
    qdrant: AsyncQdrantClient, operations: PostgresIndexOperationStore
) -> None:
    profile = make_profile()
    keep, repairable = make_point(profile, 0), make_point(profile, 1)
    orphan_id = uuid4()
    store = QdrantRebuildStore(qdrant)
    service = IndexBuildService(store, operations)
    try:
        await service.build(profile, FixtureSource((keep, repairable)), PassingSmoke())
        await qdrant.set_payload(
            collection_name=profile.collection_name,
            payload={"index_fingerprint": "not-a-valid-fingerprint"},
            points=[str(repairable.point_id)],
            wait=True,
            timeout=30,
        )
        await qdrant.upsert(
            collection_name=profile.collection_name,
            points=[_legacy_point_struct(str(orphan_id), profile)],
            wait=True,
        )

        first = await service.reconcile(profile, FixtureSource((keep, repairable)))
        assert first.repairable_malformed_point_ids == (repairable.point_id,)
        assert first.quarantined_raw_ids == (str(orphan_id),)

        second = await service.reconcile(profile, FixtureSource((keep, repairable)))
        assert second.missing_point_ids == ()
        assert second.orphan_point_ids == ()
        assert second.changed_point_ids == ()
        assert second.repairable_malformed_point_ids == ()
        assert second.quarantined_raw_ids == ()
        assert await store.count_points(profile) == 2
    finally:
        await store.rollback(profile.alias_name, None)
        await qdrant.delete_collection(profile.collection_name)
