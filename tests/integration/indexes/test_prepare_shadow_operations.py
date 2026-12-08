"""M11-02 against real PostgreSQL and Qdrant: prepare, lease renewal, history.

The operator-started rebuild builds a new collection while an existing one
(standing in for the collection search reads) stays untouched, and the durable
operation log shows exactly what happened -- including a failure and its
compensation, and a lease another process reclaimed.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from qdrant_client import AsyncQdrantClient
from sqlalchemy.ext.asyncio import AsyncEngine
from test_rebuild import FixtureSource, make_point, make_profile

from ragcore.application.indexes import (
    IndexBuildError,
    IndexBuildService,
    IndexBuildState,
    IndexOperationStatus,
)
from ragcore.config import Settings
from ragcore.infrastructure.database import create_database_engine, create_session_factory
from ragcore.infrastructure.database.indexes import PostgresIndexOperationStore
from ragcore.infrastructure.qdrant import CollectionProfile
from ragcore.infrastructure.qdrant.rebuild import QdrantRebuildStore
from ragcore.infrastructure.qdrant.smoke import QdrantGoldenSmoke

pytestmark = pytest.mark.integration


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


class FailingSource:
    def __init__(self, profile: CollectionProfile) -> None:
        self.profile = profile

    async def iter_points(self, profile: CollectionProfile) -> AsyncIterator[object]:
        yield make_point(self.profile, 0)
        raise RuntimeError("embedding provider unavailable")


async def _drop(qdrant: AsyncQdrantClient, *profiles: CollectionProfile) -> None:
    for profile in profiles:
        if await qdrant.collection_exists(profile.collection_name):
            await qdrant.delete_collection(profile.collection_name)


async def test_prepare_builds_a_verified_shadow_and_leaves_the_active_collection_alone(
    qdrant: AsyncQdrantClient, operations: PostgresIndexOperationStore
) -> None:
    active = make_profile()
    candidate = CollectionProfile(
        kind=active.kind,
        profile=active.profile,
        version=uuid4().hex[:12],
        dimensions=active.dimensions,
        model_digest=active.model_digest,
    )
    store = QdrantRebuildStore(qdrant)
    service = IndexBuildService(store, operations)
    try:
        await service.build(
            active, FixtureSource((make_point(active, 0),)), QdrantGoldenSmoke(qdrant)
        )
        report = await service.prepare(
            candidate,
            FixtureSource((make_point(candidate, 0), make_point(candidate, 1))),
            QdrantGoldenSmoke(qdrant),
            provenance={"embedding_profile_id": "fixture", "request_id": "r-1"},
        )

        assert report.state is IndexBuildState.READY
        assert report.validation.actual_count == 2
        # The collection search reads is unchanged: alias and points.
        assert await store.current_alias_target(active.alias_name) == active.collection_name
        assert await store.count_points(active) == 1
        assert await store.count_points(candidate) == 2

        [record] = [r for r in await operations.list_recent(50) if r.id == report.operation_id]
        assert record.operation == "prepare"
        assert record.status is IndexOperationStatus.SUCCEEDED
        assert [step.step for step in record.steps] == [
            "created_shadow",
            "streamed_build",
            "validated",
            "smoke_passed",
            "ready_for_activation",
        ]
        assert record.steps[0].details["request_id"] == "r-1"
        assert record.steps[1].details["point_count"] == 2
        assert await operations.in_progress(active.alias_name, now=datetime.now(UTC)) is None

        # A second request for the same version must not reuse (or later
        # delete) the collection it already built.
        with pytest.raises(IndexBuildError, match="already exists"):
            await service.prepare(
                candidate, FixtureSource((make_point(candidate, 0),)), QdrantGoldenSmoke(qdrant)
            )
        assert await store.count_points(candidate) == 2
    finally:
        await store.rollback(active.alias_name, None)
        await _drop(qdrant, active, candidate)


async def test_a_failed_prepare_is_compensated_and_recorded(
    qdrant: AsyncQdrantClient, operations: PostgresIndexOperationStore
) -> None:
    profile = make_profile()
    service = IndexBuildService(QdrantRebuildStore(qdrant), operations)
    try:
        with pytest.raises(IndexBuildError):
            await service.prepare(profile, FailingSource(profile), QdrantGoldenSmoke(qdrant))
        assert not await qdrant.collection_exists(profile.collection_name)
        [record] = [
            r
            for r in await operations.list_recent(50)
            if r.collection_name == profile.collection_name
        ]
        assert record.status is IndexOperationStatus.FAILED_COMPENSATED
        assert record.error_code == "build_failed"
    finally:
        await _drop(qdrant, profile)


async def test_lease_renewal_holds_the_lock_and_a_reclaimed_lease_cannot_be_renewed(
    operations: PostgresIndexOperationStore,
) -> None:
    alias = f"rag_dense_lease_{uuid4().hex[:8]}_active"
    start = datetime.now(UTC)
    lease = timedelta(seconds=60)
    operation_id = await operations.begin(
        alias_name=alias,
        operation="prepare",
        collection_name="c1",
        owner_token="owner-1",
        now=start,
        lease_duration=lease,
    )
    assert operation_id is not None

    # Renewed before expiry: still the owner long after the first lease ended.
    later = start + timedelta(seconds=50)
    assert await operations.renew_lease(operation_id, "owner-1", now=later, lease_duration=lease)
    assert (
        await operations.begin(
            alias_name=alias,
            operation="build",
            collection_name="c2",
            owner_token="owner-2",
            now=start + timedelta(seconds=90),
            lease_duration=lease,
        )
        is None
    )
    assert not await operations.renew_lease(
        operation_id, "someone-else", now=later, lease_duration=lease
    )

    # Once the lease lapses, another operation reclaims the alias and the
    # original owner can never renew its way back in.
    expired = later + lease + timedelta(seconds=1)
    second = await operations.begin(
        alias_name=alias,
        operation="build",
        collection_name="c2",
        owner_token="owner-2",
        now=expired,
        lease_duration=lease,
    )
    assert second is not None
    assert not await operations.renew_lease(
        operation_id, "owner-1", now=expired, lease_duration=lease
    )
    reclaimed = [r for r in await operations.list_recent(50) if r.id == operation_id]
    assert reclaimed[0].status is IndexOperationStatus.NEEDS_REPAIR
    live = await operations.in_progress(alias, now=expired)
    assert live is not None and live.id == second
    # A crashed holder whose lease lapsed is not "in progress" for requests.
    assert await operations.in_progress(alias, now=expired + lease + timedelta(seconds=1)) is None
    await operations.finish(second, "owner-2", IndexOperationStatus.SUCCEEDED, now=expired)
