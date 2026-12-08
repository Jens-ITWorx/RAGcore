"""IndexBuildService.prepare: an authoritative shadow build that never cuts over.

The operator-started rebuild (M11-02) builds and verifies a *new* collection
while search keeps reading the currently selected one. These tests prove it
never mutates an alias, never touches a collection it did not create, keeps
its alias lock alive for the whole build, and compensates every failure.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest

from ragcore.application.indexes import (
    INDEX_BATCH_SIZE,
    IndexBuildError,
    IndexBuildService,
    IndexBuildState,
    IndexLockTimeoutError,
    IndexOperationStatus,
    IndexTargetExistsError,
    MalformedIndexPoint,
    StoredIndexPoint,
    index_point_fingerprint,
)
from ragcore.infrastructure.qdrant.models import (
    CollectionKind,
    CollectionProfile,
    IndexPayload,
    IndexPoint,
)

PROFILE = CollectionProfile(
    kind=CollectionKind.DENSE,
    profile="hybrid",
    version="v2",
    dimensions=4,
    model_digest="b" * 64,
)
ACTIVE_COLLECTION = "rag_dense_hybrid_v1"


def _point(index: int) -> IndexPoint:
    chunk_id = uuid4()
    return IndexPoint(
        point_id=chunk_id,
        dense_vector=(0.1, 0.2, 0.3, 0.4),
        sparse_indices=(),
        sparse_values=(),
        payload=IndexPayload(
            workspace_id=uuid4(),
            space_id=uuid4(),
            document_id=uuid4(),
            document_version_id=uuid4(),
            chunk_id=chunk_id,
            parent_chunk_id=None,
            source_id=uuid4(),
            status="published",
            content_type="text/markdown",
            language="en",
            trust_level="source",
            location={"page": index},
            parser_version="text-v1",
            chunk_profile_version=PROFILE.version,
            embedding_model_digest=PROFILE.model_digest,
            text=f"passage {index}",
            excerpt=f"passage {index}",
        ),
    )


class Store:
    def __init__(self, *, existing: set[str] | None = None) -> None:
        self.collections: dict[str, dict[UUID, str]] = {name: {} for name in (existing or set())}
        self.aliases = {PROFILE.alias_name: ACTIVE_COLLECTION}
        self.alias_mutations: list[str] = []
        self.deleted: list[str] = []
        self.fail_upsert_after: int | None = None
        self.upserts = 0
        self.created_by_someone_else: str | None = None
        self.exists_error: Exception | None = None

    async def collection_exists(self, profile: CollectionProfile) -> bool:
        if self.exists_error is not None:
            raise self.exists_error
        return profile.collection_name in self.collections

    async def create_shadow(self, profile: CollectionProfile) -> None:
        self.collections.setdefault(profile.collection_name, {})

    async def create_new_shadow(self, profile: CollectionProfile) -> None:
        if self.created_by_someone_else == profile.collection_name:
            # Another creator won the race after the existence check.
            self.collections[profile.collection_name] = {}
        if profile.collection_name in self.collections:
            raise IndexTargetExistsError("target collection already exists")
        self.collections[profile.collection_name] = {}

    async def delete_shadow(self, profile: CollectionProfile) -> None:
        self.deleted.append(profile.collection_name)
        self.collections.pop(profile.collection_name, None)

    async def upsert_points(self, profile: CollectionProfile, points: Sequence[IndexPoint]) -> None:
        self.upserts += 1
        if self.fail_upsert_after is not None and self.upserts > self.fail_upsert_after:
            raise RuntimeError("qdrant write failed")
        for point in points:
            self.collections[profile.collection_name][point.point_id] = index_point_fingerprint(
                point
            )

    async def delete_points(self, profile: object, point_ids: Sequence[UUID]) -> None:
        raise AssertionError("prepare never deletes points")

    async def delete_raw_points(self, profile: object, raw_ids: Sequence[str]) -> None:
        raise AssertionError("prepare never deletes points")

    async def count_points(self, profile: CollectionProfile) -> int:
        return len(self.collections.get(profile.collection_name, {}))

    async def list_points(
        self, profile: CollectionProfile
    ) -> tuple[tuple[StoredIndexPoint, ...], tuple[MalformedIndexPoint, ...]]:
        stored = self.collections.get(profile.collection_name, {})
        return (
            tuple(StoredIndexPoint(point_id=k, fingerprint=v) for k, v in stored.items()),
            (),
        )

    async def current_alias_target(self, alias_name: str) -> str | None:
        return self.aliases.get(alias_name)

    async def activate(self, profile: CollectionProfile) -> None:
        self.alias_mutations.append(f"activate:{profile.collection_name}")
        self.aliases[profile.alias_name] = profile.collection_name

    async def rollback(self, alias_name: str, previous_collection: str | None) -> None:
        self.alias_mutations.append(f"rollback:{previous_collection}")


class Operations:
    def __init__(self) -> None:
        self.rows: dict[UUID, dict[str, object]] = {}
        self.renewals = 0
        self.lose_lease_after: int | None = None

    async def begin(
        self,
        *,
        alias_name: str,
        operation: str,
        collection_name: str,
        owner_token: str,
        now: datetime,
        lease_duration: timedelta,
    ) -> UUID | None:
        if any(
            row["alias_name"] == alias_name and row["status"] is IndexOperationStatus.IN_PROGRESS
            for row in self.rows.values()
        ):
            return None
        operation_id = uuid4()
        self.rows[operation_id] = {
            "alias_name": alias_name,
            "operation": operation,
            "collection_name": collection_name,
            "status": IndexOperationStatus.IN_PROGRESS,
            "steps": [],
            "error_code": None,
        }
        return operation_id

    async def set_previous_collection(self, operation_id: UUID, *args: object, **kwargs: object):
        return None

    async def record_step(
        self,
        operation_id: UUID,
        owner_token: str,
        step: str,
        *,
        now: datetime,
        details: Mapping[str, object] | None = None,
    ) -> None:
        self.rows[operation_id]["steps"].append(step)  # type: ignore[union-attr]

    async def renew_lease(
        self, operation_id: UUID, owner_token: str, *, now: datetime, lease_duration: timedelta
    ) -> bool:
        self.renewals += 1
        if self.lose_lease_after is not None and self.renewals > self.lose_lease_after:
            return False
        return self.rows[operation_id]["status"] is IndexOperationStatus.IN_PROGRESS

    async def finish(
        self,
        operation_id: UUID,
        owner_token: str,
        status: IndexOperationStatus,
        *,
        now: datetime,
        error_code: str | None = None,
        error_details: Mapping[str, object] | None = None,
    ) -> bool:
        self.rows[operation_id]["status"] = status
        self.rows[operation_id]["error_code"] = error_code
        return True

    def only(self) -> dict[str, object]:
        [row] = self.rows.values()
        return row


class Source:
    def __init__(self, count: int, *, fail_at: int | None = None) -> None:
        self.count = count
        self.fail_at = fail_at

    async def iter_points(self, profile: object) -> AsyncIterator[IndexPoint]:
        for index in range(self.count):
            if self.fail_at is not None and index == self.fail_at:
                raise RuntimeError("embedding provider unavailable")
            yield _point(index)


class Smoke:
    def __init__(self, *, fail: bool = False, seconds: float = 0.0) -> None:
        self.fail = fail
        self.seconds = seconds
        self.calls = 0

    async def run(self, profile: object) -> None:
        self.calls += 1
        if self.seconds:
            await asyncio.sleep(self.seconds)
        if self.fail:
            raise RuntimeError("no points returned")


def _service(
    store: Store, operations: Operations, *, renew_every: float = 60.0
) -> IndexBuildService:
    clock = iter(datetime(2026, 10, 22, tzinfo=UTC) + timedelta(seconds=i) for i in range(10_000))
    return IndexBuildService(
        store,  # type: ignore[arg-type]
        operations,  # type: ignore[arg-type]
        lock_acquire_timeout=timedelta(seconds=2),
        lock_poll_interval_seconds=0.001,
        lease_renew_interval_seconds=renew_every,
        clock=lambda: next(clock),
    )


async def test_prepare_builds_and_verifies_without_any_alias_cutover() -> None:
    store, operations = Store(), Operations()
    report = await _service(store, operations).prepare(PROFILE, Source(3), Smoke())

    assert report.state is IndexBuildState.READY
    assert report.operation_status is IndexOperationStatus.SUCCEEDED
    assert report.validation.expected_count == report.validation.actual_count == 3
    assert store.alias_mutations == []
    assert store.aliases[PROFILE.alias_name] == ACTIVE_COLLECTION
    assert report.previous_collection == ACTIVE_COLLECTION
    row = operations.only()
    assert row["operation"] == "prepare"
    assert row["steps"] == [
        "created_shadow",
        "streamed_build",
        "validated",
        "smoke_passed",
        "ready_for_activation",
    ]


async def test_prepare_refuses_an_existing_collection_and_never_deletes_it() -> None:
    # The active collection, or any earlier build: compensation would delete it.
    store = Store(existing={PROFILE.collection_name})
    operations = Operations()
    with pytest.raises(IndexBuildError, match="already exists"):
        await _service(store, operations).prepare(PROFILE, Source(3), Smoke())

    assert store.deleted == []
    assert PROFILE.collection_name in store.collections
    row = operations.only()
    assert row["status"] is IndexOperationStatus.REJECTED
    assert row["error_code"] == "target_collection_exists"


async def test_source_failure_deletes_only_the_new_shadow() -> None:
    store, operations = Store(), Operations()
    with pytest.raises(IndexBuildError):
        await _service(store, operations).prepare(PROFILE, Source(10, fail_at=4), Smoke())

    assert store.deleted == [PROFILE.collection_name]
    assert store.alias_mutations == []
    assert operations.only()["status"] is IndexOperationStatus.FAILED_COMPENSATED


async def test_write_failure_mid_build_is_compensated() -> None:
    store, operations = Store(), Operations()
    store.fail_upsert_after = 1
    with pytest.raises(IndexBuildError):
        await _service(store, operations).prepare(PROFILE, Source(INDEX_BATCH_SIZE * 3), Smoke())
    assert store.deleted == [PROFILE.collection_name]
    assert operations.only()["status"] is IndexOperationStatus.FAILED_COMPENSATED


async def test_smoke_failure_is_compensated_before_ready() -> None:
    store, operations = Store(), Operations()
    with pytest.raises(IndexBuildError, match="golden smoke"):
        await _service(store, operations).prepare(PROFILE, Source(3), Smoke(fail=True))
    assert store.deleted == [PROFILE.collection_name]
    assert "ready_for_activation" not in operations.only()["steps"]  # type: ignore[operator]


async def test_the_lock_lease_is_renewed_for_every_batch() -> None:
    store, operations = Store(), Operations()
    await _service(store, operations).prepare(PROFILE, Source(INDEX_BATCH_SIZE * 3), Smoke())
    assert operations.renewals >= 3


async def test_a_lost_lease_stops_the_build_and_touches_nothing_else() -> None:
    # Another operation reclaimed the alias after this lease expired: writing
    # on, deleting or forcing an alias would all act under its lock.
    store, operations = Store(), Operations()
    operations.lose_lease_after = 1
    with pytest.raises(IndexBuildError, match="lease"):
        await _service(store, operations).prepare(PROFILE, Source(INDEX_BATCH_SIZE * 4), Smoke())
    assert store.deleted == []
    assert store.alias_mutations == []
    assert store.upserts <= 2


async def test_a_concurrent_operation_on_the_alias_is_refused() -> None:
    store, operations = Store(), Operations()
    await operations.begin(
        alias_name=PROFILE.alias_name,
        operation="build",
        collection_name="rag_dense_hybrid_v3",
        owner_token="other",
        now=datetime.now(UTC),
        lease_duration=timedelta(seconds=60),
    )
    with pytest.raises(IndexLockTimeoutError):
        await _service(store, operations).prepare(PROFILE, Source(3), Smoke())
    assert PROFILE.collection_name not in store.collections


async def test_a_heartbeat_keeps_the_lease_through_a_phase_longer_than_the_lease() -> None:
    store, operations = Store(), Operations()
    await _service(store, operations, renew_every=0.01).prepare(
        PROFILE, Source(1), Smoke(seconds=0.2)
    )
    # Boundary renewals alone are 5 (one per recorded step, plus one batch);
    # the slow smoke phase must have been renewed by the heartbeat as well.
    assert operations.renewals >= 10


async def test_losing_a_creation_race_never_writes_or_deletes_the_other_collection() -> None:
    store, operations = Store(), Operations()
    store.created_by_someone_else = PROFILE.collection_name
    with pytest.raises(IndexTargetExistsError):
        await _service(store, operations).prepare(PROFILE, Source(3), Smoke())
    assert store.deleted == []
    assert store.upserts == 0
    row = operations.only()
    assert row["status"] is IndexOperationStatus.REJECTED
    assert row["error_code"] == "target_collection_exists"


async def test_an_unanswered_existence_check_creates_and_deletes_nothing() -> None:
    store, operations = Store(), Operations()
    store.exists_error = RuntimeError("qdrant unavailable")
    with pytest.raises(IndexBuildError, match="could not determine"):
        await _service(store, operations).prepare(PROFILE, Source(3), Smoke())
    assert PROFILE.collection_name not in store.collections
    assert store.deleted == []
    assert operations.only()["error_code"] == "existence_check_failed"


async def test_build_never_forces_the_alias_back_after_losing_its_lease() -> None:
    # The existing activating build: once the lease is gone the alias belongs to
    # whoever reclaimed it, so compensation must not roll it back.
    store, operations = Store(), Operations()
    store.aliases.pop(PROFILE.alias_name)
    operations.lose_lease_after = 5  # created, batch, streamed, validated, smoke
    with pytest.raises(IndexBuildError, match="lease"):
        await _service(store, operations).build(PROFILE, Source(1), Smoke())
    assert store.alias_mutations == [f"activate:{PROFILE.collection_name}"]
    assert store.deleted == []
