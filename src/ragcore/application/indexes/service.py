"""Application orchestration for safe shadow builds and repair."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from .models import (
    INDEX_BATCH_SIZE,
    LOCK_ACQUIRE_TIMEOUT,
    LOCK_LEASE_DURATION,
    LOCK_POLL_INTERVAL_SECONDS,
    MAX_BUILD_BYTES,
    MAX_INDEX_POINTS,
    CollectionProfileLike,
    IndexBuildError,
    IndexBuildReport,
    IndexBuildState,
    IndexLeaseLostError,
    IndexLockTimeoutError,
    IndexOperationStatus,
    IndexPointLike,
    IndexRepairError,
    IndexTargetExistsError,
    IndexValidationReport,
    ReconciliationReport,
    StoredIndexPoint,
    digest_fingerprints,
    index_point_fingerprint,
    point_wire_bytes,
    sample_digest,
)
from .ports import (
    AuthoritativeIndexSource,
    DerivedIndexStore,
    GoldenSmokeRunner,
    IndexOperationStore,
)

logger = logging.getLogger(__name__)


def utc_now() -> datetime:
    return datetime.now(UTC)


class IndexBuildService:
    """Build, validate, activate and repair one immutable Qdrant collection.

    Every alias-mutating operation (build, rollback, reconcile) is serialized by a
    PostgreSQL-backed lease lock scoped to the target alias (see
    ``IndexOperationStore``), so concurrent app/worker processes or replicas cannot
    race the same alias promotion. The same lock row doubles as a saga log: each
    meaningful step is recorded, and any failure triggers compensation (deleting an
    unactivated shadow, or force-restoring and verifying the alias) before the lock
    is released with a terminal status that distinguishes a clean failure from one
    that needs manual repair.
    """

    def __init__(
        self,
        store: DerivedIndexStore,
        operations: IndexOperationStore,
        *,
        lock_lease_duration: timedelta = LOCK_LEASE_DURATION,
        lock_acquire_timeout: timedelta = LOCK_ACQUIRE_TIMEOUT,
        lock_poll_interval_seconds: float = LOCK_POLL_INTERVAL_SECONDS,
        lease_renew_interval_seconds: float | None = None,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        if lock_lease_duration <= timedelta(0) or lock_acquire_timeout <= timedelta(0):
            raise ValueError("lock durations must be positive")
        if lock_poll_interval_seconds <= 0:
            raise ValueError("lock_poll_interval_seconds must be positive")
        # A third of the lease: two missed beats still leave the lease alive.
        renew_interval = (
            lock_lease_duration.total_seconds() / 3
            if lease_renew_interval_seconds is None
            else lease_renew_interval_seconds
        )
        if renew_interval <= 0:
            raise ValueError("lease_renew_interval_seconds must be positive")
        self._lease_renew_interval_seconds = renew_interval
        self._store = store
        self._operations = operations
        self._lock_lease_duration = lock_lease_duration
        self._lock_acquire_timeout = lock_acquire_timeout
        self._lock_poll_interval_seconds = lock_poll_interval_seconds
        self._clock = clock

    async def build(
        self,
        profile: CollectionProfileLike,
        source: AuthoritativeIndexSource,
        smoke: GoldenSmokeRunner,
    ) -> IndexBuildReport:
        operation_id, owner = await self._acquire(
            profile.alias_name, "build", profile.collection_name
        )
        previous = await self._store.current_alias_target(profile.alias_name)
        await self._operations.set_previous_collection(
            operation_id, owner, previous, now=self._clock()
        )
        if previous == profile.collection_name:
            await self._finish(
                operation_id, owner, IndexOperationStatus.REJECTED, error_code="already_active"
            )
            raise IndexBuildError("shadow profile is already active")

        activated = False
        try:
            async with self._lease_heartbeat(operation_id, owner):
                validation = await self._build_verified_shadow(
                    profile, source, smoke, operation_id, owner, create_new=False
                )

            # Set before the call, not after: if activate() raises for any reason
            # (including its own read-after-write verification), the low-level
            # alias mutation may already have landed, so compensation must assume
            # the dangerous case and force-restore the alias rather than merely
            # deleting the shadow collection.
            activated = True
            await self._store.activate(profile)
            await self._record(
                operation_id, owner, "activated", details={"previous_collection": previous}
            )

            await self._finish(operation_id, owner, IndexOperationStatus.SUCCEEDED)
            return IndexBuildReport(
                profile=profile,
                state=IndexBuildState.ACTIVE,
                previous_collection=previous,
                validation=validation,
                operation_id=operation_id,
                operation_status=IndexOperationStatus.SUCCEEDED,
            )
        except IndexBuildError as error:
            await self._compensate_build_failure(
                profile, previous, activated, operation_id, owner, error
            )
            raise
        except Exception as error:
            wrapped = IndexBuildError("index build failed")
            await self._compensate_build_failure(
                profile, previous, activated, operation_id, owner, wrapped
            )
            raise wrapped from error

    async def prepare(
        self,
        profile: CollectionProfileLike,
        source: AuthoritativeIndexSource,
        smoke: GoldenSmokeRunner,
        *,
        provenance: Mapping[str, object] | None = None,
    ) -> IndexBuildReport:
        """Build and verify a brand-new shadow collection; never touch an alias.

        The operator-started rebuild path: search keeps reading the collection
        the durable embedding selection pins while this runs, and cutover is a
        separate, explicitly approved step. The target must not exist yet --
        compensation deletes the shadow it built, so reusing an existing
        collection (the selected one, or an earlier build) could destroy it.
        ``provenance`` is recorded on the first saga step so the operation log
        says exactly which profile, request and job produced the collection.
        """

        operation_id, owner = await self._acquire(
            profile.alias_name, "prepare", profile.collection_name
        )
        previous = await self._store.current_alias_target(profile.alias_name)
        await self._operations.set_previous_collection(
            operation_id, owner, previous, now=self._clock()
        )
        try:
            exists = await self._store.collection_exists(profile)
        except Exception as error:
            # Nothing was created yet, so there is nothing to compensate.
            await self._finish(
                operation_id,
                owner,
                IndexOperationStatus.FAILED_COMPENSATED,
                error_code="existence_check_failed",
                error_details={"error": str(error)},
            )
            raise IndexBuildError(
                "could not determine whether the target collection exists"
            ) from error
        if exists:
            await self._finish(
                operation_id,
                owner,
                IndexOperationStatus.REJECTED,
                error_code="target_collection_exists",
            )
            raise IndexBuildError(
                "target collection already exists; register a new profile version to rebuild"
            )

        try:
            async with self._lease_heartbeat(operation_id, owner):
                validation = await self._build_verified_shadow(
                    profile, source, smoke, operation_id, owner, provenance, create_new=True
                )
                await self._record(operation_id, owner, "ready_for_activation")
        except IndexTargetExistsError:
            # Lost a creation race: the collection is someone else's, so it
            # must neither be written nor deleted.
            await self._finish(
                operation_id,
                owner,
                IndexOperationStatus.REJECTED,
                error_code="target_collection_exists",
            )
            raise
        except IndexBuildError as error:
            await self._compensate_build_failure(
                profile, previous, False, operation_id, owner, error
            )
            raise
        except Exception as error:
            wrapped = IndexBuildError("index build failed")
            await self._compensate_build_failure(
                profile, previous, False, operation_id, owner, wrapped
            )
            raise wrapped from error
        await self._finish(operation_id, owner, IndexOperationStatus.SUCCEEDED)
        return IndexBuildReport(
            profile=profile,
            state=IndexBuildState.READY,
            previous_collection=previous,
            validation=validation,
            operation_id=operation_id,
            operation_status=IndexOperationStatus.SUCCEEDED,
        )

    async def rollback(self, report: IndexBuildReport) -> None:
        if report.state is not IndexBuildState.ACTIVE:
            raise IndexBuildError("only an active build can be rolled back")
        operation_id, owner = await self._acquire(
            report.profile.alias_name, "rollback", report.profile.collection_name
        )
        try:
            await self._store.rollback(report.profile.alias_name, report.previous_collection)
        except Exception as error:
            await self._finish(
                operation_id,
                owner,
                IndexOperationStatus.NEEDS_REPAIR,
                error_code="rollback_failed",
                error_details={"error": str(error)},
            )
            raise IndexRepairError(
                "rollback could not confirm the alias was restored; manual repair required"
            ) from error
        await self._record(
            operation_id,
            owner,
            "rolled_back",
            details={"previous_collection": report.previous_collection},
        )
        await self._finish(operation_id, owner, IndexOperationStatus.SUCCEEDED)

    async def reconcile(
        self,
        profile: CollectionProfileLike,
        source: AuthoritativeIndexSource,
    ) -> ReconciliationReport:
        operation_id, owner = await self._acquire(
            profile.alias_name, "reconcile", profile.collection_name
        )
        try:
            expected = await _collect_points(source, profile)
            actual_items, malformed_items = await self._store.list_points(profile)
            actual = {item.point_id: item for item in actual_items}
            expected_ids = set(expected)
            actual_ids = set(actual)

            repairable_malformed_ids: set[UUID] = set()
            quarantined_raw_ids: set[str] = set()
            for item in malformed_items:
                if item.point_id is not None and item.point_id in expected_ids:
                    repairable_malformed_ids.add(item.point_id)
                else:
                    quarantined_raw_ids.add(item.raw_id)

            missing = tuple(sorted(expected_ids - actual_ids, key=str))
            orphaned = tuple(sorted(actual_ids - expected_ids, key=str))
            changed = tuple(
                sorted(
                    (
                        point_id
                        for point_id in expected_ids & actual_ids
                        if actual[point_id].fingerprint
                        != index_point_fingerprint(expected[point_id])
                    ),
                    key=str,
                )
            )
            repairable_malformed = tuple(sorted(repairable_malformed_ids, key=str))
            repair_ids = tuple(
                sorted(set(missing) | set(changed) | repairable_malformed_ids, key=str)
            )

            await _upsert_in_batches(
                self._store, profile, tuple(expected[point_id] for point_id in repair_ids)
            )
            await _delete_in_batches(self._store, profile, orphaned)
            await _delete_raw_in_batches(self._store, profile, tuple(sorted(quarantined_raw_ids)))
            await self._record(
                operation_id,
                owner,
                "repaired",
                details={
                    "missing": len(missing),
                    "orphaned": len(orphaned),
                    "changed": len(changed),
                    "repairable_malformed": len(repairable_malformed),
                    "quarantined": len(quarantined_raw_ids),
                },
            )

            repaired_actual, repaired_malformed = await self._store.list_points(profile)
            if repaired_malformed:
                await self._finish(
                    operation_id,
                    owner,
                    IndexOperationStatus.NEEDS_REPAIR,
                    error_code="malformed_points_persist",
                )
                raise IndexRepairError(
                    "reconciliation left malformed points in place; manual repair required"
                )
            if not _matches_expected(expected, repaired_actual):
                await self._finish(
                    operation_id,
                    owner,
                    IndexOperationStatus.NEEDS_REPAIR,
                    error_code="did_not_converge",
                )
                raise IndexBuildError("index reconciliation did not converge")

            await self._finish(operation_id, owner, IndexOperationStatus.SUCCEEDED)
            return ReconciliationReport(
                profile=profile,
                missing_point_ids=missing,
                orphan_point_ids=orphaned,
                changed_point_ids=changed,
                repaired_point_ids=repair_ids,
                operation_id=operation_id,
                operation_status=IndexOperationStatus.SUCCEEDED,
                repairable_malformed_point_ids=repairable_malformed,
                quarantined_raw_ids=tuple(sorted(quarantined_raw_ids)),
            )
        except (IndexBuildError, IndexRepairError):
            raise
        except Exception as error:
            await self._finish(
                operation_id,
                owner,
                IndexOperationStatus.NEEDS_REPAIR,
                error_code="reconcile_failed",
                error_details={"error": str(error)},
            )
            raise IndexBuildError("index reconciliation failed") from error

    async def _build_verified_shadow(
        self,
        profile: CollectionProfileLike,
        source: AuthoritativeIndexSource,
        smoke: GoldenSmokeRunner,
        operation_id: UUID,
        owner: str,
        provenance: Mapping[str, object] | None = None,
        *,
        create_new: bool,
    ) -> IndexValidationReport:
        if create_new:
            await self._store.create_new_shadow(profile)
        else:
            await self._store.create_shadow(profile)
        await self._record(operation_id, owner, "created_shadow", details=provenance)

        async def renew() -> None:
            await self._renew(operation_id, owner)

        expected = await _stream_build(self._store, profile, source, before_batch=renew)
        await self._record(
            operation_id, owner, "streamed_build", details={"point_count": len(expected)}
        )

        actual, malformed = await self._store.list_points(profile)
        if malformed:
            raise IndexBuildError("shadow collection contains malformed points")
        validation = _validate_fingerprints(expected, actual)
        if not validation.passed:
            raise IndexBuildError("shadow collection validation failed")
        await self._record(operation_id, owner, "validated")

        try:
            await smoke.run(profile)
        except Exception as error:
            raise IndexBuildError("golden smoke validation failed") from error
        await self._record(operation_id, owner, "smoke_passed")
        return validation

    @contextlib.asynccontextmanager
    async def _lease_heartbeat(self, operation_id: UUID, owner: str) -> AsyncIterator[None]:
        """Keep the alias lease alive through phases longer than the lease.

        One embedding batch, the verification scroll or the smoke query can
        each outlast 60 s; without this the lease would lapse in the middle
        of a healthy build. A renewal error is retried on the next beat; a
        renewal the store refuses means the lease is gone, which the next
        phase boundary or batch detects (``_renew``) and stops on.
        """

        async def beat() -> None:
            while True:
                await asyncio.sleep(self._lease_renew_interval_seconds)
                try:
                    renewed = await self._operations.renew_lease(
                        operation_id,
                        owner,
                        now=self._clock(),
                        lease_duration=self._lock_lease_duration,
                    )
                except Exception:
                    logger.warning("index_lease_renewal_failed", exc_info=True)
                    continue
                if not renewed:
                    return

        task = asyncio.create_task(beat())
        try:
            yield
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _renew(self, operation_id: UUID, owner: str) -> None:
        renewed = await self._operations.renew_lease(
            operation_id, owner, now=self._clock(), lease_duration=self._lock_lease_duration
        )
        if not renewed:
            raise IndexLeaseLostError(
                "the alias lock lease was lost; another operation may own the alias"
            )

    async def _acquire(
        self, alias_name: str, operation: str, collection_name: str
    ) -> tuple[UUID, str]:
        owner_token = uuid4().hex
        deadline = self._clock() + self._lock_acquire_timeout
        while True:
            now = self._clock()
            operation_id = await self._operations.begin(
                alias_name=alias_name,
                operation=operation,
                collection_name=collection_name,
                owner_token=owner_token,
                now=now,
                lease_duration=self._lock_lease_duration,
            )
            if operation_id is not None:
                logger.info(
                    "index_alias_lock_acquired",
                    extra={"alias_name": alias_name, "operation": operation},
                )
                return operation_id, owner_token
            if now >= deadline:
                logger.warning(
                    "index_alias_lock_timeout",
                    extra={"alias_name": alias_name, "operation": operation},
                )
                raise IndexLockTimeoutError(
                    f"timed out acquiring the alias lock for {alias_name!r}"
                )
            await asyncio.sleep(self._lock_poll_interval_seconds)

    async def _record(
        self,
        operation_id: UUID,
        owner: str,
        step: str,
        *,
        details: Mapping[str, object] | None = None,
    ) -> None:
        # Every phase boundary proves the lock is still ours before claiming
        # progress; a long phase must not outlive the lease unnoticed.
        await self._renew(operation_id, owner)
        await self._operations.record_step(
            operation_id, owner, step, now=self._clock(), details=details
        )

    async def _finish(
        self,
        operation_id: UUID,
        owner: str,
        status: IndexOperationStatus,
        *,
        error_code: str | None = None,
        error_details: Mapping[str, object] | None = None,
    ) -> None:
        await self._operations.finish(
            operation_id,
            owner,
            status,
            now=self._clock(),
            error_code=error_code,
            error_details=error_details,
        )

    async def _compensate_build_failure(
        self,
        profile: CollectionProfileLike,
        previous: str | None,
        activated: bool,
        operation_id: UUID,
        owner: str,
        error: IndexBuildError,
    ) -> None:
        if isinstance(error, IndexLeaseLostError):
            # Another operation may hold the alias now: deleting or forcing
            # anything would act under its lock. The reclaimer already
            # marked this operation needs_repair; leave state for an operator.
            logger.error(
                "index_operation_lease_lost",
                extra={
                    "collection_name": profile.collection_name,
                    "alias_name": profile.alias_name,
                    "activated": activated,
                },
            )
            return
        if not activated:
            try:
                await self._store.delete_shadow(profile)
            except Exception:
                logger.exception(
                    "index_build_shadow_cleanup_failed",
                    extra={"collection_name": profile.collection_name},
                )
                await self._finish(
                    operation_id,
                    owner,
                    IndexOperationStatus.FAILED_COMPENSATION_INCOMPLETE,
                    error_code="shadow_cleanup_failed",
                    error_details={"error": str(error)},
                )
                return
            await self._finish(
                operation_id,
                owner,
                IndexOperationStatus.FAILED_COMPENSATED,
                error_code="build_failed",
                error_details={"error": str(error)},
            )
            return

        # Activation was attempted; the alias may already point at the new
        # collection. Force it back to the known-good previous collection and
        # verify before drawing any conclusion.
        try:
            await self._store.rollback(profile.alias_name, previous)
        except Exception as rollback_error:
            logger.exception(
                "index_build_activation_rollback_failed",
                extra={"alias_name": profile.alias_name},
            )
            await self._finish(
                operation_id,
                owner,
                IndexOperationStatus.NEEDS_REPAIR,
                error_code="activation_rollback_failed",
                error_details={"error": str(error)},
            )
            raise IndexRepairError(
                "activation failed and the alias could not be confirmed restored; "
                "manual repair required"
            ) from rollback_error

        try:
            await self._store.delete_shadow(profile)
        except Exception:
            logger.exception(
                "index_build_shadow_cleanup_after_rollback_failed",
                extra={"collection_name": profile.collection_name},
            )
            await self._finish(
                operation_id,
                owner,
                IndexOperationStatus.FAILED_COMPENSATION_INCOMPLETE,
                error_code="shadow_cleanup_failed",
                error_details={"error": str(error)},
            )
            return
        await self._finish(
            operation_id,
            owner,
            IndexOperationStatus.FAILED_COMPENSATED,
            error_code="activation_failed",
            error_details={"error": str(error)},
        )


async def _stream_build(
    store: DerivedIndexStore,
    profile: CollectionProfileLike,
    source: AuthoritativeIndexSource,
    *,
    before_batch: Callable[[], Awaitable[None]] | None = None,
) -> dict[UUID, StoredIndexPoint]:
    expected: dict[UUID, StoredIndexPoint] = {}
    batch: list[IndexPointLike] = []
    total_bytes = 0
    async for point in source.iter_points(profile):
        _validate_point(point, profile)
        if len(expected) >= MAX_INDEX_POINTS:
            raise IndexBuildError("authoritative point limit exceeded")
        if point.point_id in expected:
            raise IndexBuildError("authoritative source returned a duplicate point")
        total_bytes += point_wire_bytes(point)
        if total_bytes > MAX_BUILD_BYTES:
            raise IndexBuildError("authoritative build exceeds the total byte quota")
        expected[point.point_id] = StoredIndexPoint(
            point_id=point.point_id,
            fingerprint=index_point_fingerprint(point),
        )
        batch.append(point)
        if len(batch) == INDEX_BATCH_SIZE:
            if before_batch is not None:
                await before_batch()
            await store.upsert_points(profile, tuple(batch))
            batch.clear()
    if batch:
        if before_batch is not None:
            await before_batch()
        await store.upsert_points(profile, tuple(batch))
    return expected


async def _collect_points(
    source: AuthoritativeIndexSource,
    profile: CollectionProfileLike,
) -> Mapping[UUID, IndexPointLike]:
    points: dict[UUID, IndexPointLike] = {}
    total_bytes = 0
    async for point in source.iter_points(profile):
        _validate_point(point, profile)
        if len(points) >= MAX_INDEX_POINTS:
            raise IndexBuildError("authoritative point limit exceeded")
        if point.point_id in points:
            raise IndexBuildError("authoritative source returned a duplicate point")
        total_bytes += point_wire_bytes(point)
        if total_bytes > MAX_BUILD_BYTES:
            raise IndexBuildError("authoritative build exceeds the total byte quota")
        points[point.point_id] = point
    return points


def _validate_point(point: IndexPointLike, profile: CollectionProfileLike) -> None:
    payload = point.payload
    if payload.status != "published":
        raise IndexBuildError("authoritative source returned a non-published point")
    if payload.embedding_model_digest != getattr(profile, "model_digest", ""):
        raise IndexBuildError("authoritative point model digest mismatch")
    if payload.embedding_space_id != getattr(profile, "embedding_space_id", None):
        raise IndexBuildError("authoritative point embedding space mismatch")
    if payload.chunk_profile_version != getattr(profile, "version", ""):
        raise IndexBuildError("authoritative point chunk profile mismatch")
    if payload.chunk_id != point.point_id:
        raise IndexBuildError("authoritative point chunk identity mismatch")
    if payload.workspace_id.int == 0 or payload.space_id.int == 0:
        raise IndexBuildError("authoritative point scope identity is invalid")


async def _upsert_in_batches(
    store: DerivedIndexStore,
    profile: CollectionProfileLike,
    points: tuple[IndexPointLike, ...],
) -> None:
    for offset in range(0, len(points), INDEX_BATCH_SIZE):
        await store.upsert_points(profile, points[offset : offset + INDEX_BATCH_SIZE])


async def _delete_in_batches(
    store: DerivedIndexStore,
    profile: CollectionProfileLike,
    point_ids: tuple[UUID, ...],
) -> None:
    for offset in range(0, len(point_ids), INDEX_BATCH_SIZE):
        await store.delete_points(profile, point_ids[offset : offset + INDEX_BATCH_SIZE])


async def _delete_raw_in_batches(
    store: DerivedIndexStore,
    profile: CollectionProfileLike,
    raw_ids: tuple[str, ...],
) -> None:
    for offset in range(0, len(raw_ids), INDEX_BATCH_SIZE):
        await store.delete_raw_points(profile, raw_ids[offset : offset + INDEX_BATCH_SIZE])


def _validate_fingerprints(
    expected: Mapping[UUID, StoredIndexPoint],
    actual: tuple[StoredIndexPoint, ...],
) -> IndexValidationReport:
    expected_points = tuple(expected.values())
    return IndexValidationReport(
        expected_count=len(expected_points),
        actual_count=len(actual),
        expected_hash=digest_fingerprints(expected_points),
        actual_hash=digest_fingerprints(actual),
        expected_sample_hash=sample_digest(expected_points),
        actual_sample_hash=sample_digest(actual),
        golden_smoke_passed=True,
    )


def _matches_expected(
    expected: Mapping[UUID, IndexPointLike], actual: tuple[StoredIndexPoint, ...]
) -> bool:
    expected_points = {
        point_id: index_point_fingerprint(point) for point_id, point in expected.items()
    }
    actual_points = {point.point_id: point.fingerprint for point in actual}
    return expected_points == actual_points


__all__ = ["IndexBuildService"]
