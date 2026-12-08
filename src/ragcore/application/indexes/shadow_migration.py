"""Isolated, resumable embedding migration without production alias mutation."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, fields, replace
from datetime import UTC, datetime
from enum import StrEnum
from time import monotonic
from typing import Protocol
from uuid import UUID

from .models import (
    INDEX_BATCH_SIZE,
    CollectionProfileLike,
    IndexBuildError,
    IndexPointLike,
    StoredIndexPoint,
    index_point_fingerprint,
)
from .ports import AuthoritativeIndexSource, DerivedIndexStore


class ShadowMigrationStatus(StrEnum):
    PLANNED = "planned"
    PREFLIGHT = "preflight"
    BACKFILLING = "backfilling"
    VALIDATING = "validating"
    READY_FOR_EVALUATION = "ready_for_evaluation"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class ShadowPreflight:
    production_healthy: bool
    source_available: bool
    modelforge_healthy: bool
    credential_valid: bool
    embedding_space_matches: bool
    dimension_matches: bool
    distance_metric_matches: bool
    qdrant_reachable: bool
    storage_sufficient: bool
    target_conflict_free: bool

    @property
    def passed(self) -> bool:
        return all(getattr(self, item.name) for item in fields(self))


@dataclass(frozen=True, slots=True)
class ShadowMigrationCheckpoint:
    migration_id: UUID
    source_index: str
    target_index: str
    source_embedding_space: str
    target_embedding_space_id: UUID
    corpus_revision: str
    total_chunks: int
    completed_chunks: int = 0
    failed_chunks: int = 0
    retried_chunks: int = 0
    status: ShadowMigrationStatus = ShadowMigrationStatus.PLANNED
    cancel_requested: bool = False
    failure_taxonomy: Mapping[str, int] = field(default_factory=dict)
    validation: Mapping[str, object] = field(default_factory=dict)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    duration_seconds: float = 0.0
    request_batches: int = 0


class ShadowCheckpointStore(Protocol):
    async def load(self, migration_id: UUID) -> ShadowMigrationCheckpoint | None: ...

    async def save(self, checkpoint: ShadowMigrationCheckpoint) -> None: ...


PreflightProbe = Callable[[], Awaitable[ShadowPreflight]]
RetryClassifier = Callable[[Exception], bool]


class ShadowEmbeddingMigrationService:
    """Build a validated collection and deliberately never mutate an alias."""

    def __init__(
        self,
        store: DerivedIndexStore,
        checkpoints: ShadowCheckpointStore,
        *,
        batch_size: int = INDEX_BATCH_SIZE,
        max_retries: int = 2,
        retryable: RetryClassifier | None = None,
    ) -> None:
        if not 1 <= batch_size <= INDEX_BATCH_SIZE or not 0 <= max_retries <= 5:
            raise ValueError("shadow migration bounds are invalid")
        self._store = store
        self._checkpoints = checkpoints
        self._batch_size = batch_size
        self._max_retries = max_retries
        self._retryable = retryable or (lambda _error: False)

    async def run(
        self,
        checkpoint: ShadowMigrationCheckpoint,
        profile: CollectionProfileLike,
        source: AuthoritativeIndexSource,
        preflight_probe: PreflightProbe,
    ) -> ShadowMigrationCheckpoint:
        persisted = await self._checkpoints.load(checkpoint.migration_id)
        state = persisted or checkpoint
        self._assert_identity(state, profile)
        if state.status is ShadowMigrationStatus.READY_FOR_EVALUATION:
            return state
        if state.status not in {
            ShadowMigrationStatus.PLANNED,
            ShadowMigrationStatus.PREFLIGHT,
            ShadowMigrationStatus.BACKFILLING,
            ShadowMigrationStatus.CANCELLED,
            ShadowMigrationStatus.FAILED,
        }:
            raise IndexBuildError("shadow migration cannot resume from its current state")
        started = monotonic()
        state = replace(
            state,
            status=ShadowMigrationStatus.PREFLIGHT,
            cancel_requested=False,
            started_at=state.started_at or datetime.now(UTC),
            finished_at=None,
        )
        await self._checkpoints.save(state)
        preflight = await preflight_probe()
        if not preflight.passed:
            state = replace(
                state,
                status=ShadowMigrationStatus.FAILED,
                failure_taxonomy={"preflight_failed": 1},
                finished_at=datetime.now(UTC),
            )
            await self._checkpoints.save(state)
            raise IndexBuildError("shadow migration preflight failed")

        alias_before = await self._store.current_alias_target(profile.alias_name)
        await self._store.create_shadow(profile)
        stored, malformed = await self._store.list_points(profile)
        if malformed:
            raise IndexBuildError("shadow collection contains malformed points")
        existing = {item.point_id: item.fingerprint for item in stored}
        expected: dict[UUID, StoredIndexPoint] = {}
        batch: list[IndexPointLike] = []
        state = replace(state, status=ShadowMigrationStatus.BACKFILLING)
        await self._checkpoints.save(state)
        try:
            async for point in source.iter_points(profile):
                fingerprint = index_point_fingerprint(point)
                if point.point_id in expected:
                    raise IndexBuildError("authoritative source returned a duplicate chunk")
                expected[point.point_id] = StoredIndexPoint(point.point_id, fingerprint)
                stored_fingerprint = existing.get(point.point_id)
                if stored_fingerprint is not None:
                    if stored_fingerprint != fingerprint:
                        raise IndexBuildError("existing shadow chunk failed integrity validation")
                    continue
                batch.append(point)
                if len(batch) >= self._batch_size:
                    state = await self._flush(state, profile, tuple(batch))
                    batch.clear()
                    if state.cancel_requested:
                        return await self._cancel(state, started)
            if batch:
                state = await self._flush(state, profile, tuple(batch))
            if state.cancel_requested:
                return await self._cancel(state, started)
            if len(expected) != state.total_chunks:
                raise IndexBuildError("authoritative corpus count differs from pinned migration")
            state = replace(state, status=ShadowMigrationStatus.VALIDATING)
            await self._checkpoints.save(state)
            actual, malformed = await self._store.list_points(profile)
            actual_map = {item.point_id: item.fingerprint for item in actual}
            missing = sorted(set(expected) - set(actual_map), key=str)
            duplicates = len(actual) - len(actual_map)
            mismatched = sorted(
                (
                    point_id
                    for point_id, item in expected.items()
                    if actual_map.get(point_id) not in {None, item.fingerprint}
                ),
                key=str,
            )
            alias_after = await self._store.current_alias_target(profile.alias_name)
            passed = (
                not malformed
                and not missing
                and not mismatched
                and duplicates == 0
                and len(actual) == state.total_chunks
                and alias_after == alias_before
            )
            validation = {
                "passed": passed,
                "expected_count": state.total_chunks,
                "actual_count": len(actual),
                "missing_chunk_ids": [str(item) for item in missing],
                "duplicate_count": duplicates,
                "mismatched_chunk_ids": [str(item) for item in mismatched],
                "malformed_count": len(malformed),
                "source_alias_unchanged": alias_after == alias_before,
                "embedding_space_id": str(getattr(profile, "embedding_space_id", None)),
            }
            if not passed:
                raise IndexBuildError("shadow migration validation failed")
            state = replace(
                state,
                status=ShadowMigrationStatus.READY_FOR_EVALUATION,
                completed_chunks=state.total_chunks,
                validation=validation,
                duration_seconds=state.duration_seconds + monotonic() - started,
                finished_at=datetime.now(UTC),
            )
            await self._checkpoints.save(state)
            return state
        except IndexBuildError:
            failed = replace(
                state,
                status=ShadowMigrationStatus.FAILED,
                duration_seconds=state.duration_seconds + monotonic() - started,
                finished_at=datetime.now(UTC),
            )
            await self._checkpoints.save(failed)
            raise

    async def request_cancel(self, migration_id: UUID) -> ShadowMigrationCheckpoint:
        state = await self._checkpoints.load(migration_id)
        if state is None:
            raise KeyError("shadow migration does not exist")
        state = replace(state, cancel_requested=True)
        await self._checkpoints.save(state)
        return await self._checkpoints.load(state.migration_id) or state

    async def _flush(
        self,
        state: ShadowMigrationCheckpoint,
        profile: CollectionProfileLike,
        batch: tuple[IndexPointLike, ...],
    ) -> ShadowMigrationCheckpoint:
        retries = 0
        while True:
            try:
                await self._store.upsert_points(profile, batch)
                break
            except Exception as error:
                if retries >= self._max_retries or not self._retryable(error):
                    taxonomy = dict(state.failure_taxonomy)
                    taxonomy[type(error).__name__] = taxonomy.get(type(error).__name__, 0) + len(
                        batch
                    )
                    state = replace(
                        state,
                        failed_chunks=state.failed_chunks + len(batch),
                        failure_taxonomy=taxonomy,
                    )
                    await self._checkpoints.save(state)
                    raise IndexBuildError("shadow batch write failed") from error
                retries += 1
                await asyncio.sleep(min(2 ** (retries - 1), 8))
        latest = await self._checkpoints.load(state.migration_id)
        cancel_requested = latest.cancel_requested if latest else state.cancel_requested
        state = replace(
            state,
            completed_chunks=state.completed_chunks + len(batch),
            retried_chunks=state.retried_chunks + retries * len(batch),
            request_batches=state.request_batches + 1,
            cancel_requested=cancel_requested,
        )
        await self._checkpoints.save(state)
        return await self._checkpoints.load(state.migration_id) or state

    async def _cancel(
        self, state: ShadowMigrationCheckpoint, started: float
    ) -> ShadowMigrationCheckpoint:
        state = replace(
            state,
            status=ShadowMigrationStatus.CANCELLED,
            duration_seconds=state.duration_seconds + monotonic() - started,
            finished_at=datetime.now(UTC),
        )
        await self._checkpoints.save(state)
        return state

    @staticmethod
    def _assert_identity(state: ShadowMigrationCheckpoint, profile: CollectionProfileLike) -> None:
        if state.target_index != profile.collection_name:
            raise IndexBuildError("migration target collection identity mismatch")
        if getattr(profile, "embedding_space_id", None) != state.target_embedding_space_id:
            raise IndexBuildError("migration target embedding-space identity mismatch")


__all__ = [
    "ShadowCheckpointStore",
    "ShadowEmbeddingMigrationService",
    "ShadowMigrationCheckpoint",
    "ShadowMigrationStatus",
    "ShadowPreflight",
]
