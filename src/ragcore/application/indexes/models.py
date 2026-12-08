"""Typed contracts for derived-index builds and reconciliation."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Protocol
from uuid import UUID

MAX_INDEX_POINTS = 250_000
HASH_SAMPLE_SIZE = 32
INDEX_BATCH_SIZE = 256

# A point's fingerprint fields (index_fingerprint, index_payload_wire_fingerprint,
# index_vector_wire_fingerprint) are attached to the payload after the caller-visible
# byte estimate would otherwise be computed; account for their JSON-encoded size
# (64 hex characters plus key/quote overhead) so batch quoting cannot be bypassed by
# omitting them.
_FINGERPRINT_FIELD_OVERHEAD = 3 * 96
MAX_BUILD_BYTES = 512 * 1024 * 1024

LOCK_LEASE_DURATION = timedelta(seconds=60)
LOCK_ACQUIRE_TIMEOUT = timedelta(seconds=30)
LOCK_POLL_INTERVAL_SECONDS = 0.2


class CollectionProfileLike(Protocol):
    """Application-facing collection identity; infrastructure provides it."""

    @property
    def collection_name(self) -> str: ...

    @property
    def alias_name(self) -> str: ...

    @property
    def version(self) -> str: ...

    @property
    def model_digest(self) -> str: ...


class IndexPayloadLike(Protocol):
    @property
    def workspace_id(self) -> UUID: ...

    @property
    def space_id(self) -> UUID: ...

    @property
    def document_id(self) -> UUID: ...

    @property
    def document_version_id(self) -> UUID: ...

    @property
    def chunk_id(self) -> UUID: ...

    @property
    def status(self) -> str: ...

    @property
    def chunk_profile_version(self) -> str: ...

    @property
    def embedding_model_digest(self) -> str: ...

    @property
    def embedding_space_id(self) -> UUID | None: ...

    def as_dict(self) -> Mapping[str, object]: ...


class IndexPointLike(Protocol):
    @property
    def point_id(self) -> UUID: ...

    @property
    def dense_vector(self) -> Sequence[float]: ...

    @property
    def sparse_indices(self) -> Sequence[int]: ...

    @property
    def sparse_values(self) -> Sequence[float]: ...

    @property
    def payload(self) -> IndexPayloadLike: ...


class IndexBuildState(StrEnum):
    CREATED = "created"
    BUILDING = "building"
    VALIDATING = "validating"
    READY = "ready"
    ACTIVE = "active"
    RETIRED = "retired"
    FAILED = "failed"


class IndexBuildError(RuntimeError):
    """Raised when a derived-index build cannot safely become active."""


class IndexLockTimeoutError(IndexBuildError):
    """Raised when a distributed alias lock cannot be acquired within the bound."""


class IndexLeaseLostError(IndexBuildError):
    """Raised when an operation no longer holds its alias lock lease.

    Another process may already have reclaimed the alias (an expired lease is
    turned into ``needs_repair`` and the lock re-granted), so writing on would
    race it; the operation must stop and compensate its own work.
    """


class IndexTargetExistsError(IndexBuildError):
    """The collection a fresh build must create already exists; never reuse it."""


class IndexRepairError(IndexBuildError):
    """Raised when compensation could not fully restore a known-good state."""


class IndexOperationStatus(StrEnum):
    """Terminal and in-flight outcomes recorded for one locked alias operation."""

    IN_PROGRESS = "in_progress"
    SUCCEEDED = "succeeded"
    REJECTED = "rejected"
    FAILED_COMPENSATED = "failed_compensated"
    FAILED_COMPENSATION_INCOMPLETE = "failed_compensation_incomplete"
    NEEDS_REPAIR = "needs_repair"


@dataclass(frozen=True, slots=True)
class StoredIndexPoint:
    point_id: UUID
    fingerprint: str


@dataclass(frozen=True, slots=True)
class IndexValidationReport:
    expected_count: int
    actual_count: int
    expected_hash: str
    actual_hash: str
    expected_sample_hash: str
    actual_sample_hash: str
    golden_smoke_passed: bool

    @property
    def passed(self) -> bool:
        return (
            self.expected_count == self.actual_count
            and self.expected_hash == self.actual_hash
            and self.expected_sample_hash == self.actual_sample_hash
            and self.golden_smoke_passed
        )


@dataclass(frozen=True, slots=True)
class IndexBuildReport:
    profile: CollectionProfileLike
    state: IndexBuildState
    previous_collection: str | None
    validation: IndexValidationReport
    operation_id: UUID
    operation_status: IndexOperationStatus


@dataclass(frozen=True, slots=True)
class IndexOperationStep:
    """One saga step as recorded in the operation log (details are redacted)."""

    step: str
    at: datetime
    details: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class IndexOperationRecord:
    """A read-only view of one locked alias operation, for operators."""

    id: UUID
    alias_name: str
    operation: str
    collection_name: str
    status: IndexOperationStatus
    previous_collection: str | None
    steps: tuple[IndexOperationStep, ...]
    started_at: datetime
    finished_at: datetime | None
    error_code: str | None


@dataclass(frozen=True, slots=True)
class MalformedIndexPoint:
    """A stored point that failed integrity/shape checks during a scroll listing."""

    point_id: UUID | None
    raw_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class ReconciliationReport:
    profile: CollectionProfileLike
    missing_point_ids: tuple[UUID, ...]
    orphan_point_ids: tuple[UUID, ...]
    changed_point_ids: tuple[UUID, ...]
    repaired_point_ids: tuple[UUID, ...]
    operation_id: UUID
    operation_status: IndexOperationStatus
    repairable_malformed_point_ids: tuple[UUID, ...] = ()
    quarantined_raw_ids: tuple[str, ...] = field(default_factory=tuple)

    @property
    def repaired_count(self) -> int:
        return (
            len(self.repaired_point_ids)
            + len(self.orphan_point_ids)
            + len(self.repairable_malformed_point_ids)
            + len(self.quarantined_raw_ids)
        )


def fingerprint_values(
    *,
    point_id: UUID,
    dense_vector: Sequence[float],
    sparse_indices: Sequence[int],
    sparse_values: Sequence[float],
    payload: Mapping[str, object],
) -> str:
    canonical = json.dumps(
        {
            "point_id": str(point_id),
            "dense_vector": list(dense_vector),
            "sparse_indices": list(sparse_indices),
            "sparse_values": list(sparse_values),
            "payload": dict(payload),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def wire_fingerprint_values(
    *,
    point_id: UUID,
    dense_vector: Sequence[float],
    sparse_indices: Sequence[int],
    sparse_values: Sequence[float],
    payload: Mapping[str, object],
) -> str:
    values = tuple(float(value) for value in dense_vector)
    norm = math.sqrt(sum(value * value for value in values))
    if norm and abs(norm - 1.0) > 1e-5:
        values = tuple(value / norm for value in values)
    normalized = tuple(struct.unpack("<f", struct.pack("<f", value))[0] for value in values)
    return fingerprint_values(
        point_id=point_id,
        dense_vector=normalized,
        sparse_indices=sparse_indices,
        sparse_values=sparse_values,
        payload=payload,
    )


def index_point_fingerprint(point: IndexPointLike) -> str:
    return fingerprint_values(
        point_id=point.point_id,
        dense_vector=point.dense_vector,
        sparse_indices=point.sparse_indices,
        sparse_values=point.sparse_values,
        payload=point.payload.as_dict(),
    )


def point_wire_bytes(point: IndexPointLike) -> int:
    """Conservative upper-bound estimate of one point's serialized Qdrant wire size.

    Covers every payload field via real UTF-8 JSON serialization (not just text and
    excerpt), the dense and sparse vector arrays, and the three fingerprint fields
    the adapter attaches after upsert so quota checks cannot be bypassed by omitting
    them from the estimate.
    """

    payload_bytes = len(
        json.dumps(
            dict(point.payload.as_dict()),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
    )
    vector_bytes = len(point.dense_vector) * 8
    sparse_bytes = (len(point.sparse_indices) + len(point.sparse_values)) * 8
    return payload_bytes + vector_bytes + sparse_bytes + _FINGERPRINT_FIELD_OVERHEAD


def digest_fingerprints(points: Sequence[StoredIndexPoint]) -> str:
    canonical = "|".join(
        f"{point.point_id}:{point.fingerprint}"
        for point in sorted(points, key=lambda item: str(item.point_id))
    )
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def sample_digest(points: Sequence[StoredIndexPoint]) -> str:
    return digest_fingerprints(
        sorted(points, key=lambda item: str(item.point_id))[:HASH_SAMPLE_SIZE]
    )


__all__ = [
    "HASH_SAMPLE_SIZE",
    "INDEX_BATCH_SIZE",
    "LOCK_ACQUIRE_TIMEOUT",
    "LOCK_LEASE_DURATION",
    "LOCK_POLL_INTERVAL_SECONDS",
    "MAX_BUILD_BYTES",
    "MAX_INDEX_POINTS",
    "CollectionProfileLike",
    "IndexBuildError",
    "IndexBuildReport",
    "IndexBuildState",
    "IndexLeaseLostError",
    "IndexLockTimeoutError",
    "IndexOperationRecord",
    "IndexOperationStatus",
    "IndexOperationStep",
    "IndexPointLike",
    "IndexRepairError",
    "IndexTargetExistsError",
    "IndexValidationReport",
    "MalformedIndexPoint",
    "ReconciliationReport",
    "StoredIndexPoint",
    "digest_fingerprints",
    "fingerprint_values",
    "index_point_fingerprint",
    "point_wire_bytes",
    "sample_digest",
    "wire_fingerprint_values",
]
