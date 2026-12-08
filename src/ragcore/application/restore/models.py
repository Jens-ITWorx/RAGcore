"""Typed values for the empty-environment restore gate.

Every failure type below is deliberately specific (not one generic
``RestoreError``) so a caller can report *which* of ``runbooks/RESTORE.md``'s
steps failed without inspecting a message string -- matching this task's
"failure is actionable" acceptance criterion.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from uuid import UUID


class RestoreError(RuntimeError):
    """Base error for the restore gate; never leaks secret material."""


class RestoreVerificationError(RestoreError):
    """The selected backup's manifest or an artifact checksum did not verify."""


class ReconciliationMismatchError(RestoreError):
    """A restored Qdrant collection's point set does not match the source."""


class GoldenQueryFailedError(RestoreError):
    """A known query did not reproduce its expected chunk, or its citation
    excerpt checksum changed, after restore."""


class SecurityDenialCheckFailedError(RestoreError):
    """A space the test principal has no grant for was not denied after restore."""


@dataclass(frozen=True, slots=True)
class GoldenQueryProbe:
    """A known point to re-verify after restore, and the vector that should
    retrieve it from the collection it was indexed into."""

    collection_alias: str
    point_id: UUID
    query_vector: Sequence[float]
    expected_excerpt_checksum: str


@dataclass(frozen=True, slots=True)
class SecurityDenialProbe:
    """Which principal/workspace/spaces to resolve authorization against."""

    principal_id: UUID
    workspace_id: UUID
    granted_space_id: UUID
    denied_space_id: UUID


@dataclass(frozen=True, slots=True)
class ReconciliationResult:
    """Per-collection point-id diff between the live source and the restore."""

    collection_alias: str
    missing_point_ids: frozenset[UUID]
    orphan_point_ids: frozenset[UUID]

    @property
    def matches(self) -> bool:
        return not self.missing_point_ids and not self.orphan_point_ids


@dataclass(frozen=True, slots=True)
class GoldenQueryResult:
    """One known chunk retrieved from the restored collection and re-verified."""

    collection_alias: str
    expected_chunk_id: UUID
    returned_chunk_id: UUID | None
    citation_checksum_matches: bool

    @property
    def passed(self) -> bool:
        return self.returned_chunk_id == self.expected_chunk_id and self.citation_checksum_matches


@dataclass(frozen=True, slots=True)
class SecurityDenialResult:
    """Proof that a space without a grant stays out of the resolved scope."""

    granted_space_id: UUID
    denied_space_id: UUID
    effective_space_ids: frozenset[UUID]

    @property
    def passed(self) -> bool:
        return (
            self.granted_space_id in self.effective_space_ids
            and self.denied_space_id not in self.effective_space_ids
        )


@dataclass(frozen=True, slots=True)
class RestoreReport:
    """The full, actionable outcome of one restore-gate run."""

    backup_id: str
    schema_revision: str
    postgres_row_counts: dict[str, int]
    blob_artifacts_verified: bool = False
    parsed_artifacts_verified: bool = False
    reconciliation: tuple[ReconciliationResult, ...] = field(default_factory=tuple)
    golden_queries: tuple[GoldenQueryResult, ...] = field(default_factory=tuple)
    security_denial: SecurityDenialResult | None = None

    @property
    def passed(self) -> bool:
        return (
            self.blob_artifacts_verified
            and self.parsed_artifacts_verified
            and all(result.matches for result in self.reconciliation)
            and all(result.passed for result in self.golden_queries)
            and self.security_denial is not None
            and self.security_denial.passed
        )


__all__ = [
    "GoldenQueryFailedError",
    "GoldenQueryProbe",
    "GoldenQueryResult",
    "ReconciliationMismatchError",
    "ReconciliationResult",
    "RestoreError",
    "RestoreReport",
    "RestoreVerificationError",
    "SecurityDenialCheckFailedError",
    "SecurityDenialProbe",
    "SecurityDenialResult",
]
