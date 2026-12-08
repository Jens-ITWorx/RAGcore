"""Typed candidate-search values and explicit degraded backend states."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol
from uuid import UUID

from ragcore.retrieval.sparse import SparseVector

MAX_QUERY_DIMENSIONS = 16_384
MAX_CANDIDATES = 50


class CollectionProfileRef(Protocol):
    @property
    def alias_name(self) -> str: ...

    @property
    def dimensions(self) -> int: ...


class ScopeRef(Protocol):
    @property
    def workspace_id(self) -> UUID: ...

    @property
    def effective_space_ids(self) -> frozenset[UUID]: ...


class AuthorizedFilterPlan(Protocol):
    @property
    def scope(self) -> ScopeRef: ...

    @property
    def is_empty(self) -> bool: ...


class CandidateBackendKind(StrEnum):
    DENSE = "dense"
    SPARSE = "sparse"


class CandidateBackendState(StrEnum):
    AVAILABLE = "available"
    DEGRADED = "degraded"
    TIMEOUT = "timeout"


class CandidateBackendError(RuntimeError):
    """Expected backend failure that is safe to expose as degraded metadata."""

    def __init__(self, code: str) -> None:
        if not code or not code.replace("_", "").isalnum() or len(code) > 64:
            raise ValueError("backend error code must be a short safe identifier")
        self.code = code
        super().__init__(code)


@dataclass(frozen=True, slots=True)
class DenseQuery:
    """Finite dense query vector with a hard dimensionality bound."""

    values: tuple[float, ...]

    def __post_init__(self) -> None:
        values = tuple(self.values)
        if not 1 <= len(values) <= MAX_QUERY_DIMENSIONS:
            raise ValueError("dense query dimensions are outside the bounded range")
        if any(not math.isfinite(value) for value in values):
            raise ValueError("dense query must contain finite values")
        object.__setattr__(self, "values", values)


@dataclass(frozen=True, slots=True)
class CandidateProvenance:
    """Immutable identifiers copied from the indexed payload for citation safety."""

    workspace_id: UUID
    space_id: UUID
    document_id: UUID
    document_version_id: UUID
    chunk_id: UUID
    source_id: UUID
    parent_chunk_id: UUID | None
    status: str
    content_type: str
    language: str
    trust_level: str

    def __post_init__(self) -> None:
        for field_name in (
            "workspace_id",
            "space_id",
            "document_id",
            "document_version_id",
            "chunk_id",
            "source_id",
        ):
            if getattr(self, field_name).int == 0:
                raise ValueError(f"{field_name} must not be nil")
        if self.parent_chunk_id is not None and self.parent_chunk_id.int == 0:
            raise ValueError("parent_chunk_id must not be nil")
        if self.status != "published":
            raise ValueError("candidate provenance must be published")
        for value, field_name in (
            (self.content_type, "content_type"),
            (self.language, "language"),
            (self.trust_level, "trust_level"),
        ):
            if not value or len(value) > 128 or "\x00" in value:
                raise ValueError(f"{field_name} must be bounded and non-empty")


@dataclass(frozen=True, slots=True)
class Candidate:
    """One scored result with its immutable source provenance and rank."""

    point_id: UUID
    score: float
    rank: int
    backend: CandidateBackendKind
    provenance: CandidateProvenance

    def __post_init__(self) -> None:
        if self.point_id.int == 0:
            raise ValueError("candidate point_id must not be nil")
        if not math.isfinite(self.score):
            raise ValueError("candidate score must be finite")
        if self.rank < 1:
            raise ValueError("candidate rank must be positive")


@dataclass(frozen=True, slots=True)
class BackendSearchRequest:
    """Typed input passed to one dense or sparse backend."""

    backend: CandidateBackendKind
    profile: CollectionProfileRef
    query: DenseQuery | SparseVector
    filter_plan: AuthorizedFilterPlan
    limit: int
    timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        if not 1 <= self.limit <= MAX_CANDIDATES:
            raise ValueError("backend candidate limit is outside the V1 bound")
        if not math.isfinite(self.timeout_seconds) or not 0.01 <= self.timeout_seconds <= 300:
            raise ValueError("backend timeout is outside the bounded range")
        if self.backend is CandidateBackendKind.DENSE and not isinstance(self.query, DenseQuery):
            raise ValueError("dense backend requires a dense query")
        if (
            self.backend is CandidateBackendKind.DENSE
            and len(self.query.values) != self.profile.dimensions
        ):
            raise ValueError("dense query dimensions do not match the collection profile")
        if self.backend is CandidateBackendKind.SPARSE and not isinstance(self.query, SparseVector):
            raise ValueError("sparse backend requires a sparse query")


@dataclass(frozen=True, slots=True)
class BackendTiming:
    backend: CandidateBackendKind
    state: CandidateBackendState
    elapsed_ms: float
    candidate_count: int
    error_code: str | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.elapsed_ms) or self.elapsed_ms < 0:
            raise ValueError("backend elapsed_ms must be finite and non-negative")
        if self.candidate_count < 0:
            raise ValueError("candidate_count must not be negative")
        if self.state is CandidateBackendState.AVAILABLE and self.error_code is not None:
            raise ValueError("available backend must not have an error code")
        if self.state is not CandidateBackendState.AVAILABLE and not self.error_code:
            raise ValueError("degraded backend must have an error code")


@dataclass(frozen=True, slots=True)
class BackendResult:
    candidates: tuple[Candidate, ...]
    timing: BackendTiming


@dataclass(frozen=True, slots=True)
class CandidateSearchResult:
    dense: BackendResult
    sparse: BackendResult

    @property
    def degraded(self) -> bool:
        return any(
            result.timing.state is not CandidateBackendState.AVAILABLE
            for result in (self.dense, self.sparse)
        )


__all__ = [
    "MAX_CANDIDATES",
    "AuthorizedFilterPlan",
    "BackendResult",
    "BackendSearchRequest",
    "BackendTiming",
    "Candidate",
    "CandidateBackendError",
    "CandidateBackendKind",
    "CandidateBackendState",
    "CandidateProvenance",
    "CandidateSearchResult",
    "CollectionProfileRef",
    "DenseQuery",
]
