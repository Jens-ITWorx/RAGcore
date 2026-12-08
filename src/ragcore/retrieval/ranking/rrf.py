"""Deterministic reciprocal-rank fusion and diversity controls."""

from __future__ import annotations

import math
from dataclasses import dataclass
from uuid import UUID

from ragcore.retrieval.search.models import MAX_CANDIDATES, Candidate, CandidateBackendKind

DEFAULT_RRF_K = 60
DEFAULT_MAX_FUSED_CANDIDATES = 40
DEFAULT_MAX_PER_DOCUMENT = 3


@dataclass(frozen=True, slots=True)
class FusionConfig:
    """Bounded ranking policy; rrf_score is not a probability."""

    rrf_k: int = DEFAULT_RRF_K
    max_fused_candidates: int = DEFAULT_MAX_FUSED_CANDIDATES
    max_per_document: int = DEFAULT_MAX_PER_DOCUMENT

    def __post_init__(self) -> None:
        values = (self.rrf_k, self.max_fused_candidates, self.max_per_document)
        if any(type(value) is not int for value in values):
            raise ValueError("fusion configuration values must be integers")
        if not 1 <= self.rrf_k <= 10_000:
            raise ValueError("rrf_k is outside the bounded range")
        if not 1 <= self.max_fused_candidates <= 1_000:
            raise ValueError("max_fused_candidates is outside the bounded range")
        if not 1 <= self.max_per_document <= self.max_fused_candidates:
            raise ValueError("max_per_document is outside the bounded range")


_DEFAULT_FUSION_CONFIG = FusionConfig()


@dataclass(frozen=True, slots=True)
class FusedCandidate:
    """A candidate with an RRF score, never a calibrated probability."""

    candidate: Candidate
    rrf_score: float
    dense_rank: int | None
    sparse_rank: int | None

    def __post_init__(self) -> None:
        if not math.isfinite(self.rrf_score) or self.rrf_score <= 0:
            raise ValueError("rrf_score must be finite and positive")
        for rank in (self.dense_rank, self.sparse_rank):
            if rank is not None and (type(rank) is not int or rank < 1):
                raise ValueError("source ranks must be positive")


def fuse_candidates(
    dense: tuple[Candidate, ...] | list[Candidate],
    sparse: tuple[Candidate, ...] | list[Candidate],
    *,
    config: FusionConfig | None = None,
) -> tuple[FusedCandidate, ...]:
    """Fuse two ranked lists, suppress duplicates and enforce diversity."""

    config = config or _DEFAULT_FUSION_CONFIG
    if len(dense) > MAX_CANDIDATES or len(sparse) > MAX_CANDIDATES:
        raise ValueError("candidate input exceeds the bounded limit")
    for expected_backend, candidates in (
        (CandidateBackendKind.DENSE, dense),
        (CandidateBackendKind.SPARSE, sparse),
    ):
        if any(candidate.backend is not expected_backend for candidate in candidates):
            raise ValueError("candidate backend does not match its ranked list")

    by_chunk: dict[UUID, dict[CandidateBackendKind, tuple[int, Candidate]]] = {}
    for candidates in (dense, sparse):
        for candidate in candidates:
            side = by_chunk.setdefault(candidate.provenance.chunk_id, {})
            previous = side.get(candidate.backend)
            if any(existing[1].provenance != candidate.provenance for existing in side.values()):
                raise ValueError("candidate provenance conflicts for one chunk")
            if previous is not None and previous[1].provenance != candidate.provenance:
                raise ValueError("candidate provenance conflicts for one chunk")
            if previous is None or _candidate_tie_key(candidate) < _candidate_tie_key(previous[1]):
                side[candidate.backend] = (candidate.rank, candidate)

    fused = [_fused_entry(sides, config.rrf_k) for sides in by_chunk.values() if sides]
    fused.sort(key=_fused_sort_key)

    selected: list[FusedCandidate] = []
    seen_near_groups: set[tuple[UUID, UUID]] = set()
    document_counts: dict[UUID, int] = {}
    for item in fused:
        provenance = item.candidate.provenance
        near_group = _near_duplicate_group(
            provenance.document_version_id, provenance.parent_chunk_id
        )
        if near_group is not None and near_group in seen_near_groups:
            continue
        document_id = provenance.document_id
        if document_counts.get(document_id, 0) >= config.max_per_document:
            continue
        selected.append(item)
        document_counts[document_id] = document_counts.get(document_id, 0) + 1
        if near_group is not None:
            seen_near_groups.add(near_group)
        if len(selected) >= config.max_fused_candidates:
            break
    return tuple(selected)


def _fused_entry(
    sides: dict[CandidateBackendKind, tuple[int, Candidate]], rrf_k: int
) -> FusedCandidate:
    dense = sides.get(CandidateBackendKind.DENSE)
    sparse = sides.get(CandidateBackendKind.SPARSE)
    score = 0.0
    if dense is not None:
        score += 1.0 / (rrf_k + dense[0])
    if sparse is not None:
        score += 1.0 / (rrf_k + sparse[0])
    candidate = min((entry[1] for entry in sides.values()), key=_candidate_tie_key)
    return FusedCandidate(
        candidate=candidate,
        rrf_score=score,
        dense_rank=dense[0] if dense else None,
        sparse_rank=sparse[0] if sparse else None,
    )


def _near_duplicate_group(
    document_version_id: UUID, parent_chunk_id: UUID | None
) -> tuple[UUID, UUID] | None:
    if parent_chunk_id is None:
        return None
    return document_version_id, parent_chunk_id


def _candidate_tie_key(candidate: Candidate) -> tuple[int, str, str, str, float]:
    return (
        candidate.rank,
        str(candidate.provenance.chunk_id),
        str(candidate.point_id),
        candidate.backend.value,
        -candidate.score,
    )


def _fused_sort_key(item: FusedCandidate) -> tuple[float, str, str, str, str]:
    provenance = item.candidate.provenance
    return (
        -item.rrf_score,
        str(provenance.document_id),
        str(provenance.document_version_id),
        str(provenance.chunk_id),
        str(item.candidate.point_id),
    )


__all__ = [
    "DEFAULT_MAX_FUSED_CANDIDATES",
    "DEFAULT_MAX_PER_DOCUMENT",
    "DEFAULT_RRF_K",
    "FusedCandidate",
    "FusionConfig",
    "fuse_candidates",
]
