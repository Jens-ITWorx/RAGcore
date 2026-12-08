"""Bounded dense and sparse candidate-search primitives."""

from .models import (
    BackendResult,
    BackendSearchRequest,
    BackendTiming,
    Candidate,
    CandidateBackendError,
    CandidateBackendKind,
    CandidateBackendState,
    CandidateProvenance,
    CandidateSearchResult,
    DenseQuery,
)
from .ports import CandidateBackend
from .qdrant import EvaluationRetrievalTarget, QdrantCandidateBackend

__all__ = [
    "BackendResult",
    "BackendSearchRequest",
    "BackendTiming",
    "Candidate",
    "CandidateBackend",
    "CandidateBackendError",
    "CandidateBackendKind",
    "CandidateBackendState",
    "CandidateProvenance",
    "CandidateSearchResult",
    "DenseQuery",
    "EvaluationRetrievalTarget",
    "QdrantCandidateBackend",
]
