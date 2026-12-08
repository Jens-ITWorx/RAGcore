"""Typed, versioned answerability signals, thresholds and decisions.

Vector and rerank scores are used only for bounded threshold comparisons here;
nothing in this module converts a score into a probability or a human
confidence percentage, and no reason ever carries raw query or document text.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import StrEnum
from uuid import UUID

from ragcore.retrieval.context.models import AnswerabilityStatus

MAX_EVIDENCE_ITEMS = 100
MAX_QUERY_FACETS = 50
_VERSION = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_MAX_TRUST_LEVEL_LENGTH = 128


class AnswerabilityReason(StrEnum):
    """Stable, content-free explanation codes safe to show or audit."""

    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    LOW_DOCUMENT_DIVERSITY = "low_document_diversity"
    LOW_SOURCE_INDEPENDENCE = "low_source_independence"
    BELOW_RERANK_THRESHOLD = "below_rerank_threshold"
    PARTIAL_FACET_COVERAGE = "partial_facet_coverage"
    CONFLICTING_SOURCES = "conflicting_sources"
    SUFFICIENT_EVIDENCE = "sufficient_evidence"


@dataclass(frozen=True, slots=True)
class EvidenceSignal:
    """One piece of evidence considered for an answerability decision.

    ``covers_distinct_facet`` is a pre-deduplicated flag: upstream query-facet
    matching sets it ``True`` at most once per distinct facet across the whole
    evidence set, so a simple count of ``True`` flags is a safe facet-coverage
    numerator. ``conflicts_with_documents`` names other evidence documents this
    item materially contradicts.
    """

    document_id: UUID
    source_id: UUID
    trust_level: str
    fused_score: float
    rerank_score: float | None
    covers_distinct_facet: bool
    is_fresh: bool
    exact_identifier_match: bool
    conflicts_with_documents: frozenset[UUID] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.document_id.int == 0:
            raise ValueError("document_id must not be nil")
        if self.source_id.int == 0:
            raise ValueError("source_id must not be nil")
        if not self.trust_level or len(self.trust_level) > _MAX_TRUST_LEVEL_LENGTH:
            raise ValueError("trust_level must be bounded and non-empty")
        if not math.isfinite(self.fused_score):
            raise ValueError("fused_score must be finite")
        if self.rerank_score is not None and not math.isfinite(self.rerank_score):
            raise ValueError("rerank_score must be finite when present")
        if self.document_id in self.conflicts_with_documents:
            raise ValueError("evidence cannot conflict with its own document")
        if any(other.int == 0 for other in self.conflicts_with_documents):
            raise ValueError("conflicts_with_documents must not contain a nil id")
        object.__setattr__(
            self, "conflicts_with_documents", frozenset(self.conflicts_with_documents)
        )


@dataclass(frozen=True, slots=True)
class AnswerabilityThresholds:
    """Immutable, versioned classification policy.

    Per the calibration contract, thresholds are only ever changed against a
    versioned evaluation dataset; ``version`` makes every decision traceable
    to the exact policy that produced it.
    """

    version: str
    min_evidence_count: int = 2
    min_document_diversity: int = 2
    min_source_independence: int = 2
    min_rerank_score: float | None = None
    min_facet_coverage_ratio: float = 1.0

    def __post_init__(self) -> None:
        if not _VERSION.fullmatch(self.version):
            raise ValueError("thresholds version must be a safe identifier")
        if self.min_evidence_count < 1:
            raise ValueError("min_evidence_count must be positive")
        if self.min_document_diversity < 1:
            raise ValueError("min_document_diversity must be positive")
        if self.min_source_independence < 1:
            raise ValueError("min_source_independence must be positive")
        if self.min_rerank_score is not None and not math.isfinite(self.min_rerank_score):
            raise ValueError("min_rerank_score must be finite when present")
        if not 0.0 < self.min_facet_coverage_ratio <= 1.0:
            raise ValueError("min_facet_coverage_ratio must be in (0, 1]")


@dataclass(frozen=True, slots=True)
class AnswerabilityDecision:
    """A classification outcome: categorical status, never a probability."""

    status: AnswerabilityStatus
    reasons: tuple[AnswerabilityReason, ...]
    evidence_count: int
    document_diversity: int
    source_independence: int
    facet_coverage_ratio: float
    thresholds_version: str

    def __post_init__(self) -> None:
        if not self.reasons:
            raise ValueError("a decision must include at least one reason")
        if self.evidence_count < 0 or self.document_diversity < 0 or self.source_independence < 0:
            raise ValueError("decision counts must not be negative")
        if not 0.0 <= self.facet_coverage_ratio <= 1.0:
            raise ValueError("facet_coverage_ratio must be between 0 and 1")
        if not _VERSION.fullmatch(self.thresholds_version):
            raise ValueError("thresholds_version must be a safe identifier")


__all__ = [
    "MAX_EVIDENCE_ITEMS",
    "MAX_QUERY_FACETS",
    "AnswerabilityDecision",
    "AnswerabilityReason",
    "AnswerabilityStatus",
    "AnswerabilityThresholds",
    "EvidenceSignal",
]
