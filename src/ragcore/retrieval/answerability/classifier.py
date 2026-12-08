"""Deterministic answerability classification from typed evidence signals."""

from __future__ import annotations

from collections.abc import Sequence

from .models import (
    MAX_EVIDENCE_ITEMS,
    MAX_QUERY_FACETS,
    AnswerabilityDecision,
    AnswerabilityReason,
    AnswerabilityStatus,
    AnswerabilityThresholds,
    EvidenceSignal,
)


class AnswerabilityClassifier:
    """Classify answerable/partial/not/conflicting from bounded evidence signals.

    Conflict detection always takes priority: if any evidence item names
    another document present in the same evidence set as a material
    contradiction, the whole decision is ``CONFLICTING_EVIDENCE`` regardless
    of how much evidence otherwise qualifies -- per the answerability
    contract, conflicting sources are presented, never arbitrarily resolved.
    """

    def __init__(self, thresholds: AnswerabilityThresholds) -> None:
        self._thresholds = thresholds

    def classify(
        self,
        evidence: Sequence[EvidenceSignal],
        *,
        total_query_facets: int = 1,
    ) -> AnswerabilityDecision:
        if type(total_query_facets) is not int or not 1 <= total_query_facets <= MAX_QUERY_FACETS:
            raise ValueError("total_query_facets is outside the bounded range")
        if len(evidence) > MAX_EVIDENCE_ITEMS:
            raise ValueError("evidence input exceeds the bounded limit")

        document_ids = {item.document_id for item in evidence}
        source_ids = {item.source_id for item in evidence}
        evidence_count = len(evidence)
        document_diversity = len(document_ids)
        source_independence = len(source_ids)
        facet_coverage_ratio = min(
            1.0,
            sum(1 for item in evidence if item.covers_distinct_facet) / total_query_facets,
        )

        if any(item.conflicts_with_documents & document_ids for item in evidence):
            return AnswerabilityDecision(
                status=AnswerabilityStatus.CONFLICTING_EVIDENCE,
                reasons=(AnswerabilityReason.CONFLICTING_SOURCES,),
                evidence_count=evidence_count,
                document_diversity=document_diversity,
                source_independence=source_independence,
                facet_coverage_ratio=facet_coverage_ratio,
                thresholds_version=self._thresholds.version,
            )

        reasons: list[AnswerabilityReason] = []
        meets_baseline = True
        if evidence_count < self._thresholds.min_evidence_count:
            reasons.append(AnswerabilityReason.INSUFFICIENT_EVIDENCE)
            meets_baseline = False
        if document_diversity < self._thresholds.min_document_diversity:
            reasons.append(AnswerabilityReason.LOW_DOCUMENT_DIVERSITY)
            meets_baseline = False
        if source_independence < self._thresholds.min_source_independence:
            reasons.append(AnswerabilityReason.LOW_SOURCE_INDEPENDENCE)
            meets_baseline = False
        if self._thresholds.min_rerank_score is not None:
            best_rerank = max(
                (item.rerank_score for item in evidence if item.rerank_score is not None),
                default=None,
            )
            if best_rerank is None or best_rerank < self._thresholds.min_rerank_score:
                reasons.append(AnswerabilityReason.BELOW_RERANK_THRESHOLD)
                meets_baseline = False

        if not meets_baseline:
            status = AnswerabilityStatus.NOT_ANSWERABLE
        elif facet_coverage_ratio < self._thresholds.min_facet_coverage_ratio:
            status = AnswerabilityStatus.PARTIALLY_ANSWERABLE
            reasons.append(AnswerabilityReason.PARTIAL_FACET_COVERAGE)
        else:
            status = AnswerabilityStatus.ANSWERABLE
            reasons.append(AnswerabilityReason.SUFFICIENT_EVIDENCE)

        return AnswerabilityDecision(
            status=status,
            reasons=tuple(reasons),
            evidence_count=evidence_count,
            document_diversity=document_diversity,
            source_independence=source_independence,
            facet_coverage_ratio=facet_coverage_ratio,
            thresholds_version=self._thresholds.version,
        )


__all__ = ["AnswerabilityClassifier"]
