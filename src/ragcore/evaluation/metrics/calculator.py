"""Compute per-case and aggregate (overall + per-tag) retrieval metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from uuid import UUID

from ragcore.evaluation.models import CaseResult, EvaluationCase, EvaluationDataset, EvaluationRun

from .formulas import ndcg_at_k, recall_at_k, reciprocal_rank
from .models import AggregateMetrics, CaseMetrics, MetricsError, MetricsReport


def compute_case_metrics(
    case: EvaluationCase,
    result: CaseResult,
    *,
    document_ids: Mapping[UUID, UUID] | None = None,
    latency_ms: float | None = None,
) -> CaseMetrics | None:
    """Return ``None`` when a case has no relevant chunks (ranking metrics do not apply).

    Such cases (for example a ``not_answerable`` fixture) still count toward
    ``zero_result_rate`` at the aggregation layer; they simply cannot
    contribute a recall/MRR/nDCG value since there is nothing to rank against.
    """

    relevant = set(case.expected_chunk_ids)
    if not relevant:
        return None

    document_diversity: int | None = None
    duplicate_ratio: float | None = None
    if document_ids is not None and result.retrieved_chunk_ids:
        documents = [
            document_ids[chunk_id]
            for chunk_id in result.retrieved_chunk_ids
            if chunk_id in document_ids
        ]
        if documents:
            distinct = len(set(documents))
            document_diversity = distinct
            duplicate_ratio = 1.0 - (distinct / len(documents))

    return CaseMetrics(
        case_id=case.id,
        recall_at_5=recall_at_k(result.retrieved_chunk_ids, relevant, 5),
        recall_at_10=recall_at_k(result.retrieved_chunk_ids, relevant, 10),
        reciprocal_rank=reciprocal_rank(result.retrieved_chunk_ids, relevant),
        ndcg_at_10=ndcg_at_k(result.retrieved_chunk_ids, relevant, 10),
        zero_result=len(result.retrieved_chunk_ids) == 0,
        tags=case.tags,
        document_diversity=document_diversity,
        duplicate_ratio=duplicate_ratio,
        latency_ms=latency_ms,
    )


def aggregate_metrics(
    dataset: EvaluationDataset,
    run: EvaluationRun,
    *,
    document_ids: Mapping[UUID, UUID] | None = None,
    latencies_ms: Mapping[str, float] | None = None,
) -> MetricsReport:
    """Score every case result and roll it up into overall and per-tag reports."""

    if run.dataset_id != dataset.id or run.dataset_version != dataset.version:
        raise MetricsError("run does not belong to the given dataset version")

    cases_by_id = {case.id: case for case in dataset.cases}
    scored: list[CaseMetrics] = []
    overall_zero_flags: list[bool] = []
    tag_zero_flags: dict[str, list[bool]] = {}
    tag_scored: dict[str, list[CaseMetrics]] = {}

    for result in run.case_results:
        case = cases_by_id.get(result.case_id)
        if case is None:
            raise MetricsError(f"run references a case not in the dataset: {result.case_id!r}")
        is_zero = len(result.retrieved_chunk_ids) == 0
        overall_zero_flags.append(is_zero)
        for tag in case.tags:
            tag_zero_flags.setdefault(tag, []).append(is_zero)

        metrics = compute_case_metrics(
            case,
            result,
            document_ids=document_ids,
            latency_ms=(latencies_ms or {}).get(result.case_id),
        )
        if metrics is not None:
            scored.append(metrics)
            for tag in case.tags:
                tag_scored.setdefault(tag, []).append(metrics)

    if not scored:
        raise MetricsError("no case in this run has relevant chunks to score")

    overall = _aggregate(scored, overall_zero_flags)
    per_tag = {
        tag: _aggregate(tag_scored[tag], tag_zero_flags[tag])
        for tag in tag_scored
        if tag_scored[tag]
    }
    return MetricsReport(
        dataset_id=dataset.id, dataset_version=dataset.version, overall=overall, per_tag=per_tag
    )


def _aggregate(
    case_metrics: Sequence[CaseMetrics], zero_flags: Sequence[bool]
) -> AggregateMetrics:
    count = len(case_metrics)
    diversities = [m.document_diversity for m in case_metrics if m.document_diversity is not None]
    duplicates = [m.duplicate_ratio for m in case_metrics if m.duplicate_ratio is not None]
    latencies = [m.latency_ms for m in case_metrics if m.latency_ms is not None]
    zero_result_rate = (
        (sum(1 for flag in zero_flags if flag) / len(zero_flags)) if zero_flags else 0.0
    )
    return AggregateMetrics(
        case_count=count,
        mean_recall_at_5=sum(m.recall_at_5 for m in case_metrics) / count,
        mean_recall_at_10=sum(m.recall_at_10 for m in case_metrics) / count,
        mean_reciprocal_rank=sum(m.reciprocal_rank for m in case_metrics) / count,
        mean_ndcg_at_10=sum(m.ndcg_at_10 for m in case_metrics) / count,
        zero_result_rate=zero_result_rate,
        mean_document_diversity=(sum(diversities) / len(diversities)) if diversities else None,
        mean_duplicate_ratio=(sum(duplicates) / len(duplicates)) if duplicates else None,
        mean_latency_ms=(sum(latencies) / len(latencies)) if latencies else None,
    )


__all__ = ["aggregate_metrics", "compute_case_metrics"]
