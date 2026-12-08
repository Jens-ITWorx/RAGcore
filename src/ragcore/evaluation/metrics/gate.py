"""Baseline-vs-candidate comparison and the activation gate decision."""

from __future__ import annotations

from .models import (
    AggregateMetrics,
    GateResult,
    MetricsError,
    MetricsReport,
    RegressionFinding,
    RegressionMetric,
    RegressionThresholds,
)

_CHECKS: tuple[tuple[RegressionMetric, str, str, bool], ...] = (
    (RegressionMetric.RECALL_AT_5, "mean_recall_at_5", "max_recall_drop", False),
    (RegressionMetric.RECALL_AT_10, "mean_recall_at_10", "max_recall_drop", False),
    (RegressionMetric.RECIPROCAL_RANK, "mean_reciprocal_rank", "max_reciprocal_rank_drop", False),
    (RegressionMetric.NDCG_AT_10, "mean_ndcg_at_10", "max_ndcg_drop", False),
    (RegressionMetric.ZERO_RESULT_RATE, "zero_result_rate", "max_zero_result_rate_rise", True),
)


def evaluate_gate(
    baseline: MetricsReport,
    candidate: MetricsReport,
    thresholds: RegressionThresholds,
) -> GateResult:
    """Compare a candidate run's metrics against a stored baseline.

    Every guarded metric is checked both overall and for every tag present
    in both reports, so a regression confined to one tag (for example
    ``exact-identifier`` queries getting worse while the overall average
    stays flat) is still surfaced rather than averaged away.
    """

    if baseline.dataset_id != candidate.dataset_id:
        raise MetricsError("baseline and candidate must be for the same dataset")

    findings = list(_compare(baseline.overall, candidate.overall, thresholds, tag=None))
    for tag in sorted(set(baseline.per_tag) & set(candidate.per_tag)):
        findings.extend(
            _compare(baseline.per_tag[tag], candidate.per_tag[tag], thresholds, tag=tag)
        )

    return GateResult(
        thresholds_version=thresholds.version,
        passed=not findings,
        regressions=tuple(findings),
    )


def _compare(
    baseline: AggregateMetrics,
    candidate: AggregateMetrics,
    thresholds: RegressionThresholds,
    *,
    tag: str | None,
) -> list[RegressionFinding]:
    findings: list[RegressionFinding] = []
    for metric, value_attr, threshold_attr, higher_is_worse in _CHECKS:
        baseline_value = getattr(baseline, value_attr)
        candidate_value = getattr(candidate, value_attr)
        max_change = getattr(thresholds, threshold_attr)
        delta = candidate_value - baseline_value
        regressed = delta > max_change if higher_is_worse else -delta > max_change
        if regressed:
            findings.append(
                RegressionFinding(
                    metric=metric,
                    tag=tag,
                    baseline_value=baseline_value,
                    candidate_value=candidate_value,
                    delta=delta,
                )
            )
    return findings


__all__ = ["evaluate_gate"]
