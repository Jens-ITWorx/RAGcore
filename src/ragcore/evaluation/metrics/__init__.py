"""Retrieval-quality metrics, baseline snapshots and the activation gate."""

from .baseline_store import load_baseline, save_baseline
from .calculator import aggregate_metrics, compute_case_metrics
from .formulas import MAX_RANKED_ITEMS, ndcg_at_k, recall_at_k, reciprocal_rank
from .gate import evaluate_gate
from .models import (
    AggregateMetrics,
    CaseMetrics,
    GateResult,
    MetricsError,
    MetricsReport,
    RegressionFinding,
    RegressionMetric,
    RegressionThresholds,
)

__all__ = [
    "MAX_RANKED_ITEMS",
    "AggregateMetrics",
    "CaseMetrics",
    "GateResult",
    "MetricsError",
    "MetricsReport",
    "RegressionFinding",
    "RegressionMetric",
    "RegressionThresholds",
    "aggregate_metrics",
    "compute_case_metrics",
    "evaluate_gate",
    "load_baseline",
    "ndcg_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "save_baseline",
]
