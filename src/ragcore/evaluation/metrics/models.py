"""Typed, versioned metric results, baselines and activation-gate decisions."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import StrEnum

_VERSION = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


class MetricsError(ValueError):
    """Raised when metric inputs or stored metric values are invalid."""


def _require_ratio(value: float, name: str) -> None:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise MetricsError(f"{name} must be a finite value between 0 and 1")


@dataclass(frozen=True, slots=True)
class CaseMetrics:
    """One case's computed retrieval-quality metrics."""

    case_id: str
    recall_at_5: float
    recall_at_10: float
    reciprocal_rank: float
    ndcg_at_10: float
    zero_result: bool
    tags: tuple[str, ...] = ()
    document_diversity: int | None = None
    duplicate_ratio: float | None = None
    latency_ms: float | None = None

    def __post_init__(self) -> None:
        if not self.case_id:
            raise MetricsError("case_id must not be empty")
        for value, name in (
            (self.recall_at_5, "recall_at_5"),
            (self.recall_at_10, "recall_at_10"),
            (self.reciprocal_rank, "reciprocal_rank"),
            (self.ndcg_at_10, "ndcg_at_10"),
        ):
            _require_ratio(value, name)
        if self.document_diversity is not None and self.document_diversity < 0:
            raise MetricsError("document_diversity must not be negative")
        if self.duplicate_ratio is not None:
            _require_ratio(self.duplicate_ratio, "duplicate_ratio")
        if self.latency_ms is not None and (
            not math.isfinite(self.latency_ms) or self.latency_ms < 0
        ):
            raise MetricsError("latency_ms must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class AggregateMetrics:
    """Mean metrics over a group of cases (a whole dataset, or one tag)."""

    case_count: int
    mean_recall_at_5: float
    mean_recall_at_10: float
    mean_reciprocal_rank: float
    mean_ndcg_at_10: float
    zero_result_rate: float
    mean_document_diversity: float | None = None
    mean_duplicate_ratio: float | None = None
    mean_latency_ms: float | None = None

    def __post_init__(self) -> None:
        if self.case_count < 1:
            raise MetricsError("case_count must be positive")
        for value, name in (
            (self.mean_recall_at_5, "mean_recall_at_5"),
            (self.mean_recall_at_10, "mean_recall_at_10"),
            (self.mean_reciprocal_rank, "mean_reciprocal_rank"),
            (self.mean_ndcg_at_10, "mean_ndcg_at_10"),
            (self.zero_result_rate, "zero_result_rate"),
        ):
            _require_ratio(value, name)
        if self.mean_duplicate_ratio is not None:
            _require_ratio(self.mean_duplicate_ratio, "mean_duplicate_ratio")
        if self.mean_document_diversity is not None and self.mean_document_diversity < 0:
            raise MetricsError("mean_document_diversity must not be negative")
        if self.mean_latency_ms is not None and (
            not math.isfinite(self.mean_latency_ms) or self.mean_latency_ms < 0
        ):
            raise MetricsError("mean_latency_ms must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class MetricsReport:
    """A full report: overall aggregate metrics plus a per-tag breakdown."""

    dataset_id: str
    dataset_version: str
    overall: AggregateMetrics
    per_tag: dict[str, AggregateMetrics] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not _VERSION.fullmatch(self.dataset_id):
            raise MetricsError("dataset_id must be a safe identifier")
        if not _VERSION.fullmatch(self.dataset_version):
            raise MetricsError("dataset_version must be a safe identifier")


class RegressionMetric(StrEnum):
    """The metrics the activation gate is allowed to guard."""

    RECALL_AT_5 = "recall_at_5"
    RECALL_AT_10 = "recall_at_10"
    RECIPROCAL_RANK = "reciprocal_rank"
    NDCG_AT_10 = "ndcg_at_10"
    ZERO_RESULT_RATE = "zero_result_rate"


@dataclass(frozen=True, slots=True)
class RegressionThresholds:
    """Immutable, versioned activation-gate policy.

    Every guarded metric has a maximum allowed drop (for quality metrics,
    where higher is better) except ``zero_result_rate``, where a *rise* is
    the regression.
    """

    version: str
    max_recall_drop: float = 0.05
    max_reciprocal_rank_drop: float = 0.05
    max_ndcg_drop: float = 0.05
    max_zero_result_rate_rise: float = 0.02

    def __post_init__(self) -> None:
        if not _VERSION.fullmatch(self.version):
            raise MetricsError("thresholds version must be a safe identifier")
        for value, name in (
            (self.max_recall_drop, "max_recall_drop"),
            (self.max_reciprocal_rank_drop, "max_reciprocal_rank_drop"),
            (self.max_ndcg_drop, "max_ndcg_drop"),
            (self.max_zero_result_rate_rise, "max_zero_result_rate_rise"),
        ):
            _require_ratio(value, name)


@dataclass(frozen=True, slots=True)
class RegressionFinding:
    """One detected regression: which metric, in which tag group, by how much."""

    metric: RegressionMetric
    tag: str | None
    baseline_value: float
    candidate_value: float
    delta: float

    def __post_init__(self) -> None:
        if self.tag is not None and not self.tag:
            raise MetricsError("tag must not be an empty string")
        for value, name in (
            (self.baseline_value, "baseline_value"),
            (self.candidate_value, "candidate_value"),
        ):
            _require_ratio(value, name)
        if not math.isfinite(self.delta):
            raise MetricsError("delta must be finite")


@dataclass(frozen=True, slots=True)
class GateResult:
    """The activation-gate decision: pass/fail and every contributing finding."""

    thresholds_version: str
    passed: bool
    regressions: tuple[RegressionFinding, ...] = ()

    def __post_init__(self) -> None:
        if not _VERSION.fullmatch(self.thresholds_version):
            raise MetricsError("thresholds_version must be a safe identifier")
        if self.passed and self.regressions:
            raise MetricsError("a passing gate result must not carry regressions")
        if not self.passed and not self.regressions:
            raise MetricsError("a failing gate result must name at least one regression")


__all__ = [
    "AggregateMetrics",
    "CaseMetrics",
    "GateResult",
    "MetricsError",
    "MetricsReport",
    "RegressionFinding",
    "RegressionMetric",
    "RegressionThresholds",
]
