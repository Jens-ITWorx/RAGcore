"""Atomic file-backed storage for baseline metric snapshots."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .models import AggregateMetrics, MetricsError, MetricsReport


def save_baseline(path: Path, report: MetricsReport) -> None:
    """Atomically write one metrics report as a versioned baseline snapshot."""

    if path.name in {"", ".", ".."}:
        raise MetricsError("baseline path must name a file")
    if path.is_symlink() or path.parent.is_symlink():
        raise MetricsError("baseline path must not be a symlink")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(_encode(report), handle, sort_keys=True, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def load_baseline(path: Path) -> MetricsReport:
    """Read and validate one baseline snapshot file."""

    if path.is_symlink():
        raise MetricsError("baseline path must not be a symlink")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise MetricsError("baseline file could not be read") from error
    return _decode(raw)


def _encode(report: MetricsReport) -> dict[str, Any]:
    return {
        "dataset_id": report.dataset_id,
        "dataset_version": report.dataset_version,
        "overall": _encode_aggregate(report.overall),
        "per_tag": {tag: _encode_aggregate(metrics) for tag, metrics in report.per_tag.items()},
    }


def _encode_aggregate(metrics: AggregateMetrics) -> dict[str, Any]:
    return {
        "case_count": metrics.case_count,
        "mean_recall_at_5": metrics.mean_recall_at_5,
        "mean_recall_at_10": metrics.mean_recall_at_10,
        "mean_reciprocal_rank": metrics.mean_reciprocal_rank,
        "mean_ndcg_at_10": metrics.mean_ndcg_at_10,
        "zero_result_rate": metrics.zero_result_rate,
        "mean_document_diversity": metrics.mean_document_diversity,
        "mean_duplicate_ratio": metrics.mean_duplicate_ratio,
        "mean_latency_ms": metrics.mean_latency_ms,
    }


def _decode(raw: Any) -> MetricsReport:
    if not isinstance(raw, dict):
        raise MetricsError("baseline file has an invalid structure")
    try:
        return MetricsReport(
            dataset_id=str(raw["dataset_id"]),
            dataset_version=str(raw["dataset_version"]),
            overall=_decode_aggregate(raw["overall"]),
            per_tag={
                str(tag): _decode_aggregate(value) for tag, value in raw.get("per_tag", {}).items()
            },
        )
    except (KeyError, TypeError, ValueError) as error:
        raise MetricsError("baseline file contains invalid metrics") from error


def _decode_aggregate(raw: Any) -> AggregateMetrics:
    if not isinstance(raw, dict):
        raise MetricsError("baseline aggregate entry has an invalid structure")
    return AggregateMetrics(
        case_count=int(raw["case_count"]),
        mean_recall_at_5=float(raw["mean_recall_at_5"]),
        mean_recall_at_10=float(raw["mean_recall_at_10"]),
        mean_reciprocal_rank=float(raw["mean_reciprocal_rank"]),
        mean_ndcg_at_10=float(raw["mean_ndcg_at_10"]),
        zero_result_rate=float(raw["zero_result_rate"]),
        mean_document_diversity=(
            float(raw["mean_document_diversity"])
            if raw.get("mean_document_diversity") is not None
            else None
        ),
        mean_duplicate_ratio=(
            float(raw["mean_duplicate_ratio"])
            if raw.get("mean_duplicate_ratio") is not None
            else None
        ),
        mean_latency_ms=(
            float(raw["mean_latency_ms"]) if raw.get("mean_latency_ms") is not None else None
        ),
    )


__all__ = ["load_baseline", "save_baseline"]
