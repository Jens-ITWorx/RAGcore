"""Baseline snapshot persistence: round-trip and the committed sample fixture."""

from __future__ import annotations

from pathlib import Path

from ragcore.evaluation.metrics import AggregateMetrics, MetricsReport, load_baseline, save_baseline

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
SAMPLE_BASELINE_PATH = REPOSITORY_ROOT / "evaluation" / "baselines" / "sample-v1.baseline.json"


def make_report() -> MetricsReport:
    return MetricsReport(
        dataset_id="ds",
        dataset_version="v1",
        overall=AggregateMetrics(
            case_count=5,
            mean_recall_at_5=0.8,
            mean_recall_at_10=0.9,
            mean_reciprocal_rank=0.7,
            mean_ndcg_at_10=0.85,
            zero_result_rate=0.0,
            mean_document_diversity=2.5,
            mean_duplicate_ratio=0.1,
            mean_latency_ms=120.5,
        ),
        per_tag={
            "exact-identifier": AggregateMetrics(
                case_count=2,
                mean_recall_at_5=1.0,
                mean_recall_at_10=1.0,
                mean_reciprocal_rank=1.0,
                mean_ndcg_at_10=1.0,
                zero_result_rate=0.0,
            )
        },
    )


def test_baseline_round_trips_exactly(tmp_path: Path) -> None:
    path = tmp_path / "baseline.json"
    report = make_report()

    save_baseline(path, report)
    recovered = load_baseline(path)

    assert recovered == report


def test_committed_sample_baseline_loads_and_validates() -> None:
    report = load_baseline(SAMPLE_BASELINE_PATH)

    assert report.dataset_id == "sample"
    assert report.dataset_version == "v1"
    assert report.overall.case_count == 3
    assert "exact-identifier" in report.per_tag


def test_reloading_the_committed_baseline_is_deterministic() -> None:
    first = load_baseline(SAMPLE_BASELINE_PATH)
    second = load_baseline(SAMPLE_BASELINE_PATH)

    assert first == second
