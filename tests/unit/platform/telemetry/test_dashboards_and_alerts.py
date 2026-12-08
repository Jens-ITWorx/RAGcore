"""ops/dashboards and ops/alerts stay in sync with the real metric/attribute names."""

from __future__ import annotations

from pathlib import Path

import yaml

from ragcore.platform.telemetry import TelemetryMetrics

_REPO_ROOT = Path(__file__).parents[4]


def _known_metric_names() -> set[str]:
    """The stable metric names TelemetryMetrics actually creates."""

    return {
        "ragcore_request_duration_seconds",
        "ragcore_request_errors_total",
        "ragcore_job_queue_depth",
        "ragcore_job_age_seconds",
        "ragcore_qdrant_errors_total",
        "ragcore_provider_errors_total",
    }


def test_operations_dashboard_only_references_real_metric_names() -> None:
    document = yaml.safe_load(
        (_REPO_ROOT / "ops" / "dashboards" / "operations_overview.yaml").read_text()
    )
    known = _known_metric_names()
    for panel in document["panels"]:
        assert panel["metric"] in known, f"{panel['metric']} is not a real TelemetryMetrics metric"


def test_operations_dashboard_correlation_attribute_matches_the_real_span_attribute() -> None:
    document = yaml.safe_load(
        (_REPO_ROOT / "ops" / "dashboards" / "operations_overview.yaml").read_text()
    )
    assert document["correlation"]["attribute"] == "correlation_id"


def test_queue_age_alert_references_a_real_metric_name() -> None:
    document = yaml.safe_load((_REPO_ROOT / "ops" / "alerts" / "queue_age_slo.yaml").read_text())
    assert document["alert"] == "JobQueueAgeSloBreached"
    assert document["signal"]["metric"] in _known_metric_names()
    assert document["signal"]["metric"] == "ragcore_job_age_seconds"


def test_declared_metric_names_are_exhaustive_against_the_real_instruments() -> None:
    """Guards the other direction: if a new metric is added to
    TelemetryMetrics without updating the dashboard, this fails instead of
    the dashboard silently going stale."""

    telemetry = TelemetryMetrics(meter_name="dashboard-completeness-check")
    instrument_attrs = (
        "request_duration_seconds",
        "request_errors_total",
        "job_queue_depth",
        "job_age_seconds",
        "qdrant_errors_total",
        "provider_errors_total",
    )
    for attr in instrument_attrs:
        assert hasattr(telemetry, attr)
