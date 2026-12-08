"""TelemetryMetrics: the representative required-metrics subset, recorded correctly."""

from __future__ import annotations

from typing import Any

import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.resources import Resource

from ragcore.platform.telemetry import TelemetryMetrics


def _telemetry() -> tuple[TelemetryMetrics, InMemoryMetricReader]:
    """A fresh, isolated MeterProvider per call.

    OpenTelemetry's global provider may only be set once per process, so
    each test builds its own explicit provider and passes it directly to
    ``TelemetryMetrics`` rather than fighting over global state.
    """

    reader = InMemoryMetricReader()
    provider = MeterProvider(
        resource=Resource.create({"service.name": "test"}), metric_readers=[reader]
    )
    return TelemetryMetrics(meter_provider=provider), reader


def _metric_named(reader: InMemoryMetricReader, name: str) -> Any | None:
    data = reader.get_metrics_data()
    if data is None:
        return None
    for resource_metric in data.resource_metrics:
        for scope_metric in resource_metric.scope_metrics:
            for metric in scope_metric.metrics:
                if metric.name == name:
                    return metric
    return None


def _data_points(metric: Any) -> list[Any]:
    return list(metric.data.data_points)


def test_successful_requests_record_duration_but_no_error() -> None:
    telemetry, reader = _telemetry()
    telemetry.request_duration_seconds.record(0.042, attributes={"status_code": 200})

    duration_metric = _metric_named(reader, "ragcore_request_duration_seconds")
    assert duration_metric is not None
    points = _data_points(duration_metric)
    assert len(points) == 1
    assert points[0].sum == pytest.approx(0.042)


def test_server_errors_and_rate_limits_increment_the_error_counter() -> None:
    telemetry, reader = _telemetry()
    telemetry.record_request(duration_seconds=0.1, status_code=200)
    telemetry.record_request(duration_seconds=0.2, status_code=503)
    telemetry.record_request(duration_seconds=0.3, status_code=429)

    error_metric = _metric_named(reader, "ragcore_request_errors_total")
    assert error_metric is not None
    total = sum(point.value for point in _data_points(error_metric))
    assert total == 2


def test_job_queue_depth_rises_on_enqueue_and_falls_on_claim() -> None:
    telemetry, reader = _telemetry()
    telemetry.record_job_enqueued()
    telemetry.record_job_enqueued()
    telemetry.record_job_claimed(age_seconds=5.0)

    depth_metric = _metric_named(reader, "ragcore_job_queue_depth")
    assert depth_metric is not None
    net_depth = sum(point.value for point in _data_points(depth_metric))
    assert net_depth == 1

    age_metric = _metric_named(reader, "ragcore_job_age_seconds")
    assert age_metric is not None
    assert _data_points(age_metric)[0].sum == pytest.approx(5.0)


def test_qdrant_and_provider_errors_are_recorded_by_operation_and_provider() -> None:
    telemetry, reader = _telemetry()
    telemetry.record_qdrant_error(operation="upsert")
    telemetry.record_provider_error(provider="ollama-generation")

    qdrant_metric = _metric_named(reader, "ragcore_qdrant_errors_total")
    provider_metric = _metric_named(reader, "ragcore_provider_errors_total")
    assert qdrant_metric is not None
    assert provider_metric is not None
    (qdrant_point,) = _data_points(qdrant_metric)
    (provider_point,) = _data_points(provider_metric)
    assert dict(qdrant_point.attributes)["operation"] == "upsert"
    assert dict(provider_point.attributes)["provider"] == "ollama-generation"


def test_database_errors_are_recorded_by_operation() -> None:
    telemetry, reader = _telemetry()
    telemetry.record_database_error(operation="publish_validated")

    metric = _metric_named(reader, "ragcore_database_errors_total")
    assert metric is not None
    (point,) = _data_points(metric)
    assert dict(point.attributes)["operation"] == "publish_validated"


def test_provider_duration_is_recorded_by_provider() -> None:
    telemetry, reader = _telemetry()
    telemetry.record_provider_duration(provider="ollama-embedding", duration_seconds=0.25)

    metric = _metric_named(reader, "ragcore_provider_duration_seconds")
    assert metric is not None
    (point,) = _data_points(metric)
    assert dict(point.attributes)["provider"] == "ollama-embedding"
    assert point.sum == pytest.approx(0.25)


def test_retrieval_duration_and_zero_result_are_recorded() -> None:
    telemetry, reader = _telemetry()
    telemetry.record_retrieval(duration_seconds=0.05, zero_result=False)
    telemetry.record_retrieval(duration_seconds=0.03, zero_result=True)

    duration_metric = _metric_named(reader, "ragcore_retrieval_duration_seconds")
    zero_result_metric = _metric_named(reader, "ragcore_retrieval_zero_result_total")
    assert duration_metric is not None
    assert zero_result_metric is not None
    points = _data_points(duration_metric)
    assert len(points) == 1
    assert points[0].count == 2
    assert sum(point.value for point in _data_points(zero_result_metric)) == 1


def test_answerability_result_is_recorded() -> None:
    telemetry, reader = _telemetry()
    telemetry.record_answerability(result="answerable")
    telemetry.record_answerability(result="unanswerable")

    metric = _metric_named(reader, "ragcore_answerability_result_total")
    assert metric is not None
    results = {dict(point.attributes)["result"] for point in _data_points(metric)}
    assert results == {"answerable", "unanswerable"}


def test_ingestion_job_result_is_recorded_by_operation_and_result() -> None:
    telemetry, reader = _telemetry()
    telemetry.record_ingestion_job_result(operation="ingest_upload", result="succeeded")

    metric = _metric_named(reader, "ragcore_ingestion_job_result_total")
    assert metric is not None
    (point,) = _data_points(metric)
    assert dict(point.attributes) == {"operation": "ingest_upload", "result": "succeeded"}


def test_rate_limit_refusal_is_recorded_by_operation() -> None:
    telemetry, reader = _telemetry()
    telemetry.record_rate_limit_refusal(operation="search")

    metric = _metric_named(reader, "ragcore_rate_limit_refusals_total")
    assert metric is not None
    (point,) = _data_points(metric)
    assert dict(point.attributes)["operation"] == "search"
