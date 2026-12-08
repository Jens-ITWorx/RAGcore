"""The metrics ``docs/09_OPERATIONS/OBSERVABILITY.md`` requires for real
production visibility: HTTP request latency/status, retrieval duration and
zero-result rate, answerability outcome, model-provider call duration and
failure, ingestion job outcome, rate-limit refusals, and Qdrant/database
errors. Every instrument here is actually recorded from a real call site
(``ragcore.main``/``ragcore.worker`` wire ``configure_metrics`` at startup;
the retrieval pipeline, provider adapters, job worker, rate limiter and
content/index stores call the matching ``record_*`` method) -- this is not
a representative sample left for a future task to finish wiring.
"""

from __future__ import annotations

from opentelemetry import metrics as otel_metrics
from opentelemetry.metrics import MeterProvider as MeterProviderProtocol
from opentelemetry.sdk.metrics import MeterProvider as SdkMeterProvider
from opentelemetry.sdk.metrics.export import MetricReader
from opentelemetry.sdk.resources import Resource

from ragcore.platform.telemetry.attributes import safe_attributes

_SERVICE_NAME_KEY = "service.name"


def configure_metrics(*, service_name: str, reader: MetricReader) -> SdkMeterProvider:
    """Install one process-wide MeterProvider exporting through ``reader``.

    Returns the provider so it can be passed explicitly to
    :class:`TelemetryMetrics` rather than relying on OpenTelemetry's global
    provider (which the API only allows setting once per process -- fine
    for a real application's own single startup, but unusable for isolated
    per-test providers).
    """

    provider = SdkMeterProvider(
        resource=Resource.create({_SERVICE_NAME_KEY: service_name}), metric_readers=[reader]
    )
    otel_metrics.set_meter_provider(provider)
    return provider


class TelemetryMetrics:
    """Record the representative operational metric set through one meter."""

    def __init__(
        self, *, meter_provider: MeterProviderProtocol | None = None, meter_name: str = "ragcore"
    ) -> None:
        provider = (
            meter_provider if meter_provider is not None else otel_metrics.get_meter_provider()
        )
        meter = provider.get_meter(meter_name)
        self.request_duration_seconds = meter.create_histogram(
            "ragcore_request_duration_seconds",
            unit="s",
            description="HTTP request duration",
        )
        self.request_errors_total = meter.create_counter(
            "ragcore_request_errors_total",
            description="HTTP requests resulting in a server error or rate-limited status",
        )
        self.job_queue_depth = meter.create_up_down_counter(
            "ragcore_job_queue_depth",
            description="Number of jobs currently queued (enqueued minus claimed)",
        )
        self.job_age_seconds = meter.create_histogram(
            "ragcore_job_age_seconds",
            unit="s",
            description="Age of a job at the moment it is claimed by a worker",
        )
        self.qdrant_errors_total = meter.create_counter(
            "ragcore_qdrant_errors_total",
            description="Qdrant operation failures, by operation",
        )
        self.database_errors_total = meter.create_counter(
            "ragcore_database_errors_total",
            description="PostgreSQL operation failures, by operation",
        )
        self.provider_errors_total = meter.create_counter(
            "ragcore_provider_errors_total",
            description="Model provider operation failures, by provider",
        )
        self.provider_duration_seconds = meter.create_histogram(
            "ragcore_provider_duration_seconds",
            unit="s",
            description="Model provider call duration, by provider",
        )
        self.retrieval_duration_seconds = meter.create_histogram(
            "ragcore_retrieval_duration_seconds",
            unit="s",
            description="End-to-end retrieval pipeline duration",
        )
        self.retrieval_zero_result_total = meter.create_counter(
            "ragcore_retrieval_zero_result_total",
            description="Retrieval pipeline runs that returned no hits",
        )
        self.answerability_result_total = meter.create_counter(
            "ragcore_answerability_result_total",
            description="Context/answer requests, by answerability outcome",
        )
        self.ingestion_job_result_total = meter.create_counter(
            "ragcore_ingestion_job_result_total",
            description="Ingestion job outcomes, by result",
        )
        self.rate_limit_refusals_total = meter.create_counter(
            "ragcore_rate_limit_refusals_total",
            description="Requests rejected by the rate limiter, by operation",
        )

    def record_request(self, *, duration_seconds: float, status_code: int) -> None:
        attributes = safe_attributes({"status_code": status_code})
        self.request_duration_seconds.record(duration_seconds, attributes=attributes)
        if status_code >= 500 or status_code == 429:
            self.request_errors_total.add(1, attributes=attributes)

    def record_job_enqueued(self) -> None:
        self.job_queue_depth.add(1)

    def record_job_claimed(self, *, age_seconds: float) -> None:
        self.job_queue_depth.add(-1)
        self.job_age_seconds.record(age_seconds)

    def record_qdrant_error(self, *, operation: str) -> None:
        self.qdrant_errors_total.add(1, attributes=safe_attributes({"operation": operation}))

    def record_database_error(self, *, operation: str) -> None:
        self.database_errors_total.add(1, attributes=safe_attributes({"operation": operation}))

    def record_provider_error(self, *, provider: str) -> None:
        self.provider_errors_total.add(1, attributes=safe_attributes({"provider": provider}))

    def record_provider_duration(self, *, provider: str, duration_seconds: float) -> None:
        self.provider_duration_seconds.record(
            duration_seconds, attributes=safe_attributes({"provider": provider})
        )

    def record_retrieval(self, *, duration_seconds: float, zero_result: bool) -> None:
        self.retrieval_duration_seconds.record(duration_seconds)
        if zero_result:
            self.retrieval_zero_result_total.add(1)

    def record_answerability(self, *, result: str) -> None:
        self.answerability_result_total.add(1, attributes=safe_attributes({"result": result}))

    def record_ingestion_job_result(self, *, operation: str, result: str) -> None:
        self.ingestion_job_result_total.add(
            1, attributes=safe_attributes({"operation": operation, "result": result})
        )

    def record_rate_limit_refusal(self, *, operation: str) -> None:
        self.rate_limit_refusals_total.add(1, attributes=safe_attributes({"operation": operation}))


__all__ = ["TelemetryMetrics", "configure_metrics"]
