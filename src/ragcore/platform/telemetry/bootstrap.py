"""Process-wide OpenTelemetry bootstrap: opt-in, real OTLP/HTTP export.

Both the app and the worker call :func:`configure_telemetry` once at their own
startup. A disabled or unreachable collector must never block either process
from starting, so exporters are only ever constructed when
``RAGCORE_OTEL_ENABLED`` is explicitly set -- otherwise this returns a handle
whose :class:`~ragcore.platform.telemetry.metrics.TelemetryMetrics` records
against OpenTelemetry's own default (no-op) provider, so every instrumented
call site in this codebase can call it unconditionally.
"""

from __future__ import annotations

from dataclasses import dataclass

from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.trace import TracerProvider

from ragcore.config import Settings
from ragcore.platform.telemetry.metrics import TelemetryMetrics, configure_metrics
from ragcore.platform.telemetry.tracing import configure_tracing


@dataclass(frozen=True, slots=True)
class TelemetryHandle:
    """Owns whatever OTel providers this process started, if any."""

    metrics: TelemetryMetrics
    tracer_provider: TracerProvider | None
    meter_provider: MeterProvider | None

    def shutdown(self) -> None:
        if self.tracer_provider is not None:
            self.tracer_provider.shutdown()
        if self.meter_provider is not None:
            self.meter_provider.shutdown()


def configure_telemetry(settings: Settings, *, service_name: str) -> TelemetryHandle:
    if not settings.otel_enabled:
        return TelemetryHandle(
            metrics=TelemetryMetrics(), tracer_provider=None, meter_provider=None
        )

    base_url = settings.otel_exporter_endpoint.rstrip("/")
    tracer_provider = configure_tracing(
        service_name=service_name,
        exporter=OTLPSpanExporter(endpoint=f"{base_url}/v1/traces"),
    )
    meter_provider = configure_metrics(
        service_name=service_name,
        reader=PeriodicExportingMetricReader(
            OTLPMetricExporter(endpoint=f"{base_url}/v1/metrics")
        ),
    )
    return TelemetryHandle(
        metrics=TelemetryMetrics(meter_provider=meter_provider),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
    )


__all__ = ["TelemetryHandle", "configure_telemetry"]
