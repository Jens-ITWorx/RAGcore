"""OpenTelemetry tracing and metrics with privacy-safe, correlated spans."""

from ragcore.platform.telemetry.attributes import AttributeValue, safe_attributes
from ragcore.platform.telemetry.bootstrap import TelemetryHandle, configure_telemetry
from ragcore.platform.telemetry.metrics import TelemetryMetrics, configure_metrics
from ragcore.platform.telemetry.tracing import (
    configure_tracing,
    correlated_span,
    trace_id_from_correlation_id,
)

__all__ = [
    "AttributeValue",
    "TelemetryHandle",
    "TelemetryMetrics",
    "configure_metrics",
    "configure_telemetry",
    "configure_tracing",
    "correlated_span",
    "safe_attributes",
    "trace_id_from_correlation_id",
]
