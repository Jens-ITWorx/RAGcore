"""Request/job-correlated tracing: one real OpenTelemetry trace end to end.

The API already assigns every request a stable correlation id
(``RequestCorrelationMiddleware``'s ``request_id``), and jobs already carry
their own correlation id through the worker and into audit events. Rather
than inventing a second correlation mechanism, :func:`correlated_span`
*derives* the OpenTelemetry trace id from that same existing id: hashing a
correlation id always produces the same 128-bit trace id, so a span opened
later from an entirely different component (a job worker processing
something an earlier API request enqueued) that is given the same
correlation id lands in the literal same trace -- not merely tagged with a
matching attribute that a human has to cross-reference by hand.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider as SdkTracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter
from opentelemetry.trace import (
    NonRecordingSpan,
    SpanContext,
    TraceFlags,
    TracerProvider,
    set_span_in_context,
)

from ragcore.platform.telemetry.attributes import safe_attributes

_SERVICE_NAME_KEY = "service.name"
_CORRELATION_SUFFIX = ":parent"


def configure_tracing(*, service_name: str, exporter: SpanExporter) -> SdkTracerProvider:
    """Install one process-wide TracerProvider exporting through ``exporter``.

    Returns the provider so the caller can ``shutdown()`` it (flushing any
    buffered spans) during application teardown, and so it can be passed
    explicitly to :func:`correlated_span` rather than relying on
    OpenTelemetry's global provider (which the API only allows setting
    once per process -- fine for a real application's own single startup,
    but unusable for isolated per-test providers).
    """

    provider = SdkTracerProvider(resource=Resource.create({_SERVICE_NAME_KEY: service_name}))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    return provider


def trace_id_from_correlation_id(correlation_id: str) -> int:
    """A stable, non-zero 128-bit OTel trace id derived from a correlation id."""

    if not correlation_id:
        raise ValueError("correlation_id must not be empty")
    digest = hashlib.sha256(correlation_id.encode("utf-8")).digest()
    trace_id = int.from_bytes(digest[:16], "big")
    return trace_id or 1  # OTel forbids an all-zero trace id


def _synthetic_parent_span_id(correlation_id: str) -> int:
    digest = hashlib.sha256((correlation_id + _CORRELATION_SUFFIX).encode("utf-8")).digest()
    span_id = int.from_bytes(digest[:8], "big")
    return span_id or 1  # OTel forbids an all-zero span id


@contextmanager
def correlated_span(
    name: str,
    *,
    correlation_id: str,
    tracer_provider: TracerProvider | None = None,
    tracer_name: str = "ragcore",
    attributes: Mapping[str, object] | None = None,
) -> Iterator[trace.Span]:
    """Open a span belonging to the one trace identified by ``correlation_id``.

    ``correlation_id`` itself is always set as the ``correlation_id``
    attribute (it is a safe, opaque identifier, never document/query
    content); everything else in ``attributes`` passes through
    :func:`~ragcore.platform.telemetry.attributes.safe_attributes` first.

    ``tracer_provider`` defaults to OpenTelemetry's global provider (what a
    real application installs once via :func:`configure_tracing`); pass one
    explicitly to use an isolated provider instead, e.g. in tests.
    """

    provider = tracer_provider if tracer_provider is not None else trace.get_tracer_provider()
    tracer = provider.get_tracer(tracer_name)
    remote_parent = SpanContext(
        trace_id=trace_id_from_correlation_id(correlation_id),
        span_id=_synthetic_parent_span_id(correlation_id),
        is_remote=True,
        trace_flags=TraceFlags(TraceFlags.SAMPLED),
    )
    parent_context = set_span_in_context(NonRecordingSpan(remote_parent))
    with tracer.start_as_current_span(name, context=parent_context) as span:
        span.set_attribute("correlation_id", correlation_id)
        for key, value in safe_attributes(attributes or {}).items():
            span.set_attribute(key, value)
        yield span


__all__ = ["configure_tracing", "correlated_span", "trace_id_from_correlation_id"]
