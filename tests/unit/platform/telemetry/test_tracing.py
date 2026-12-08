"""correlated_span: one real OpenTelemetry trace across separate components."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from ragcore.platform.telemetry import correlated_span, trace_id_from_correlation_id


@pytest.fixture
def tracing() -> Iterator[tuple[TracerProvider, InMemorySpanExporter]]:
    """A fresh, isolated TracerProvider per test.

    OpenTelemetry's global provider may only be set once per process, so
    each test gets its own explicit provider passed to ``correlated_span``
    rather than fighting over global state.
    """

    span_exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    yield provider, span_exporter


def test_trace_id_is_deterministic_for_the_same_correlation_id() -> None:
    assert trace_id_from_correlation_id("req-123") == trace_id_from_correlation_id("req-123")


def test_trace_id_differs_for_different_correlation_ids() -> None:
    assert trace_id_from_correlation_id("req-123") != trace_id_from_correlation_id("req-456")


def test_trace_id_is_never_zero() -> None:
    assert trace_id_from_correlation_id("x") != 0


def test_empty_correlation_id_is_rejected() -> None:
    with pytest.raises(ValueError, match="correlation_id"):
        trace_id_from_correlation_id("")


def test_two_spans_from_different_components_share_one_trace(
    tracing: tuple[TracerProvider, InMemorySpanExporter],
) -> None:
    """The core acceptance proof: an "API request" span and a later "job
    processing" span, opened independently with the same correlation id,
    land in the literal same OpenTelemetry trace -- not just a matching
    attribute a human has to notice.
    """

    provider, exporter = tracing
    correlation_id = "req-shared-across-request-and-job"

    with correlated_span(
        "api.handle_request", correlation_id=correlation_id, tracer_provider=provider
    ):
        pass

    with correlated_span("job.process", correlation_id=correlation_id, tracer_provider=provider):
        pass

    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    trace_ids = {span.context.trace_id for span in spans}
    assert len(trace_ids) == 1
    assert trace_ids.pop() == trace_id_from_correlation_id(correlation_id)


def test_spans_from_different_correlation_ids_are_in_different_traces(
    tracing: tuple[TracerProvider, InMemorySpanExporter],
) -> None:
    provider, exporter = tracing
    with correlated_span("api.handle_request", correlation_id="req-1", tracer_provider=provider):
        pass
    with correlated_span("api.handle_request", correlation_id="req-2", tracer_provider=provider):
        pass

    spans = exporter.get_finished_spans()
    trace_ids = {span.context.trace_id for span in spans}
    assert len(trace_ids) == 2


def test_correlation_id_is_always_set_as_a_safe_attribute(
    tracing: tuple[TracerProvider, InMemorySpanExporter],
) -> None:
    provider, exporter = tracing
    with correlated_span("api.handle_request", correlation_id="req-999", tracer_provider=provider):
        pass

    (span,) = exporter.get_finished_spans()
    assert span.attributes["correlation_id"] == "req-999"


def test_sensitive_attributes_are_dropped_before_reaching_the_span(
    tracing: tuple[TracerProvider, InMemorySpanExporter],
) -> None:
    provider, exporter = tracing
    with correlated_span(
        "api.handle_request",
        correlation_id="req-1",
        tracer_provider=provider,
        attributes={"query": "sensitive text", "duration_ms": 42},
    ):
        pass

    (span,) = exporter.get_finished_spans()
    assert "query" not in span.attributes
    assert span.attributes["duration_ms"] == 42


def test_an_exception_inside_the_span_is_recorded_and_reraised(
    tracing: tuple[TracerProvider, InMemorySpanExporter],
) -> None:
    provider, exporter = tracing
    with (
        pytest.raises(RuntimeError, match="boom"),
        correlated_span("api.handle_request", correlation_id="req-1", tracer_provider=provider),
    ):
        raise RuntimeError("boom")

    (span,) = exporter.get_finished_spans()
    assert span.status.status_code == trace.StatusCode.ERROR
    assert any(event.name == "exception" for event in span.events)
