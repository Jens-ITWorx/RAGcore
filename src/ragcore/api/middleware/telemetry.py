"""HTTP request duration/status metrics plus a correlated trace span, per request.

Positioned nearer the router than ``RequestCorrelationMiddleware`` (so it can
read the ``request_id`` that middleware already attached to
``scope["state"]``, keeping the trace and the access log correlated by the
same id) and outside ``RateLimitMiddleware`` (so a 429 that middleware emits
is still recorded as this request's real status).
"""

from __future__ import annotations

import time

from opentelemetry.trace import TracerProvider
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ragcore.platform.telemetry import TelemetryMetrics, correlated_span


class TelemetryMiddleware:
    """Record HTTP request duration/status and open one correlated trace span."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        metrics: TelemetryMetrics,
        tracer_provider: TracerProvider | None = None,
    ) -> None:
        self.app = app
        self._metrics = metrics
        self._tracer_provider = tracer_provider

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        state = scope.get("state") or {}
        request_id = state.get("request_id") or "unknown"
        started = time.perf_counter()
        status_code = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
            await send(message)

        with correlated_span(
            "http_request",
            correlation_id=request_id,
            tracer_provider=self._tracer_provider,
            attributes={
                "http.method": scope.get("method", ""),
                "http.path": scope.get("path", ""),
            },
        ):
            try:
                await self.app(scope, receive, send_wrapper)
            finally:
                self._metrics.record_request(
                    duration_seconds=time.perf_counter() - started, status_code=status_code
                )


__all__ = ["TelemetryMiddleware"]
