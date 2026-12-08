"""ASGI rate-limiting middleware: bounded by operation, not by literal path.

Resolves which concrete route a request matches the same way Starlette's
own router would (``route.matches(scope)``), then looks up the canonical
*operation* that route represents via a caller-supplied ``route_operations``
mapping keyed by route name. Two different route names mapped to the same
operation therefore always draw from the same rate-limit budget -- calling
an alternate endpoint that performs the same effective action cannot
bypass the limit, because the limiter never sees the path at all.

Mirrors ``RequestCorrelationMiddleware``'s raw-ASGI style (not
``BaseHTTPMiddleware``) and its ``ProblemDetails``-shaped JSON error body,
so a 429 here looks exactly like every other stable API error in this
codebase, plus the standard ``Retry-After`` header.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from math import ceil
from typing import cast

from starlette.requests import Request
from starlette.routing import BaseRoute, Match
from starlette.types import ASGIApp, Receive, Scope, Send

from ragcore.application.limits.models import RateLimitExceededError
from ragcore.application.limits.rate_limiter import RateLimiter
from ragcore.platform.telemetry import TelemetryMetrics

SubjectResolver = Callable[[Request], str]


def _default_subject_resolver(request: Request) -> str:
    principal = getattr(request.state, "principal", None)
    principal_id = getattr(principal, "id", None)
    if principal_id is not None:
        return str(principal_id)
    client = request.client
    return client.host if client is not None else "unknown"


class RateLimitMiddleware:
    """Enforce a :class:`RateLimiter` per (resolved subject, operation)."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        limiter: RateLimiter,
        route_operations: Mapping[str, str],
        subject_resolver: SubjectResolver = _default_subject_resolver,
        metrics: TelemetryMetrics | None = None,
    ) -> None:
        self.app = app
        self._limiter = limiter
        self._route_operations = dict(route_operations)
        self._subject_resolver = subject_resolver
        self._metrics = metrics if metrics is not None else TelemetryMetrics()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        operation = self._resolve_operation(scope)
        if operation is not None:
            request = Request(scope, receive)
            subject = self._subject_resolver(request)
            try:
                self._limiter.check(subject=subject, operation=operation)
            except RateLimitExceededError as error:
                self._metrics.record_rate_limit_refusal(operation=operation)
                await _send_rate_limited(send, error.retry_after_seconds)
                return

        await self.app(scope, receive, send)

    def _resolve_operation(self, scope: Scope) -> str | None:
        app = scope.get("app")
        routes = getattr(getattr(app, "router", None), "routes", None)
        if not routes:
            return None
        for route in _flatten_routes(routes):
            match, _ = route.matches(scope)
            if match is Match.FULL:
                name = getattr(route, "name", None)
                return self._route_operations.get(name) if name is not None else None
        return None


def _flatten_routes(routes: Iterable[object]) -> list[BaseRoute]:
    """Expand router wrappers down to concrete named routes.

    FastAPI >= 0.141 keeps each ``include_router`` as one nameless
    ``_IncludedRouter`` entry in ``app.router.routes`` instead of flattening
    the individual ``APIRoute``s. Matching only the top level then resolves
    *no* operation for any included route — which would silently disable
    rate limiting for the entire API. Descend through ``original_router``
    (and plain ``routes`` containers) so every concrete route is matchable;
    on older FastAPI versions this is a pass-through.
    """

    flattened: list[BaseRoute] = []
    for route in routes:
        inner = getattr(route, "original_router", None)
        inner_routes = getattr(inner, "routes", None)
        if inner_routes:
            flattened.extend(_flatten_routes(inner_routes))
            continue
        flattened.append(cast("BaseRoute", route))
    return flattened


async def _send_rate_limited(send: Send, retry_after_seconds: float) -> None:
    retry_after = max(1, ceil(retry_after_seconds))
    body = json.dumps(
        {
            "type": "https://ragcore.example.test/problems/rate_limited",
            "title": "Too many requests",
            "status": 429,
            "code": "RATE_LIMITED",
            "detail": "The rate limit for this operation was exceeded.",
            "retry_after_seconds": retry_after,
        },
        separators=(",", ":"),
    ).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": 429,
            "headers": [
                (b"content-type", b"application/problem+json"),
                (b"content-length", str(len(body)).encode("ascii")),
                (b"retry-after", str(retry_after).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


__all__ = ["RateLimitMiddleware", "SubjectResolver"]
