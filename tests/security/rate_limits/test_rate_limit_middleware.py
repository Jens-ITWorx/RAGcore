"""RateLimitMiddleware: operation-scoped limits that survive an alternate endpoint."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from ragcore.api.middleware import RateLimitMiddleware
from ragcore.application.audit import AuditEventService
from ragcore.application.limits import RateLimitRegistry, RateLimitRule
from ragcore.application.limits.rate_limiter import RateLimiter


class _NullAuditRepository:
    async def append(self, event: object) -> None:  # pragma: no cover -- unused here
        raise AssertionError("no admin overrides are exercised in these tests")

    async def list_events(self, *args: object, **kwargs: object) -> tuple[object, ...]:
        return ()


def _fixed_subject(request: Request) -> str:
    return request.headers.get("x-test-subject", "anonymous")


def _app(*, rules: dict[str, RateLimitRule]) -> tuple[FastAPI, RateLimiter]:
    audit = AuditEventService(_NullAuditRepository(), clock=lambda: datetime.now(UTC))
    registry = RateLimitRegistry(default_rules=rules, audit=audit)
    limiter = RateLimiter(registry=registry)

    app = FastAPI()

    @app.get("/v1/search", name="search")
    async def search_route() -> dict[str, str]:
        return {"endpoint": "search"}

    @app.get("/v1/search-alias", name="search_alias")
    async def search_alias_route() -> dict[str, str]:
        return {"endpoint": "search_alias"}

    @app.get("/v1/context", name="context")
    async def context_route() -> dict[str, str]:
        return {"endpoint": "context"}

    app.add_middleware(
        RateLimitMiddleware,
        limiter=limiter,
        route_operations={
            "search": "search_operation",
            "search_alias": "search_operation",
            "context": "context_operation",
        },
        subject_resolver=_fixed_subject,
    )
    return app, limiter


def test_limit_cannot_be_bypassed_by_an_alternate_endpoint_for_the_same_operation() -> None:
    app, _ = _app(rules={"search_operation": RateLimitRule(max_requests=2, window_seconds=60)})
    client = TestClient(app)
    headers = {"x-test-subject": "alice"}

    assert client.get("/v1/search", headers=headers).status_code == 200
    assert client.get("/v1/search-alias", headers=headers).status_code == 200
    # A third call to a *different* route mapped to the *same* operation
    # still hits the shared budget -- the limit cannot be dodged by calling
    # whichever endpoint happens to still have quota left.
    response = client.get("/v1/search", headers=headers)
    assert response.status_code == 429


def test_a_429_carries_a_retry_after_header_and_a_stable_json_body() -> None:
    app, _ = _app(rules={"search_operation": RateLimitRule(max_requests=1, window_seconds=60)})
    client = TestClient(app)
    headers = {"x-test-subject": "alice"}

    client.get("/v1/search", headers=headers)
    response = client.get("/v1/search", headers=headers)

    assert response.status_code == 429
    assert "retry-after" in response.headers
    assert int(response.headers["retry-after"]) >= 1
    body = response.json()
    assert body["code"] == "RATE_LIMITED"
    assert body["status"] == 429
    assert body["retry_after_seconds"] >= 1


def test_unrelated_operations_are_not_affected_by_an_exhausted_budget() -> None:
    app, _ = _app(
        rules={
            "search_operation": RateLimitRule(max_requests=1, window_seconds=60),
            "context_operation": RateLimitRule(max_requests=1, window_seconds=60),
        }
    )
    client = TestClient(app)
    headers = {"x-test-subject": "alice"}

    client.get("/v1/search", headers=headers)
    assert client.get("/v1/search", headers=headers).status_code == 429
    # The context operation has its own, independent budget.
    assert client.get("/v1/context", headers=headers).status_code == 200


def test_different_subjects_have_independent_budgets_through_the_middleware() -> None:
    app, _ = _app(rules={"search_operation": RateLimitRule(max_requests=1, window_seconds=60)})
    client = TestClient(app)

    assert client.get("/v1/search", headers={"x-test-subject": "alice"}).status_code == 200
    assert client.get("/v1/search", headers={"x-test-subject": "alice"}).status_code == 429
    assert client.get("/v1/search", headers={"x-test-subject": "bob"}).status_code == 200


def test_a_route_with_no_configured_operation_is_never_rate_limited() -> None:
    app, _ = _app(rules={"search_operation": RateLimitRule(max_requests=1, window_seconds=60)})

    @app.get("/unmapped")
    async def unmapped_route() -> dict[str, str]:
        return {"ok": "true"}

    client = TestClient(app)
    for _ in range(5):
        assert client.get("/unmapped").status_code == 200
