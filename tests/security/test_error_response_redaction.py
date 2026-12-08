"""M6-07: unhandled exceptions must never leak secrets or tracebacks to the client.

Structured logging already redacts secrets in log output (see
tests/unit/test_config.py, tests/integration/audit/test_audit_events.py).
This proves the client-facing HTTP response side of the same guarantee: no
exception_handler in main.py registers a generic Exception -> traceback
responder, so an unhandled error should fall through to Starlette's default
production-safe (non-debug) handler. Verified directly rather than assumed.
"""

from __future__ import annotations

from uuid import uuid4

from fastapi.testclient import TestClient

from ragcore.api.v1.search.dependencies import get_search_application, get_search_principal
from ragcore.domain.authorization import Principal, PrincipalType
from ragcore.domain.control import Role
from ragcore.main import create_app

FAKE_SECRET_MARKERS = (
    "sk-live-not-a-real-secret-1234567890",
    "db_password=hunter2-not-a-real-password",
    "RAGCORE_SECRET_KEY",
)


class _ExplodingSearchService:
    async def search(self, *_args: object, **_kwargs: object) -> object:
        raise RuntimeError(
            "boom while calling postgresql://ragcore:hunter2-not-a-real-password@"
            "internal-db.example:5432/ragcore -- sk-live-not-a-real-secret-1234567890"
        )


def test_unhandled_exception_response_never_leaks_secrets_or_a_traceback() -> None:
    principal = Principal(
        id=uuid4(), workspace_id=uuid4(), principal_type=PrincipalType.HUMAN,
        roles=frozenset({Role.VIEWER}),
    )
    api = create_app()
    api.dependency_overrides[get_search_principal] = lambda: principal
    api.dependency_overrides[get_search_application] = lambda: _ExplodingSearchService()

    response = TestClient(api, raise_server_exceptions=False).post(
        "/v1/search", json={"query": "test"}
    )

    assert response.status_code == 500
    body = response.text
    for marker in FAKE_SECRET_MARKERS:
        assert marker not in body, f"response leaked a secret-shaped marker: {marker}"
    assert "Traceback" not in body
    assert "runtime_error" not in body.lower() or "RuntimeError" not in body
    assert ".py" not in body
