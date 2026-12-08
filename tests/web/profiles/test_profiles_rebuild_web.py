"""/admin/profiles/rebuilds: start and observe an authoritative shadow rebuild."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID, uuid4

from fastapi.testclient import TestClient

from ragcore.api.v1.control.dependencies import get_principal
from ragcore.application.indexes import (
    IndexOperationRecord,
    IndexOperationStatus,
    IndexOperationStep,
)
from ragcore.application.indexes.rebuild_job import (
    INDEX_REBUILD_OPERATION,
    IndexRebuildRefused,
    RebuildCandidate,
    RebuildOverview,
)
from ragcore.application.jobs.models import Job
from ragcore.domain.authorization import Principal, PrincipalType
from ragcore.domain.control import Role
from ragcore.main import create_app
from ragcore.web.auth.dependencies import get_current_session
from ragcore.web.profiles.dependencies import get_index_rebuild_service, require_profiles_csrf

WORKSPACE_ID = uuid4()
NOW = datetime(2026, 10, 22, 12, tzinfo=UTC)
CANDIDATE_ID = uuid4()


def _principal(role: Role = Role.PLATFORM_ADMIN) -> Principal:
    return Principal(uuid4(), WORKSPACE_ID, PrincipalType.HUMAN, frozenset({role}))


def _overview() -> RebuildOverview:
    return RebuildOverview(
        active_collection="rag_dense_hybrid_v1",
        candidates=(
            RebuildCandidate(
                embedding_profile_id=uuid4(),
                profile="hybrid",
                version="v1",
                provider="ollama",
                model_identifier="nomic-embed-text:v1.5",
                model_digest="a" * 64,
                collection_name="rag_dense_hybrid_v1",
                is_active=True,
                collection_exists=True,
            ),
            RebuildCandidate(
                embedding_profile_id=CANDIDATE_ID,
                profile="hybrid",
                version="v2",
                provider="ollama",
                model_identifier="nomic-embed-text:v2",
                model_digest="b" * 64,
                collection_name="rag_dense_hybrid_v2",
                is_active=False,
                collection_exists=False,
            ),
        ),
        operations=(
            IndexOperationRecord(
                id=uuid4(),
                alias_name="rag_dense_hybrid_active",
                operation="prepare",
                collection_name="rag_dense_hybrid_v3",
                status=IndexOperationStatus.FAILED_COMPENSATED,
                previous_collection="rag_dense_hybrid_v1",
                steps=(IndexOperationStep(step="created_shadow", at=NOW, details={}),),
                started_at=NOW,
                finished_at=NOW,
                error_code="build_failed",
            ),
        ),
    )


class StubRebuildService:
    def __init__(self, error: IndexRebuildRefused | None = None) -> None:
        self.error = error
        self.requests: list[tuple[UUID, UUID]] = []

    async def overview(self, principal: Principal) -> RebuildOverview:
        if Role.PLATFORM_ADMIN not in principal.roles:
            raise IndexRebuildRefused("forbidden", "Only platform administrators may rebuild.")
        return _overview()

    async def request(
        self, principal: Principal, *, embedding_profile_id: UUID, request_id: UUID
    ) -> Job:
        if Role.PLATFORM_ADMIN not in principal.roles:
            raise IndexRebuildRefused("forbidden", "Only platform administrators may rebuild.")
        if self.error is not None:
            raise self.error
        self.requests.append((embedding_profile_id, request_id))
        return Job(
            id=uuid4(),
            job_key="k",
            operation=INDEX_REBUILD_OPERATION,
            target_key="demo",
            profile_version="v2",
            workspace_id=WORKSPACE_ID,
        )


def _client(
    service: StubRebuildService, principal: Principal | None, *, csrf_ok: bool = True
) -> TestClient:
    app = create_app()
    if principal is not None:
        app.dependency_overrides[get_principal] = lambda: principal
    app.dependency_overrides[get_index_rebuild_service] = lambda: service
    if csrf_ok:
        app.dependency_overrides[require_profiles_csrf] = lambda: None
    return TestClient(app, raise_server_exceptions=False, follow_redirects=False)


def _form(**values: str) -> dict[str, str]:
    return {
        "embedding_profile_id": str(CANDIDATE_ID),
        "request_id": str(uuid4()),
        "csrf_token": "token",
        **values,
    }


def test_platform_admin_sees_candidates_operations_and_a_guarded_form() -> None:
    response = _client(StubRebuildService(), _principal()).get("/admin/profiles/rebuilds")
    assert response.status_code == 200
    body = response.text
    assert "rag_dense_hybrid_v1" in body and "rag_dense_hybrid_v2" in body
    assert "failed_compensated" in body and "build_failed" in body
    assert "created_shadow" in body
    assert 'name="csrf_token"' in body
    assert 'name="request_id"' in body
    assert f'value="{CANDIDATE_ID}"' in body
    # The active collection is never offered for a rebuild.
    assert body.count('name="embedding_profile_id"') == 1


def test_non_platform_admin_is_forbidden() -> None:
    client = _client(StubRebuildService(), _principal(Role.WORKSPACE_ADMIN))
    assert client.get("/admin/profiles/rebuilds").status_code == 403
    service = StubRebuildService()
    client = _client(service, _principal(Role.WORKSPACE_ADMIN))
    assert client.post("/admin/profiles/rebuilds", data=_form()).status_code == 403
    assert service.requests == []


def test_unauthenticated_requests_are_rejected() -> None:
    client = _client(StubRebuildService(), None)
    assert client.get("/admin/profiles/rebuilds").status_code in {303, 401}
    assert client.post("/admin/profiles/rebuilds", data=_form()).status_code in {401, 403}


def test_post_without_a_valid_csrf_token_is_rejected() -> None:
    # No browser session to bind the token to (the real-session cases are in
    # tests/security/auth/test_index_rebuild_security.py).
    service = StubRebuildService()
    client = _client(service, _principal(), csrf_ok=False)
    client.app.dependency_overrides[get_current_session] = lambda: None  # type: ignore[attr-defined]
    response = client.post("/admin/profiles/rebuilds", data=_form())
    assert response.status_code == 403
    assert service.requests == []


def test_post_queues_the_rebuild_and_redirects_to_the_overview() -> None:
    service = StubRebuildService()
    request_id = uuid4()
    response = _client(service, _principal()).post(
        "/admin/profiles/rebuilds", data=_form(request_id=str(request_id))
    )
    assert response.status_code == 303
    assert response.headers["location"].startswith("/admin/profiles/rebuilds?queued=")
    assert service.requests == [(CANDIDATE_ID, request_id)]


def test_malformed_identifiers_are_rejected_without_queueing() -> None:
    service = StubRebuildService()
    client = _client(service, _principal())
    for form in (_form(embedding_profile_id="nope"), _form(request_id="nope")):
        assert client.post("/admin/profiles/rebuilds", data=form).status_code == 422
    assert service.requests == []


def test_refusals_map_to_stable_statuses() -> None:
    for code, status in (
        ("profile_not_found", 404),
        ("target_is_active", 409),
        ("target_collection_exists", 409),
        ("rebuild_in_progress", 409),
        ("selection_unavailable", 409),
    ):
        service = StubRebuildService(IndexRebuildRefused(code, f"refused: {code}"))
        response = _client(service, _principal()).post("/admin/profiles/rebuilds", data=_form())
        assert response.status_code == status, code
        assert f"refused: {code}" in response.text


def test_the_page_is_unavailable_without_the_rebuild_service() -> None:
    app = create_app()
    app.dependency_overrides[get_principal] = _principal
    app.state.index_rebuild_service = None
    client = TestClient(app, raise_server_exceptions=False)
    assert client.get("/admin/profiles/rebuilds").status_code == 503
