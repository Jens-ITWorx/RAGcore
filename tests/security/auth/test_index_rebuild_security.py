"""M11-02 negative tests: starting a rebuild needs a platform admin and a bound CSRF token.

A real signed session cookie drives the real ``SessionAuthenticationMiddleware``
and the real form-CSRF check, and the real ``IndexRebuildService`` decides;
only its stores are in-memory fakes. A refused request must never queue a job.
"""

from __future__ import annotations

import secrets
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from fastapi.testclient import TestClient

from ragcore.application.auth import SignedTokenCodec, encode_session
from ragcore.application.indexes.rebuild_job import IndexRebuildService
from ragcore.application.jobs.models import Job
from ragcore.domain.auth import Session
from ragcore.domain.control import DataPolicy, Role
from ragcore.domain.models import EmbeddingProfile, EmbeddingProvider
from ragcore.infrastructure.indexes.collections import collection_profile_for
from ragcore.main import create_app
from ragcore.web.auth.dependencies import SESSION_COOKIE_NAME
from ragcore.web.profiles.dependencies import get_index_rebuild_service

SECRET = b"2" * 32
WORKSPACE_ID = uuid4()


def _profile(version: str, digest: str) -> EmbeddingProfile:
    return EmbeddingProfile(
        id=uuid4(),
        profile="hybrid",
        version=version,
        provider=EmbeddingProvider.OLLAMA,
        model_identifier="nomic-embed-text:v1.5",
        model_digest=digest * 64,
        dimensions=4,
        context_limit=2048,
        tokenizer="cl100k",
        data_policy=DataPolicy.LOCAL_ONLY,
    )


ACTIVE = _profile("v1", "a")
CANDIDATE = _profile("v2", "b")


class Profiles:
    async def list(self) -> tuple[EmbeddingProfile, ...]:
        return (ACTIVE, CANDIDATE)

    async def get(self, profile_id: UUID) -> EmbeddingProfile | None:
        return {ACTIVE.id: ACTIVE, CANDIDATE.id: CANDIDATE}.get(profile_id)


class _Resolved:
    class selection:
        collection_name = "rag_dense_hybrid_v1"


class Selection:
    async def resolve_active(self) -> _Resolved:
        return _Resolved()


class Collections:
    async def collection_exists(self, profile: object) -> bool:
        return profile.collection_name == "rag_dense_hybrid_v1"  # type: ignore[attr-defined]


class History:
    async def list_recent(self, limit: int = 20) -> tuple[()]:
        return ()

    async def in_progress(self, alias_name: str, *, now: datetime) -> None:
        return None


class Jobs:
    def __init__(self) -> None:
        self.enqueued: list[dict[str, object]] = []

    async def enqueue(self, **values: object) -> Job:
        self.enqueued.append(values)
        return Job(
            id=values["job_id"],  # type: ignore[arg-type]
            workspace_id=values["workspace_id"],  # type: ignore[arg-type]
            job_key=str(values["idempotency_key"]),
            operation=str(values["operation"]),
            target_key=str(values["target_key"]),
            profile_version=str(values["profile_version"]),
        )


def _session(*, roles: frozenset[Role] = frozenset({Role.PLATFORM_ADMIN})) -> Session:
    now = datetime.now(UTC)
    return Session(
        id=uuid4(),
        subject="platform-operator@example.test",
        workspace_id=WORKSPACE_ID,
        issued_at=now,
        expires_at=now + timedelta(hours=1),
        csrf_token=secrets.token_urlsafe(32),
        roles=roles,
    )


def _client(session: Session) -> tuple[TestClient, Jobs]:
    jobs = Jobs()
    service = IndexRebuildService(
        profiles=Profiles(),
        selection=Selection(),
        collections=Collections(),
        history=History(),
        jobs=jobs,
        collection_for=collection_profile_for,
    )
    app = create_app()
    codec = SignedTokenCodec(secret=SECRET)
    app.state.auth_session_codec = codec
    app.dependency_overrides[get_index_rebuild_service] = lambda: service
    client = TestClient(app, raise_server_exceptions=False, follow_redirects=False)
    client.cookies.set(SESSION_COOKIE_NAME, encode_session(session, codec=codec))
    return client, jobs


def _form(token: str | None, **overrides: str) -> dict[str, str]:
    data = {
        "embedding_profile_id": str(CANDIDATE.id),
        "request_id": str(uuid4()),
        **overrides,
    }
    if token is not None:
        data["csrf_token"] = token
    return data


def test_platform_admin_with_the_sessions_token_queues_exactly_one_job() -> None:
    session = _session()
    client, jobs = _client(session)
    response = client.post("/admin/profiles/rebuilds", data=_form(session.csrf_token))
    assert response.status_code == 303
    assert len(jobs.enqueued) == 1
    assert jobs.enqueued[0]["workspace_id"] == WORKSPACE_ID


def test_missing_csrf_token_is_rejected_without_queueing() -> None:
    client, jobs = _client(_session())
    assert client.post("/admin/profiles/rebuilds", data=_form(None)).status_code == 403
    assert jobs.enqueued == []


def test_forged_csrf_token_is_rejected() -> None:
    client, jobs = _client(_session())
    response = client.post("/admin/profiles/rebuilds", data=_form(secrets.token_urlsafe(32)))
    assert response.status_code == 403
    assert jobs.enqueued == []


def test_csrf_token_of_another_session_is_rejected() -> None:
    client, jobs = _client(_session())
    other = _session()
    response = client.post("/admin/profiles/rebuilds", data=_form(other.csrf_token))
    assert response.status_code == 403
    assert jobs.enqueued == []


def test_valid_token_without_the_platform_admin_role_is_forbidden() -> None:
    for role in (Role.WORKSPACE_ADMIN, Role.EDITOR, Role.AUDITOR):
        session = _session(roles=frozenset({role}))
        client, jobs = _client(session)
        response = client.post("/admin/profiles/rebuilds", data=_form(session.csrf_token))
        assert response.status_code == 403, role
        assert jobs.enqueued == []


def test_the_active_collection_cannot_be_targeted_even_with_a_forged_form() -> None:
    session = _session()
    client, jobs = _client(session)
    response = client.post(
        "/admin/profiles/rebuilds",
        data=_form(session.csrf_token, embedding_profile_id=str(ACTIVE.id)),
    )
    assert response.status_code == 409
    assert jobs.enqueued == []


def test_page_renders_the_sessions_csrf_token() -> None:
    session = _session()
    client, _ = _client(session)
    response = client.get("/admin/profiles/rebuilds")
    assert response.status_code == 200
    assert f'name="csrf_token" value="{session.csrf_token}"' in response.text
