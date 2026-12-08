"""System gate: the operations console against real PostgreSQL, two tenants.

Everything below the HTTP client is the deployed thing: the real FastAPI
application (`create_app`, its middleware stack and routes), the real
`PostgresJobRepository`, the real `PostgresSourceRegistry` for job source-name
enrichment, and a real PostgreSQL database. The one substitution is
authentication -- `get_principal` is overridden so the test can be two
different operators without standing up OIDC -- which is exactly the boundary
under test: given a correctly authenticated principal, what may they see and
change?

The composed proof, in one run:

* workspace A's admin lists jobs and sees only A's, with A's counters;
* A's admin opening B's job is denied, and the response contains none of B's
  metadata (filename, source id, source name, failure code);
* A's admin retrying B's job is denied, and B's row is afterwards unchanged in
  the database -- status, attempt count, availability and lease all identical;
* B's own admin can still retry B's job, so the refusal above was scoping and
  not a broken feature;
* a legacy job with no owner is invisible and immutable for both of them;
* the platform administrator sees all three and may act on them.
"""

from __future__ import annotations

import asyncio
import sys
from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.api.v1.control.dependencies import get_principal
from ragcore.application.jobs import Job, JobStatus
from ragcore.config import Settings
from ragcore.domain.authorization import Principal, PrincipalType
from ragcore.domain.control import Role
from ragcore.infrastructure.database import create_database_engine, create_session_factory
from ragcore.infrastructure.database.jobs import PostgresJobRepository
from ragcore.main import create_app

pytestmark = [pytest.mark.integration, pytest.mark.security]

WORKSPACE_A = uuid4()
WORKSPACE_B = uuid4()
SPACE_A = uuid4()
SPACE_B = uuid4()
SOURCE_A = uuid4()
SOURCE_B = uuid4()


@pytest.fixture(scope="session")
def event_loop_policy() -> asyncio.AbstractEventLoopPolicy:
    if sys.platform == "win32":
        return asyncio.WindowsSelectorEventLoopPolicy()
    return asyncio.get_event_loop_policy()


async def _empty_the_queue(factory: async_sessionmaker[AsyncSession]) -> None:
    """Leave ``jobs.jobs`` as this test found it --- before *and* after.

    The queue is one shared table, and the ingestion and system gates later
    in a full run drive a real ``JobWorker``, which claims the oldest
    *available* job in it. A leftover fixture job is therefore claimed instead
    of theirs, and they fail for a reason that has nothing to do with what
    they test.
    """

    async with factory() as session:
        await session.execute(text("TRUNCATE jobs.events, jobs.attempts, jobs.jobs CASCADE"))
        await session.commit()


@pytest_asyncio.fixture
async def factory() -> async_sessionmaker[AsyncSession]:
    engine = create_database_engine(Settings(env="test"))
    session_factory = create_session_factory(engine)
    await _empty_the_queue(session_factory)
    try:
        yield session_factory
    finally:
        await _empty_the_queue(session_factory)
        await engine.dispose()


def _job(workspace_id: UUID, space_id: UUID, source_id: UUID, name: str, key: str) -> Job:
    return Job(
        id=uuid4(),
        workspace_id=workspace_id,
        job_key=key,
        operation="ingest_upload",
        target_key=f"blob:{key}",
        profile_version="upload-v1",
        payload={
            "original_name": name,
            "source_id": str(source_id),
            "space_id": str(space_id),
            "workspace_id": str(workspace_id),
            "media_type": "text/markdown",
        },
        available_at=datetime.now(UTC),
        trace_id=f"trace-{key}",
    )


async def _make_terminal(factory: async_sessionmaker[AsyncSession], job_id: UUID) -> None:
    """Put a job in the one state the Control Plane offers Retry for."""

    async with factory() as session, session.begin():
        await session.execute(
            text(
                "UPDATE jobs.jobs SET status = 'terminal', attempt_count = 3, "
                "last_error_code = 'retryable_error', "
                "last_error_details = CAST(:details AS json) WHERE id = :id"
            ),
            {
                "id": job_id,
                "details": f'{{"failure_code": "embedding_failed_{job_id.hex[:8]}"}}',
            },
        )


async def _plant_legacy(factory: async_sessionmaker[AsyncSession]) -> UUID:
    job_id = uuid4()
    now = datetime.now(UTC)
    async with factory() as session, session.begin():
        await session.execute(
            text(
                """
                INSERT INTO jobs.jobs (id, job_key, operation, target_key, profile_version,
                                       payload, status, available_at, max_attempts,
                                       attempt_count, trace_id, last_error_code,
                                       last_error_details, created_at, updated_at)
                VALUES (:id, 'legacy-gate', 'ingest_upload', 'blob:legacy', 'upload-v1',
                        CAST(:payload AS json), 'terminal', :now, 3, 3, 'trace-legacy',
                        'retryable_error', CAST('{}' AS json), :now, :now)
                """
            ),
            {
                "id": job_id,
                "payload": f'{{"original_name": "legacy-unowned.md", '
                f'"workspace_id": "{WORKSPACE_A}"}}',
                "now": now,
            },
        )
    return job_id


async def _row(factory: async_sessionmaker[AsyncSession], job_id: UUID) -> tuple[object, ...]:
    async with factory() as session:
        row = (
            await session.execute(
                text(
                    "SELECT status, attempt_count, available_at, updated_at, leased_by, "
                    "lease_until FROM jobs.jobs WHERE id = :id"
                ),
                {"id": job_id},
            )
        ).one()
    return tuple(row)


def _client(
    factory: async_sessionmaker[AsyncSession], workspace_id: UUID, role: Role
) -> TestClient:
    app = create_app()
    principal = Principal(uuid4(), workspace_id, PrincipalType.HUMAN, frozenset({role}))
    app.dependency_overrides[get_principal] = lambda: principal
    app.state.job_repository = PostgresJobRepository(factory)
    app.state.session_factory = factory
    return TestClient(app)


async def test_cross_workspace_operations_gate(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    repository = PostgresJobRepository(factory)
    a1 = await repository.enqueue(_job(WORKSPACE_A, SPACE_A, SOURCE_A, "alpha-one.md", "a1"))
    a2 = await repository.enqueue(_job(WORKSPACE_A, SPACE_A, SOURCE_A, "alpha-two.md", "a2"))
    b1 = await repository.enqueue(_job(WORKSPACE_B, SPACE_B, SOURCE_B, "bravo-secret.md", "b1"))
    await _make_terminal(factory, a1.id)
    await _make_terminal(factory, b1.id)
    legacy_id = await _plant_legacy(factory)

    admin_a = _client(factory, WORKSPACE_A, Role.WORKSPACE_ADMIN)
    admin_b = _client(factory, WORKSPACE_B, Role.WORKSPACE_ADMIN)
    auditor_a = _client(factory, WORKSPACE_A, Role.AUDITOR)
    platform = _client(factory, WORKSPACE_A, Role.PLATFORM_ADMIN)

    # -- listing -----------------------------------------------------------
    listing = admin_a.get("/admin/jobs")
    assert listing.status_code == 200
    assert "alpha-one.md" in listing.text and "alpha-two.md" in listing.text
    for secret in ("bravo-secret.md", str(b1.id), str(SOURCE_B), "legacy-unowned.md"):
        assert secret not in listing.text
    assert "This workspace" in listing.text

    # -- detail ------------------------------------------------------------
    assert admin_a.get(f"/admin/jobs/{a1.id}").status_code == 200
    denied = admin_a.get(f"/admin/jobs/{b1.id}")
    assert denied.status_code == 404
    for secret in ("bravo-secret.md", str(SOURCE_B), "embedding_failed"):
        assert secret not in denied.text

    # -- mutation ----------------------------------------------------------
    before = await _row(factory, b1.id)
    refused = admin_a.post(f"/admin/jobs/{b1.id}/retry", follow_redirects=False)
    assert refused.status_code == 404
    assert await _row(factory, b1.id) == before, "a refused retry must not touch the job"

    # ...and B's own admin can still recover it.
    allowed = admin_b.post(f"/admin/jobs/{b1.id}/retry", follow_redirects=False)
    assert allowed.status_code == 303
    async with factory() as session:
        status = (
            await session.execute(
                text("SELECT status FROM jobs.jobs WHERE id = :id"), {"id": b1.id}
            )
        ).scalar_one()
    assert status == JobStatus.READY.value

    # -- auditor is read-only ---------------------------------------------
    assert auditor_a.get("/admin/jobs").status_code == 200
    assert auditor_a.post(f"/admin/jobs/{a1.id}/retry").status_code == 403

    # -- legacy job fails closed for both tenants -------------------------
    legacy_before = await _row(factory, legacy_id)
    for client in (admin_a, admin_b):
        assert client.get(f"/admin/jobs/{legacy_id}").status_code == 404
        retry = client.post(f"/admin/jobs/{legacy_id}/retry", follow_redirects=False)
        assert retry.status_code == 404
    assert await _row(factory, legacy_id) == legacy_before

    # -- platform admin keeps global operations ---------------------------
    global_listing = platform.get("/admin/jobs")
    assert global_listing.status_code == 200
    for expected in ("alpha-one.md", "bravo-secret.md", "legacy-unowned.md", "All workspaces"):
        assert expected in global_listing.text
    assert platform.get(f"/admin/jobs/{legacy_id}").status_code == 200
    assert (
        platform.post(f"/admin/jobs/{legacy_id}/retry", follow_redirects=False).status_code == 303
    )
    assert a2.workspace_id == WORKSPACE_A
