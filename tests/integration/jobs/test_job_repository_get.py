"""Real Postgres coverage for ``JobRepository.get`` -- the read side ``GET
/v1/jobs/{job_id}`` needs so ``POST /v1/uploads``'s ``status_url`` resolves
instead of 404ing."""

from __future__ import annotations

import asyncio
import sys
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.application.jobs.models import Job
from ragcore.config import Settings
from ragcore.infrastructure.database import create_database_engine, create_session_factory
from ragcore.infrastructure.database.jobs import PostgresJobRepository

pytestmark = pytest.mark.integration


@pytest.fixture(scope="session")
def event_loop_policy() -> asyncio.AbstractEventLoopPolicy:
    if sys.platform == "win32":
        return asyncio.WindowsSelectorEventLoopPolicy()
    return asyncio.get_event_loop_policy()


async def _empty_the_queue(factory: async_sessionmaker[AsyncSession]) -> None:
    """Leave ``jobs.jobs`` as this test found it --- before *and* after.

    The queue is one shared table, and the ingestion and system gates later in
    a full run drive a real ``JobWorker``, which claims the oldest *available*
    job in it. A single leftover READY job is enough to make one of those
    gates process the wrong work and fail for a reason that has nothing to do
    with what it tests.
    """

    async with factory() as session:
        await session.execute(text("TRUNCATE jobs.events, jobs.attempts, jobs.jobs CASCADE"))
        await session.commit()


@pytest.fixture
async def session_factory() -> async_sessionmaker[AsyncSession]:
    engine = create_database_engine(Settings(env="test"))
    factory = create_session_factory(engine)
    await _empty_the_queue(factory)
    try:
        yield factory
    finally:
        await _empty_the_queue(factory)
        await engine.dispose()


async def test_get_returns_the_enqueued_job(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    repository = PostgresJobRepository(session_factory)
    workspace_id = uuid4()
    job = Job(
        id=uuid4(),
        workspace_id=workspace_id,
        job_key=f"get-job-{uuid4()}",
        operation="ingest_upload",
        target_key="blob:abc",
        profile_version="upload-v1",
        payload={"workspace_id": str(workspace_id)},
        available_at=datetime.now(UTC),
        trace_id="trace-get-job",
    )
    await repository.enqueue(job)

    found = await repository.get(job.id)

    assert found is not None
    assert found.id == job.id
    assert found.operation == "ingest_upload"
    assert found.payload == job.payload
    assert found.workspace_id == workspace_id


async def test_get_returns_none_for_an_unknown_id(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    repository = PostgresJobRepository(session_factory)
    assert await repository.get(uuid4()) is None
