"""Job ownership against real PostgreSQL.

The web-level tests prove the routes ask for the right scope. These prove the
storage layer answers it correctly -- including the two things a fake can
never really check:

* that ``workspace_id = :id`` genuinely excludes legacy ``NULL`` rows (SQL
  three-valued logic, not Python's ``==``);
* that a foreign retry is refused by the ``UPDATE``'s own predicate, so the
  row is provably unchanged afterwards rather than merely un-returned.
"""

from __future__ import annotations

import asyncio
import sys
from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.application.jobs import Job, JobListFilter, JobStatus
from ragcore.config import Settings
from ragcore.infrastructure.database import create_database_engine, create_session_factory
from ragcore.infrastructure.database.jobs import PostgresJobRepository

pytestmark = [pytest.mark.integration, pytest.mark.security]

WORKSPACE_A = uuid4()
WORKSPACE_B = uuid4()


@pytest.fixture(scope="session")
def event_loop_policy() -> asyncio.AbstractEventLoopPolicy:
    """psycopg's async mode cannot run on Windows' default proactor loop."""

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
async def session_factory() -> async_sessionmaker[AsyncSession]:
    engine = create_database_engine(Settings(env="test"))
    factory = create_session_factory(engine)
    await _empty_the_queue(factory)
    try:
        yield factory
    finally:
        await _empty_the_queue(factory)
        await engine.dispose()


def _job(workspace_id: UUID, key: str) -> Job:
    return Job(
        id=uuid4(),
        workspace_id=workspace_id,
        job_key=key,
        operation="ingest_upload",
        target_key="blob:abc",
        profile_version="upload-v1",
        payload={"workspace_id": str(workspace_id)},
        available_at=datetime.now(UTC),
        trace_id=f"trace-{key}",
    )


async def _plant_legacy_job(factory: async_sessionmaker[AsyncSession]) -> UUID:
    """A row exactly as migration 0018 leaves an unbackfillable job: a payload
    that still names a workspace, and no ``workspace_id`` column value."""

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
                VALUES (:id, 'legacy', 'ingest_upload', 'blob:legacy', 'upload-v1',
                        CAST(:payload AS json), 'terminal', :now, 3, 3, 'trace-legacy',
                        'retryable_error', CAST('{}' AS json), :now, :now)
                """
            ),
            {
                "id": job_id,
                "payload": f'{{"workspace_id": "{WORKSPACE_A}"}}',
                "now": now,
            },
        )
    return job_id


async def test_a_new_job_cannot_be_written_without_an_owner(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    repository = PostgresJobRepository(session_factory)

    with pytest.raises(ValueError, match="must name the workspace"):
        await repository.enqueue(
            Job(
                id=uuid4(),
                job_key="ownerless",
                operation="ingest_upload",
                target_key="blob:abc",
                profile_version="upload-v1",
                available_at=datetime.now(UTC),
            )
        )


async def test_listing_and_counting_are_confined_to_one_workspace(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    repository = PostgresJobRepository(session_factory)
    await repository.enqueue(_job(WORKSPACE_A, "a1"))
    await repository.enqueue(_job(WORKSPACE_A, "a2"))
    await repository.enqueue(_job(WORKSPACE_B, "b1"))
    legacy_id = await _plant_legacy_job(session_factory)

    page_a = await repository.list_jobs(workspace_id=WORKSPACE_A, filters=JobListFilter())
    assert {job.job_key for job in page_a.items} == {"a1", "a2"}
    assert page_a.total == 2
    assert legacy_id not in {job.id for job in page_a.items}

    counts_a = await repository.status_counts(workspace_id=WORKSPACE_A)
    assert counts_a == {JobStatus.READY.value: 2}

    # The platform-global scope is a different, explicit query.
    page_all = await repository.list_jobs(workspace_id=None, filters=JobListFilter())
    assert {job.job_key for job in page_all.items} == {"a1", "a2", "b1", "legacy"}
    assert page_all.total == 4


async def test_a_foreign_or_legacy_job_reads_as_missing(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    repository = PostgresJobRepository(session_factory)
    foreign = await repository.enqueue(_job(WORKSPACE_B, "b1"))
    legacy_id = await _plant_legacy_job(session_factory)

    assert await repository.get_owned(foreign.id, workspace_id=WORKSPACE_A) is None
    assert await repository.get_owned(legacy_id, workspace_id=WORKSPACE_A) is None
    # Both exist; only the explicit global scope may see them.
    assert await repository.get_owned(foreign.id, workspace_id=None) is not None
    assert await repository.get_owned(legacy_id, workspace_id=None) is not None


async def test_a_foreign_retry_leaves_the_job_byte_for_byte_unchanged(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    repository = PostgresJobRepository(session_factory)
    foreign = await repository.enqueue(_job(WORKSPACE_B, "b1"))
    now = datetime.now(UTC)
    async with session_factory() as session, session.begin():
        await session.execute(
            text(
                "UPDATE jobs.jobs SET status = 'terminal', attempt_count = 3, "
                "last_error_code = 'retryable_error' WHERE id = :id"
            ),
            {"id": foreign.id},
        )

    async def snapshot() -> tuple[object, ...]:
        async with session_factory() as session:
            row = (
                await session.execute(
                    text(
                        "SELECT status, attempt_count, available_at, updated_at, leased_by "
                        "FROM jobs.jobs WHERE id = :id"
                    ),
                    {"id": foreign.id},
                )
            ).one()
        return tuple(row)

    before = await snapshot()
    assert await repository.requeue(foreign.id, workspace_id=WORKSPACE_A, now=now) is None
    assert await snapshot() == before

    # And the owner can still recover it, so the refusal is scoping and not a
    # blanket "requeue is broken".
    requeued = await repository.requeue(foreign.id, workspace_id=WORKSPACE_B, now=now)
    assert requeued is not None and requeued.status is JobStatus.READY


async def test_a_legacy_job_is_immutable_for_workspace_scoped_callers(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    repository = PostgresJobRepository(session_factory)
    legacy_id = await _plant_legacy_job(session_factory)
    now = datetime.now(UTC)

    assert await repository.requeue(legacy_id, workspace_id=WORKSPACE_A, now=now) is None
    still = await repository.get(legacy_id)
    assert still is not None and still.status is JobStatus.TERMINAL
    assert still.workspace_id is None

    # Only the explicit global scope may act on it.
    assert await repository.requeue(legacy_id, workspace_id=None, now=now) is not None


async def test_enqueued_jobs_round_trip_their_owner(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    repository = PostgresJobRepository(session_factory)

    stored = await repository.enqueue(_job(WORKSPACE_A, "a1"))

    assert stored.workspace_id == WORKSPACE_A
    reread = await repository.get_owned(stored.id, workspace_id=WORKSPACE_A)
    assert reread is not None and reread.workspace_id == WORKSPACE_A
