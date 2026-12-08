"""The jobs listing filters and pages in SQL, against real PostgreSQL.

The bug these exist for was invisible to every fake: the screen asked for the
most recently updated hundred jobs of a workspace and then dropped the
non-matching ones in Python. With fewer than a hundred jobs in the fixture
that is indistinguishable from a real query -- and with more than a hundred it
silently answers "no jobs match" for a job that plainly exists.

So the fixtures here are deliberately larger than one page, and the failed job
under test is deliberately *older* than everything on it.
"""

from __future__ import annotations

import asyncio
import sys
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.application.jobs import (
    Job,
    JobListFilter,
    JobStatus,
    RetryableJobError,
)
from ragcore.config import Settings
from ragcore.infrastructure.database import create_database_engine, create_session_factory
from ragcore.infrastructure.database.jobs import PostgresJobRepository

pytestmark = [pytest.mark.integration, pytest.mark.security]

WORKSPACE_A = uuid4()
WORKSPACE_B = uuid4()

PAGE_SIZE = 50
# What the screen used to fetch before filtering in Python. The fixture for
# the filtering test has to exceed it, or the old implementation would happen
# to pass: with fewer jobs than this, "fetch a bounded page, then filter" and
# "filter, then fetch a bounded page" return the same rows.
LEGACY_FETCH_LIMIT = 100
BASE = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)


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


def _job(
    workspace_id: UUID,
    key: str,
    *,
    operation: str = "ingest_upload",
    available_at: datetime,
) -> Job:
    return Job(
        id=uuid4(),
        workspace_id=workspace_id,
        job_key=key,
        operation=operation,
        target_key="blob:abc",
        profile_version="upload-v1",
        payload={"original_name": f"{key}.md"},
        available_at=available_at,
        max_attempts=1,
        trace_id=f"trace-{key}",
    )


async def _fail_terminally(
    repository: PostgresJobRepository, *, at: datetime
) -> None:
    """Drive the next claimable job to TERMINAL through the real transition.

    ``now`` is a parameter of both calls, so the failure can be stamped in the
    past -- which is the whole point: a job that failed long ago is exactly the
    one a truncated listing loses.
    """

    claim = await repository.claim_next("worker-1", now=at, lease_duration=timedelta(minutes=5))
    assert claim is not None
    await repository.fail(claim, RetryableJobError("nope"), now=at)


async def _plant_old_failure(
    repository: PostgresJobRepository,
    *,
    workspace_id: UUID,
    key: str,
    operation: str = "ingest_upload",
) -> UUID:
    job = await repository.enqueue(
        _job(workspace_id, key, operation=operation, available_at=BASE)
    )
    await _fail_terminally(repository, at=BASE + timedelta(seconds=1))
    return job.id


async def _pad_with_newer_jobs(
    repository: PostgresJobRepository, workspace_id: UUID, count: int
) -> None:
    for index in range(count):
        await repository.enqueue(
            _job(
                workspace_id,
                f"pad-{workspace_id.hex[:6]}-{index}",
                available_at=BASE + timedelta(hours=1, minutes=index),
            )
        )


async def test_a_failure_older_than_one_page_is_still_found_by_the_status_filter(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    repository = PostgresJobRepository(session_factory)
    failed_id = await _plant_old_failure(repository, workspace_id=WORKSPACE_A, key="old-failure")
    padding = LEGACY_FETCH_LIMIT + 20
    await _pad_with_newer_jobs(repository, WORKSPACE_A, padding)

    # It is genuinely out of reach of the old implementation: not on the first
    # page, and not even among the rows that page was cut from.
    unfiltered = await repository.list_jobs(
        workspace_id=WORKSPACE_A, filters=JobListFilter(limit=PAGE_SIZE)
    )
    assert unfiltered.total == padding + 1
    assert failed_id not in {job.id for job in unfiltered.items}

    failed = await repository.list_jobs(
        workspace_id=WORKSPACE_A,
        filters=JobListFilter(status=JobStatus.TERMINAL, limit=PAGE_SIZE),
    )
    assert [job.id for job in failed.items] == [failed_id]
    assert failed.total == 1


async def test_the_status_filter_never_widens_the_workspace_scope(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    repository = PostgresJobRepository(session_factory)
    mine = await _plant_old_failure(repository, workspace_id=WORKSPACE_A, key="mine-failed")
    theirs = await _plant_old_failure(repository, workspace_id=WORKSPACE_B, key="theirs-failed")

    failed_for_a = await repository.list_jobs(
        workspace_id=WORKSPACE_A, filters=JobListFilter(status=JobStatus.TERMINAL)
    )

    assert [job.id for job in failed_for_a.items] == [mine]
    assert failed_for_a.total == 1
    assert theirs not in {job.id for job in failed_for_a.items}

    # The platform-global scope is the only one that sees both, and it has to
    # be asked for explicitly.
    everything = await repository.list_jobs(
        workspace_id=None, filters=JobListFilter(status=JobStatus.TERMINAL)
    )
    assert {job.id for job in everything.items} == {mine, theirs}


async def test_status_and_operation_narrow_the_same_query(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    repository = PostgresJobRepository(session_factory)
    failed_upload = await _plant_old_failure(
        repository, workspace_id=WORKSPACE_A, key="failed-upload"
    )
    failed_sync = await _plant_old_failure(
        repository, workspace_id=WORKSPACE_A, key="failed-sync", operation="sync_source"
    )
    await _pad_with_newer_jobs(repository, WORKSPACE_A, PAGE_SIZE + 10)

    page = await repository.list_jobs(
        workspace_id=WORKSPACE_A,
        filters=JobListFilter(status=JobStatus.TERMINAL, operation="sync_source"),
    )

    assert [job.id for job in page.items] == [failed_sync]
    assert page.total == 1
    assert failed_upload not in {job.id for job in page.items}


async def test_paging_covers_every_matching_job_exactly_once(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    repository = PostgresJobRepository(session_factory)
    total = PAGE_SIZE + 10
    await _pad_with_newer_jobs(repository, WORKSPACE_A, total)

    first = await repository.list_jobs(
        workspace_id=WORKSPACE_A, filters=JobListFilter(status=JobStatus.READY, limit=PAGE_SIZE)
    )
    second = await repository.list_jobs(
        workspace_id=WORKSPACE_A,
        filters=JobListFilter(status=JobStatus.READY, limit=PAGE_SIZE, offset=PAGE_SIZE),
    )

    assert first.total == second.total == total
    assert len(first.items) == PAGE_SIZE
    assert len(second.items) == total - PAGE_SIZE
    seen = [job.id for job in first.items] + [job.id for job in second.items]
    assert len(set(seen)) == total
