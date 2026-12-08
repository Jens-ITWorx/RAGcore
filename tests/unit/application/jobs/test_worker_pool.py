"""A worker process runs more than one job at a time, or it does not scale.

``claim_next`` has always used ``FOR UPDATE SKIP LOCKED``, so several claim
loops can safely draw from the same queue -- but nothing ever ran more than
one. A folder source with a few thousand files was therefore ingested strictly
one document after another.

The test below cannot pass on a serial pool: each handler waits until every
other one has started before it returns, so if the loops take turns the whole
thing deadlocks instead of finishing.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from ragcore.application.jobs.models import Job, JobClaim, JobContext, JobError
from ragcore.application.jobs.worker import run_worker_pool

CONCURRENCY = 3


def _job(index: int) -> Job:
    return Job(
        id=uuid4(),
        workspace_id=uuid4(),
        job_key=f"job-{index}",
        operation="ingest_upload",
        target_key="blob:abc",
        profile_version="upload-v1",
        available_at=datetime.now(UTC),
    )


class _QueueRepository:
    """Hands every job out exactly once, to whoever asks first."""

    def __init__(self, jobs: list[Job]) -> None:
        self._pending = list(jobs)
        self._expected = len(jobs)
        self.completed: list[Job] = []
        self.claimed_by: list[str] = []
        self.drained = asyncio.Event()

    async def claim_next(
        self, worker_id: str, *, now: datetime, lease_duration: timedelta
    ) -> JobClaim | None:
        if not self._pending:
            return None
        job = self._pending.pop(0)
        self.claimed_by.append(worker_id)
        return JobClaim(job=job, worker_id=worker_id, attempt_number=1, lease_until=now)

    async def heartbeat(self, claim: JobClaim, **kwargs: object) -> bool:
        return True

    async def complete(self, claim: JobClaim, *, now: datetime) -> None:
        self.completed.append(claim.job)
        if len(self.completed) == self._expected:
            self.drained.set()

    async def fail(self, claim: JobClaim, error: JobError, **kwargs: object) -> None:
        raise AssertionError(f"no job should fail here: {error}")


@pytest.mark.asyncio
async def test_a_worker_pool_runs_jobs_at_the_same_time() -> None:
    repository = _QueueRepository([_job(index) for index in range(CONCURRENCY)])
    started = asyncio.Barrier(CONCURRENCY)
    stop = asyncio.Event()

    async def handler(context: JobContext) -> None:
        # Returns only once every other handler has also started. A pool that
        # runs one job at a time can never get past this.
        await started.wait()

    async def drain() -> None:
        await repository.drained.wait()
        stop.set()

    await asyncio.wait_for(
        asyncio.gather(
            run_worker_pool(
                repository,  # type: ignore[arg-type]
                {"ingest_upload": handler},
                stop=stop,
                concurrency=CONCURRENCY,
                worker_id_prefix="pool-test",
                poll_interval=0.01,
            ),
            drain(),
        ),
        timeout=5.0,
    )

    assert len(repository.completed) == CONCURRENCY
    # Every loop identifies itself: "which worker holds this lease" is the
    # first question an operator asks about a stuck job.
    assert len(set(repository.claimed_by)) == CONCURRENCY


@pytest.mark.asyncio
async def test_a_pool_of_one_is_the_previous_behaviour() -> None:
    repository = _QueueRepository([_job(0)])
    stop = asyncio.Event()

    async def handler(context: JobContext) -> None:
        stop.set()

    await asyncio.wait_for(
        run_worker_pool(
            repository,  # type: ignore[arg-type]
            {"ingest_upload": handler},
            stop=stop,
            concurrency=1,
            worker_id_prefix="pool-test",
            poll_interval=0.01,
        ),
        timeout=5.0,
    )

    assert len(repository.completed) == 1
    assert repository.claimed_by == ["pool-test-0"]
