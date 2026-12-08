"""Cancellable application worker loop for leased jobs."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta

from ragcore.application.jobs.models import (
    JobClaim,
    JobContext,
    LeaseLostError,
    RetryableJobError,
    TerminalJobError,
)
from ragcore.application.jobs.ports import JobHandler, JobMetrics, JobRepository

logger = logging.getLogger(__name__)


class _NoOpJobMetrics:
    """Default when no telemetry is wired; satisfies the JobMetrics port."""

    def record_job_claimed(self, *, age_seconds: float) -> None:
        return None

    def record_ingestion_job_result(self, *, operation: str, result: str) -> None:
        return None


def utc_now() -> datetime:
    return datetime.now(UTC)


class JobWorker:
    """Claim one job, heartbeat its lease and classify handler failures."""

    def __init__(
        self,
        repository: JobRepository,
        handlers: Mapping[str, JobHandler],
        *,
        worker_id: str,
        lease_duration: timedelta = timedelta(seconds=30),
        heartbeat_interval: timedelta = timedelta(seconds=10),
        poll_interval: float = 1.0,
        clock: Callable[[], datetime] = utc_now,
        metrics: JobMetrics | None = None,
    ) -> None:
        if not worker_id or lease_duration <= timedelta(0) or heartbeat_interval <= timedelta(0):
            raise ValueError("worker and lease settings must be positive")
        self._repository = repository
        self._handlers = handlers
        self._worker_id = worker_id
        self._lease_duration = lease_duration
        self._heartbeat_interval = heartbeat_interval
        self._poll_interval = poll_interval
        self._clock = clock
        self._metrics = metrics if metrics is not None else _NoOpJobMetrics()

    async def run_once(self) -> bool:
        claim = await self._repository.claim_next(
            self._worker_id, now=self._clock(), lease_duration=self._lease_duration
        )
        if claim is None:
            return False
        self._metrics.record_job_claimed(
            age_seconds=max(0.0, (self._clock() - claim.job.available_at).total_seconds())
        )
        cancellation = asyncio.Event()
        heartbeat = asyncio.create_task(self._heartbeat(claim, cancellation))
        try:
            handler = self._handlers.get(claim.job.operation)
            if handler is None:
                raise TerminalJobError(
                    "no handler registered", details={"operation": claim.job.operation}
                )
            await handler(
                JobContext(
                    job=claim.job,
                    attempt_number=claim.attempt_number,
                    idempotency_key=claim.job.job_key,
                    cancellation=cancellation,
                )
            )
            await self._repository.complete(claim, now=self._clock())
            self._metrics.record_ingestion_job_result(
                operation=claim.job.operation, result="succeeded"
            )
        except RetryableJobError as error:
            await self._repository.fail(
                claim,
                error,
                now=self._clock(),
                retry_after=timedelta(seconds=error.retry_after_seconds),
            )
            self._metrics.record_ingestion_job_result(
                operation=claim.job.operation, result="retryable_failed"
            )
        except TerminalJobError as error:
            await self._repository.fail(claim, error, now=self._clock())
            self._metrics.record_ingestion_job_result(
                operation=claim.job.operation, result="terminal_failed"
            )
        except LeaseLostError:
            logger.warning("job_lease_lost", extra={"job_id": str(claim.job.id)})
            self._metrics.record_ingestion_job_result(
                operation=claim.job.operation, result="lease_lost"
            )
        except asyncio.CancelledError:
            cancellation.set()
            raise
        except Exception as error:
            logger.exception("job_handler_unexpected_error", extra={"job_id": str(claim.job.id)})
            typed = TerminalJobError(
                "unexpected handler failure",
                details={"exception_type": type(error).__name__},
            )
            await self._repository.fail(claim, typed, now=self._clock())
            self._metrics.record_ingestion_job_result(
                operation=claim.job.operation, result="unexpected_failure"
            )
        finally:
            cancellation.set()
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)
        return True

    async def run(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            if not await self.run_once():
                try:
                    await asyncio.wait_for(stop.wait(), timeout=self._poll_interval)
                except TimeoutError:
                    continue

    async def _heartbeat(self, claim: JobClaim, cancellation: asyncio.Event) -> None:
        while not cancellation.is_set():
            try:
                await asyncio.wait_for(
                    cancellation.wait(), timeout=self._heartbeat_interval.total_seconds()
                )
            except TimeoutError:
                renewed = await self._repository.heartbeat(
                    claim, now=self._clock(), lease_duration=self._lease_duration
                )
                if not renewed:
                    cancellation.set()
                    return


async def run_worker_pool(
    repository: JobRepository,
    handlers: Mapping[str, JobHandler],
    *,
    stop: asyncio.Event,
    concurrency: int,
    worker_id_prefix: str,
    lease_duration: timedelta = timedelta(seconds=30),
    heartbeat_interval: timedelta = timedelta(seconds=10),
    poll_interval: float = 1.0,
    metrics: JobMetrics | None = None,
) -> None:
    """Run ``concurrency`` claim loops over one queue until ``stop`` is set.

    ``claim_next`` takes its row ``FOR UPDATE SKIP LOCKED``, so loops never
    hand each other the same job and no coordination beyond the database is
    needed -- which is why this is a loop count and not a scheduler.

    Each loop carries its own worker id. A lease is recorded against that id,
    so "which worker is holding this job" has an answer; a single shared id
    would make a stuck job untraceable to the loop that owns it.

    One loop raising takes the pool down rather than quietly leaving the
    process with fewer workers than it was configured for: a worker pool that
    silently shrinks looks exactly like one that is merely busy.
    """

    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    workers = [
        JobWorker(
            repository,
            handlers,
            worker_id=f"{worker_id_prefix}-{index}",
            lease_duration=lease_duration,
            heartbeat_interval=heartbeat_interval,
            poll_interval=poll_interval,
            metrics=metrics,
        )
        for index in range(concurrency)
    ]
    await asyncio.gather(*(worker.run(stop) for worker in workers))


__all__ = ["JobWorker", "run_worker_pool", "utc_now"]
