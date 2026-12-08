"""Persistence port for transactional PostgreSQL jobs."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timedelta
from typing import Protocol
from uuid import UUID

from ragcore.application.jobs.models import Job, JobClaim, JobContext, JobError


class JobRepository(Protocol):
    async def enqueue(self, job: Job) -> Job: ...

    async def get(self, job_id: UUID) -> Job | None:
        """Unscoped read for worker-internal use. Never use this to answer a
        principal -- :meth:`get_owned` is the boundary that does that."""
        ...

    async def get_owned(self, job_id: UUID, *, workspace_id: UUID | None) -> Job | None:
        """The job only when it belongs to this scope; ``None`` otherwise.

        ``workspace_id=None`` is the explicit platform-global scope; it is a
        required keyword so no caller can slip into it by omission.
        """
        ...

    async def claim_next(
        self, worker_id: str, *, now: datetime, lease_duration: timedelta
    ) -> JobClaim | None: ...

    async def heartbeat(
        self, claim: JobClaim, *, now: datetime, lease_duration: timedelta
    ) -> bool: ...

    async def complete(self, claim: JobClaim, *, now: datetime) -> None: ...

    async def fail(
        self,
        claim: JobClaim,
        error: JobError,
        *,
        now: datetime,
        retry_after: timedelta = timedelta(0),
    ) -> None: ...


JobHandler = Callable[["JobContext"], Awaitable[None]]


class JobMetrics(Protocol):
    """The worker's telemetry needs, as an application-owned port.

    ``platform.telemetry.TelemetryMetrics`` satisfies this structurally; the
    worker itself never imports the telemetry infrastructure.
    """

    def record_job_claimed(self, *, age_seconds: float) -> None: ...

    def record_ingestion_job_result(self, *, operation: str, result: str) -> None: ...


class JobService:
    """Application use cases for idempotent job registration."""

    def __init__(self, repository: JobRepository) -> None:
        self._repository = repository

    async def enqueue(
        self,
        *,
        job_id: UUID,
        workspace_id: UUID,
        operation: str,
        target_key: str,
        profile_version: str,
        payload: Mapping[str, object],
        idempotency_key: str,
        available_at: datetime,
        max_attempts: int = 3,
        trace_id: str = "",
    ) -> Job:
        """Register one job, owned by exactly one workspace.

        ``workspace_id`` is required and non-optional: a background operation
        that no tenant owns cannot be shown, counted or retried safely, so
        there is no way to enqueue one by accident. A genuinely
        platform-global operation would need its own explicit scope in the
        model rather than an absent owner.
        """

        if not isinstance(workspace_id, UUID):
            raise ValueError("workspace_id must be a UUID")
        return await self._repository.enqueue(
            Job(
                id=job_id,
                workspace_id=workspace_id,
                job_key=idempotency_key,
                operation=operation,
                target_key=target_key,
                profile_version=profile_version,
                payload=payload,
                available_at=available_at,
                max_attempts=max_attempts,
                trace_id=trace_id or str(job_id),
            )
        )

    async def get(self, job_id: UUID) -> Job | None:
        """Unscoped read; only for callers that have no principal at all."""

        return await self._repository.get(job_id)

    async def get_owned(self, job_id: UUID, *, workspace_id: UUID | None) -> Job | None:
        """The job only when this scope owns it -- the read every
        principal-facing route uses."""

        return await self._repository.get_owned(job_id, workspace_id=workspace_id)


__all__ = ["JobHandler", "JobMetrics", "JobRepository", "JobService"]
