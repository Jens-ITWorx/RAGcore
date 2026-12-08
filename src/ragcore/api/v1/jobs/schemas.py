"""Transport schema for job status polling."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel

from ragcore.application.jobs.models import Job


class JobOut(BaseModel):
    id: UUID
    operation: str
    status: str
    attempt_count: int
    max_attempts: int
    last_error_code: str | None = None


def job_out(job: Job) -> JobOut:
    return JobOut(
        id=job.id,
        operation=job.operation,
        status=job.status.value,
        attempt_count=job.attempt_count,
        max_attempts=job.max_attempts,
        last_error_code=job.last_error_code,
    )


__all__ = ["JobOut", "job_out"]
