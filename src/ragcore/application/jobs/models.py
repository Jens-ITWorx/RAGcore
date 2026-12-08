"""Framework-independent job state, errors and handler context."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from uuid import UUID


class JobStatus(StrEnum):
    READY = "ready"
    LEASED = "leased"
    SUCCEEDED = "succeeded"
    RETRY_WAIT = "retry_wait"
    TERMINAL = "terminal"


class JobEventType(StrEnum):
    ENQUEUED = "enqueued"
    CLAIMED = "claimed"
    LEASE_EXPIRED = "lease_expired"
    HEARTBEAT = "heartbeat"
    SUCCEEDED = "succeeded"
    RETRY_SCHEDULED = "retry_scheduled"
    TERMINAL = "terminal"


class JobError(Exception):
    """Base typed handler failure with safe, bounded event details."""

    code = "job_error"

    def __init__(self, message: str, *, details: Mapping[str, object] | None = None) -> None:
        super().__init__(message)
        self.details = {} if details is None else dict(details)


class RetryableJobError(JobError):
    """A failure that may be retried before the job reaches max attempts."""

    code = "retryable_error"

    def __init__(
        self,
        message: str,
        *,
        retry_after_seconds: float = 0.0,
        details: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(message, details=details)
        if retry_after_seconds < 0:
            raise ValueError("retry_after_seconds must not be negative")
        self.retry_after_seconds = retry_after_seconds


class TerminalJobError(JobError):
    """A failure that must not be retried."""

    code = "terminal_error"


class LeaseLostError(JobError):
    """Raised when a worker no longer owns a job lease."""

    code = "lease_lost"


@dataclass(frozen=True, slots=True)
class Job:
    id: UUID
    job_key: str
    operation: str
    target_key: str
    profile_version: str
    workspace_id: UUID | None = None
    """The workspace this job belongs to.

    ``None`` means *legacy / unscoped*: a job enqueued before ownership was a
    column, whose owner could not be established from data the migration was
    willing to trust. It is never a synonym for "any workspace" -- a
    workspace-scoped principal can neither see nor mutate such a job; only a
    platform administrator can. Every job the platform enqueues today carries
    a real owner (``JobService.enqueue`` requires one).
    """
    payload: Mapping[str, object] = field(default_factory=dict)
    status: JobStatus = JobStatus.READY
    available_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    max_attempts: int = 3
    attempt_count: int = 0
    leased_by: str | None = None
    lease_until: datetime | None = None
    trace_id: str = ""
    last_error_code: str | None = None
    last_error_details: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.id, UUID):
            raise ValueError("id must be a UUID")
        if self.workspace_id is not None and not isinstance(self.workspace_id, UUID):
            raise ValueError("workspace_id must be a UUID when set")
        for name, value, maximum in (
            ("job_key", self.job_key, 512),
            ("operation", self.operation, 128),
            ("target_key", self.target_key, 256),
            ("profile_version", self.profile_version, 128),
        ):
            if not isinstance(value, str) or not value or len(value) > maximum:
                raise ValueError(f"{name} must be non-empty and bounded")
        if not isinstance(self.payload, Mapping):
            raise ValueError("payload must be a mapping")
        if self.max_attempts < 1 or self.attempt_count < 0:
            raise ValueError("attempt limits must be positive")
        if self.attempt_count > self.max_attempts:
            raise ValueError("attempt_count cannot exceed max_attempts")
        if self.available_at.tzinfo is None or self.available_at.utcoffset() is None:
            raise ValueError("available_at must be timezone-aware")


@dataclass(frozen=True, slots=True)
class JobListFilter:
    """Bounded, typed listing filter for the operator jobs screen.

    Every field here becomes part of one SQL statement -- ``WHERE``, ``ORDER
    BY``, ``LIMIT``, ``OFFSET``. None of it is a post-filter over rows that
    were already fetched: the listing used to read the most recent hundred
    jobs of a scope and then drop the non-matching ones in Python, so a failed
    job at position 150 was simply unfindable through the "Failed" filter no
    matter how the operator navigated.

    ``status`` is a :class:`JobStatus`, not a free string, so an unknown value
    is rejected at the boundary rather than compiled into a predicate that
    matches nothing and reads as "no such jobs".
    """

    status: JobStatus | None = None
    operation: str | None = None
    limit: int = 50
    offset: int = 0

    def __post_init__(self) -> None:
        if not 1 <= self.limit <= 200 or self.offset < 0:
            raise ValueError("job listing bounds are outside the allowed range")
        if self.status is not None and not isinstance(self.status, JobStatus):
            raise ValueError("status must be a JobStatus")
        if self.operation is not None and (not self.operation or len(self.operation) > 128):
            raise ValueError("operation must be non-empty and bounded")


@dataclass(frozen=True, slots=True)
class JobListPage:
    """One page of jobs plus the total the filter matched in the scope.

    ``total`` counts every matching job, not the page -- without it the screen
    cannot say whether there is anything past the current page, which is the
    whole point of paginating rather than truncating.
    """

    items: tuple[Job, ...]
    total: int
    limit: int
    offset: int


@dataclass(frozen=True, slots=True)
class JobAttempt:
    """One recorded attempt of a job (operator-facing, content-free)."""

    attempt_number: int
    worker_id: str
    status: str
    leased_at: datetime
    heartbeat_at: datetime
    finished_at: datetime | None
    error_code: str | None


@dataclass(frozen=True, slots=True)
class JobClaim:
    job: Job
    worker_id: str
    attempt_number: int
    lease_until: datetime


@dataclass(frozen=True, slots=True)
class JobContext:
    """Input provided to every handler, including cancellation and idempotency."""

    job: Job
    attempt_number: int
    idempotency_key: str
    cancellation: asyncio.Event


__all__ = [
    "Job",
    "JobAttempt",
    "JobClaim",
    "JobContext",
    "JobError",
    "JobEventType",
    "JobListFilter",
    "JobListPage",
    "JobStatus",
    "LeaseLostError",
    "RetryableJobError",
    "TerminalJobError",
]
