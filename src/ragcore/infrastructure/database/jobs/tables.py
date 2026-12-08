"""SQLAlchemy Core tables for jobs, attempts and transition events."""

from __future__ import annotations

from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Uuid,
)

metadata = MetaData(schema="jobs")

jobs = Table(
    "jobs",
    metadata,
    Column("id", Uuid(as_uuid=True), primary_key=True),
    # Ownership, not payload input: every workspace-scoped read and mutation
    # filters on this column, so it is the one thing about a job that must not
    # live in the free-form ``payload``. NULL means "enqueued before job
    # ownership existed" -- legacy, and fail-closed for every workspace-scoped
    # principal (see migration 0018); new jobs are never written without it.
    Column("workspace_id", Uuid(as_uuid=True), nullable=True),
    Column("job_key", String(512), nullable=False, unique=True),
    Column("operation", String(128), nullable=False),
    Column("target_key", String(256), nullable=False),
    Column("profile_version", String(128), nullable=False),
    Column("payload", JSON, nullable=False),
    Column("status", String(32), nullable=False),
    Column("available_at", DateTime(timezone=True), nullable=False),
    Column("max_attempts", Integer, nullable=False),
    Column("attempt_count", Integer, nullable=False),
    Column("leased_by", String(128), nullable=True),
    Column("lease_until", DateTime(timezone=True), nullable=True),
    Column("trace_id", String(128), nullable=False),
    Column("last_error_code", String(128), nullable=True),
    Column("last_error_details", JSON, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)

attempts = Table(
    "attempts",
    metadata,
    Column("id", Uuid(as_uuid=True), primary_key=True),
    Column(
        "job_id", Uuid(as_uuid=True), ForeignKey("jobs.jobs.id", ondelete="CASCADE"), nullable=False
    ),
    Column("attempt_number", Integer, nullable=False),
    Column("worker_id", String(128), nullable=False),
    Column("status", String(32), nullable=False),
    Column("leased_at", DateTime(timezone=True), nullable=False),
    Column("lease_until", DateTime(timezone=True), nullable=False),
    Column("heartbeat_at", DateTime(timezone=True), nullable=False),
    Column("finished_at", DateTime(timezone=True), nullable=True),
    Column("error_code", String(128), nullable=True),
    Column("error_details", JSON, nullable=False),
)

events = Table(
    "events",
    metadata,
    Column("id", Uuid(as_uuid=True), primary_key=True),
    Column(
        "job_id", Uuid(as_uuid=True), ForeignKey("jobs.jobs.id", ondelete="CASCADE"), nullable=False
    ),
    Column("event_type", String(64), nullable=False),
    Column("occurred_at", DateTime(timezone=True), nullable=False),
    Column("trace_id", String(128), nullable=False),
    Column("duration_ms", Integer, nullable=True),
    Column("error_code", String(128), nullable=True),
    Column("details", JSON, nullable=False),
)

Index("ix_jobs_ready", jobs.c.status, jobs.c.available_at, jobs.c.lease_until)
Index("ix_jobs_workspace_recent", jobs.c.workspace_id, jobs.c.updated_at)
# The operator listing filters on status *in SQL* over the whole workspace,
# not over a pre-cut page, so a workspace with a long history would otherwise
# scan its entire partition to answer "show me the failed ones". ``operation``
# is deliberately not in the index: it has two values today, so it cannot
# narrow anything the first two columns have not already narrowed.
Index("ix_jobs_workspace_status_recent", jobs.c.workspace_id, jobs.c.status, jobs.c.updated_at)
Index("ix_jobs_attempts_job", attempts.c.job_id, attempts.c.attempt_number)
Index("ix_jobs_events_job_time", events.c.job_id, events.c.occurred_at)

__all__ = ["attempts", "events", "jobs", "metadata"]
