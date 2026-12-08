"""Transactional PostgreSQL implementation of the job repository port."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from uuid import UUID, uuid4

from sqlalchemy import ColumnElement, and_, func, insert, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.application.jobs.models import (
    Job,
    JobAttempt,
    JobClaim,
    JobError,
    JobEventType,
    JobListFilter,
    JobListPage,
    JobStatus,
    LeaseLostError,
    RetryableJobError,
)
from ragcore.domain.audit import redact_details
from ragcore.infrastructure.database.jobs.tables import attempts, events, jobs


def _job(row: Mapping[str, Any]) -> Job:
    return Job(
        id=row["id"],
        workspace_id=row["workspace_id"],
        job_key=row["job_key"],
        operation=row["operation"],
        target_key=row["target_key"],
        profile_version=row["profile_version"],
        payload=row["payload"],
        status=JobStatus(row["status"]),
        available_at=row["available_at"],
        max_attempts=row["max_attempts"],
        attempt_count=row["attempt_count"],
        leased_by=row["leased_by"],
        lease_until=row["lease_until"],
        trace_id=row["trace_id"],
        last_error_code=row["last_error_code"],
        last_error_details=row["last_error_details"],
    )


def _mapped(row: Any) -> Mapping[str, Any]:
    return cast(Mapping[str, Any], row)


def _scope(workspace_id: UUID | None) -> list[ColumnElement[bool]]:
    """The ownership predicate for one caller scope.

    ``None`` is the *explicit* global scope a platform administrator asks for,
    never a default a workspace-scoped caller can fall into: every method
    taking it makes it a required keyword, so each call site has to answer
    "which tenant is this for?" out loud.

    A real workspace produces ``workspace_id = :id``, which excludes legacy
    rows on its own -- SQL equality never matches NULL -- so an unowned job is
    invisible to a workspace-scoped principal without a second rule to
    remember and forget.
    """

    return [] if workspace_id is None else [jobs.c.workspace_id == workspace_id]


def _filters(filters: JobListFilter) -> list[ColumnElement[bool]]:
    """The operator's listing filter, as SQL predicates.

    These sit beside the ownership predicate in one ``WHERE`` clause on
    purpose: a filter evaluated after the fact would only ever narrow a page
    that had already been cut, which is how "status=failed" came to mean
    "failed, among the hundred most recently touched jobs".
    """

    predicates: list[ColumnElement[bool]] = []
    if filters.status is not None:
        predicates.append(jobs.c.status == filters.status.value)
    if filters.operation is not None:
        predicates.append(jobs.c.operation == filters.operation)
    return predicates


class PostgresJobRepository:
    """Keep claim, lease and transition writes in short database transactions."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def enqueue(self, job: Job) -> Job:
        now = job.available_at.astimezone(UTC)
        if job.workspace_id is None:
            # Legacy rows may lack an owner; a job the platform writes today
            # may not. Refusing at the storage boundary means the invariant
            # cannot be broken by a future caller that simply forgot to say
            # who the work belongs to.
            raise ValueError("a new job must name the workspace it belongs to")
        values = {
            "id": job.id,
            "workspace_id": job.workspace_id,
            "job_key": job.job_key,
            "operation": job.operation,
            "target_key": job.target_key,
            "profile_version": job.profile_version,
            "payload": dict(job.payload),
            "status": JobStatus.READY.value,
            "available_at": job.available_at,
            "max_attempts": job.max_attempts,
            "attempt_count": 0,
            "trace_id": job.trace_id,
            "last_error_details": {},
            "created_at": now,
            "updated_at": now,
        }
        async with self._session_factory() as session, session.begin():
            result = await session.execute(
                pg_insert(jobs)
                .values(values)
                .on_conflict_do_nothing(index_elements=[jobs.c.job_key])
                .returning(jobs.c.id)
            )
            inserted = result.scalar_one_or_none()
            row = (
                await session.execute(select(jobs).where(jobs.c.job_key == job.job_key))
            ).mappings().one()
            stored = _job(_mapped(row))
            if inserted is not None:
                await self._event(session, stored, JobEventType.ENQUEUED, now, {})
            return stored

    async def list_jobs(
        self, *, workspace_id: UUID | None, filters: JobListFilter
    ) -> JobListPage:
        """One page of the jobs *of one scope* that match the filter.

        Scope, status and operation are all predicates of the same statement,
        and the page is cut by ``LIMIT``/``OFFSET`` after they have been
        applied. The order used to be the only thing pushed down: the screen
        read the hundred most recently updated jobs and then dropped the
        non-matching ones in Python, so a workspace with more than a page of
        traffic could not find its older failures at all -- the "Failed"
        filter answered "no jobs match" for a job that plainly existed.

        ``updated_at`` alone is not a total order (a burst of jobs shares a
        timestamp to the microsecond), and an unstable order makes paging
        silently skip and repeat rows, so ``id`` breaks ties.
        """

        predicates = [*_scope(workspace_id), *_filters(filters)]
        async with self._session_factory() as session:
            total = int(
                (
                    await session.execute(
                        select(func.count()).select_from(jobs).where(*predicates)
                    )
                ).scalar_one()
            )
            rows = (
                (
                    await session.execute(
                        select(jobs)
                        .where(*predicates)
                        .order_by(jobs.c.updated_at.desc(), jobs.c.id.desc())
                        .limit(filters.limit)
                        .offset(filters.offset)
                    )
                )
                .mappings()
                .all()
            )
        return JobListPage(
            items=tuple(_job(_mapped(row)) for row in rows),
            total=total,
            limit=filters.limit,
            offset=filters.offset,
        )

    async def status_counts(self, *, workspace_id: UUID | None) -> dict[str, int]:
        """Job counts per status for one scope.

        Counts are tenant data too. "Seventeen ingestions failed in the last
        hour" tells a foreign operator about activity they may not observe,
        even with every individual row hidden -- so the same predicate the
        listing uses applies to the aggregate.
        """

        async with self._session_factory() as session:
            rows = (
                await session.execute(
                    select(jobs.c.status, func.count())
                    .where(*_scope(workspace_id))
                    .group_by(jobs.c.status)
                )
            ).all()
        return {str(status): int(count) for status, count in rows}

    async def list_attempts(self, job_id: UUID) -> tuple[JobAttempt, ...]:
        """Every attempt of one job, oldest first, for the job detail screen."""

        async with self._session_factory() as session:
            rows = (
                (
                    await session.execute(
                        select(attempts)
                        .where(attempts.c.job_id == job_id)
                        .order_by(attempts.c.attempt_number.asc())
                    )
                )
                .mappings()
                .all()
            )
        return tuple(
            JobAttempt(
                attempt_number=row["attempt_number"],
                worker_id=row["worker_id"],
                status=row["status"],
                leased_at=row["leased_at"],
                heartbeat_at=row["heartbeat_at"],
                finished_at=row["finished_at"],
                error_code=row["error_code"],
            )
            for row in rows
        )

    async def requeue(
        self, job_id: UUID, *, workspace_id: UUID | None, now: datetime
    ) -> Job | None:
        """Give a terminally failed job *of this scope* a fresh attempt budget.

        Only TERMINAL jobs are eligible (a queued or running job needs no
        help); the attempt counter restarts so the worker's own retry policy
        applies again. Returns the job as stored afterwards, or ``None`` when
        the job does not exist, is not terminal, or belongs to another
        workspace -- one indistinguishable answer for all three.

        Ownership is a predicate of the ``UPDATE`` itself rather than a check
        the caller runs first: a read-then-write pair can be raced, and a
        cross-tenant mutation that "only" happens under concurrency is still a
        cross-tenant mutation.
        """

        async with self._session_factory() as session, session.begin():
            result = await session.execute(
                update(jobs)
                .where(
                    jobs.c.id == job_id,
                    jobs.c.status == JobStatus.TERMINAL.value,
                    *_scope(workspace_id),
                )
                .values(
                    status=JobStatus.READY.value,
                    attempt_count=0,
                    available_at=now,
                    leased_by=None,
                    lease_until=None,
                    updated_at=now,
                )
                .returning(jobs.c.id)
            )
            if result.scalar_one_or_none() is None:
                return None
            row = (await session.execute(select(jobs).where(jobs.c.id == job_id))).mappings().one()
            stored = _job(_mapped(row))
            await self._event(session, stored, JobEventType.ENQUEUED, now, {"reason": "requeued"})
            return stored

    async def get(self, job_id: UUID) -> Job | None:
        """Unscoped read, for the worker and internal bookkeeping only.

        Anything answering a *principal* must use :meth:`get_owned`. This one
        deliberately takes no ownership argument, so a call that skips the
        boundary is visible in review instead of hidden behind a defaulted
        ``None``.
        """

        async with self._session_factory() as session:
            row = (
                (await session.execute(select(jobs).where(jobs.c.id == job_id)))
                .mappings()
                .first()
            )
            return _job(_mapped(row)) if row is not None else None

    async def get_owned(self, job_id: UUID, *, workspace_id: UUID | None) -> Job | None:
        """The job only when it belongs to this scope; ``None`` otherwise.

        A foreign job is indistinguishable from a missing one on purpose: a
        404-versus-403 difference is itself an oracle for which job ids are
        real in someone else's tenant.
        """

        async with self._session_factory() as session:
            row = (
                (
                    await session.execute(
                        select(jobs).where(jobs.c.id == job_id, *_scope(workspace_id))
                    )
                )
                .mappings()
                .first()
            )
            return _job(_mapped(row)) if row is not None else None

    async def claim_next(
        self, worker_id: str, *, now: datetime, lease_duration: timedelta
    ) -> JobClaim | None:
        if not worker_id or lease_duration <= timedelta(0):
            raise ValueError("worker_id and lease_duration are required")
        async with self._session_factory() as session, session.begin():
            query = (
                select(jobs)
                .where(
                    or_(
                        and_(
                            jobs.c.status.in_([
                                JobStatus.READY.value,
                                JobStatus.RETRY_WAIT.value,
                            ]),
                            jobs.c.available_at <= now,
                        ),
                        and_(
                            jobs.c.status == JobStatus.LEASED.value,
                            jobs.c.lease_until <= now,
                        ),
                    )
                )
                .order_by(jobs.c.available_at, jobs.c.created_at, jobs.c.id)
                .limit(1)
                .with_for_update(skip_locked=True)
            )
            row = (await session.execute(query)).mappings().first()
            if row is None:
                return None
            stored = _job(_mapped(row))
            if stored.status is JobStatus.LEASED:
                await session.execute(
                    update(attempts)
                    .where(
                        attempts.c.job_id == stored.id,
                        attempts.c.attempt_number == stored.attempt_count,
                        attempts.c.status == JobStatus.LEASED.value,
                    )
                    .values(status="expired", finished_at=now, error_code="lease_expired")
                )
                await self._event(
                    session,
                    stored,
                    JobEventType.LEASE_EXPIRED,
                    now,
                    {"worker_id": stored.leased_by},
                )
            if stored.attempt_count >= stored.max_attempts:
                await session.execute(
                    update(jobs)
                    .where(jobs.c.id == stored.id)
                    .values(
                        status=JobStatus.TERMINAL.value,
                        leased_by=None,
                        lease_until=None,
                        last_error_code="max_attempts_exceeded",
                        updated_at=now,
                    )
                )
                await self._event(
                    session,
                    stored,
                    JobEventType.TERMINAL,
                    now,
                    {"reason": "max_attempts_exceeded"},
                )
                return None
            attempt_number = stored.attempt_count + 1
            lease_until = now + lease_duration
            await session.execute(
                update(jobs)
                .where(jobs.c.id == stored.id)
                .values(
                    status=JobStatus.LEASED.value,
                    attempt_count=attempt_number,
                    leased_by=worker_id,
                    lease_until=lease_until,
                    updated_at=now,
                )
            )
            await session.execute(
                insert(attempts).values(
                    id=uuid4(),
                    job_id=stored.id,
                    attempt_number=attempt_number,
                    worker_id=worker_id,
                    status=JobStatus.LEASED.value,
                    leased_at=now,
                    lease_until=lease_until,
                    heartbeat_at=now,
                    error_details={},
                )
            )
            claimed_job = replace(
                stored,
                status=JobStatus.LEASED,
                attempt_count=attempt_number,
                leased_by=worker_id,
                lease_until=lease_until,
            )
            claimed = JobClaim(
                job=claimed_job,
                worker_id=worker_id,
                attempt_number=attempt_number,
                lease_until=lease_until,
            )
            await self._event(
                session,
                claimed.job,
                JobEventType.CLAIMED,
                now,
                {"worker_id": worker_id},
            )
            return claimed

    async def heartbeat(
        self, claim: JobClaim, *, now: datetime, lease_duration: timedelta
    ) -> bool:
        lease_until = now + lease_duration
        async with self._session_factory() as session, session.begin():
            result = await session.execute(
                update(jobs)
                .where(
                    jobs.c.id == claim.job.id,
                    jobs.c.status == JobStatus.LEASED.value,
                    jobs.c.leased_by == claim.worker_id,
                    jobs.c.lease_until > now,
                )
                .values(lease_until=lease_until, updated_at=now)
                .returning(jobs.c.id)
            )
            if result.scalar_one_or_none() is None:
                return False
            await session.execute(
                update(attempts)
                .where(
                    attempts.c.job_id == claim.job.id,
                    attempts.c.attempt_number == claim.attempt_number,
                    attempts.c.worker_id == claim.worker_id,
                    attempts.c.status == JobStatus.LEASED.value,
                )
                .values(lease_until=lease_until, heartbeat_at=now)
            )
            await self._event(session, claim.job, JobEventType.HEARTBEAT, now, {})
            return True

    async def complete(self, claim: JobClaim, *, now: datetime) -> None:
        await self._transition(claim, now, JobStatus.SUCCEEDED, JobEventType.SUCCEEDED)

    async def fail(
        self,
        claim: JobClaim,
        error: JobError,
        *,
        now: datetime,
        retry_after: timedelta = timedelta(0),
    ) -> None:
        retry = (
            isinstance(error, RetryableJobError)
            and claim.attempt_number < claim.job.max_attempts
        )
        status = JobStatus.RETRY_WAIT if retry else JobStatus.TERMINAL
        event = JobEventType.RETRY_SCHEDULED if retry else JobEventType.TERMINAL
        available_at = now + retry_after if retry else now
        error_code = getattr(error, "code", "job_error")
        error_details = redact_details(error.details)
        async with self._session_factory() as session, session.begin():
            owned = await self._owned(session, claim, now)
            await session.execute(
                update(jobs)
                .where(jobs.c.id == claim.job.id)
                .values(
                    status=status.value,
                    available_at=available_at,
                    leased_by=None,
                    lease_until=None,
                    last_error_code=error_code,
                    last_error_details=error_details,
                    updated_at=now,
                )
            )
            await session.execute(
                update(attempts)
                .where(
                    attempts.c.job_id == claim.job.id,
                    attempts.c.attempt_number == claim.attempt_number,
                    attempts.c.worker_id == claim.worker_id,
                )
                .values(
                    status=status.value,
                    finished_at=now,
                    error_code=error_code,
                    error_details=error_details,
                )
            )
            await self._event(
                session,
                owned,
                event,
                now,
                {"error_code": error_code, **error_details},
                error_code=error_code,
            )

    async def _transition(
        self,
        claim: JobClaim,
        now: datetime,
        status: JobStatus,
        event: JobEventType,
    ) -> None:
        async with self._session_factory() as session, session.begin():
            owned = await self._owned(session, claim, now)
            await session.execute(
                update(jobs)
                .where(jobs.c.id == claim.job.id)
                .values(
                    status=status.value,
                    leased_by=None,
                    lease_until=None,
                    updated_at=now,
                )
            )
            await session.execute(
                update(attempts)
                .where(
                    attempts.c.job_id == claim.job.id,
                    attempts.c.attempt_number == claim.attempt_number,
                    attempts.c.worker_id == claim.worker_id,
                )
                .values(status=status.value, finished_at=now)
            )
            await self._event(session, owned, event, now, {})

    @staticmethod
    async def _owned(session: AsyncSession, claim: JobClaim, now: datetime) -> Job:
        row = (
            await session.execute(
                select(jobs)
                .where(
                    jobs.c.id == claim.job.id,
                    jobs.c.status == JobStatus.LEASED.value,
                    jobs.c.leased_by == claim.worker_id,
                    jobs.c.lease_until > now,
                )
                .with_for_update()
            )
        ).mappings().first()
        if row is None:
            raise LeaseLostError("worker no longer owns job lease")
        return _job(_mapped(row))

    @staticmethod
    async def _event(
        session: AsyncSession,
        job: Job,
        event_type: JobEventType,
        now: datetime,
        details: Mapping[str, object],
        error_code: str | None = None,
    ) -> None:
        await session.execute(
            insert(events).values(
                id=uuid4(),
                job_id=job.id,
                event_type=event_type.value,
                occurred_at=now,
                trace_id=job.trace_id or str(job.id),
                duration_ms=None,
                error_code=error_code,
                details=redact_details(details),
            )
        )


__all__ = ["PostgresJobRepository"]