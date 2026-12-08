"""PostgreSQL-backed distributed alias lock and compensating-rollback saga log."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import Any, cast
from uuid import UUID, uuid4

from sqlalchemy import RowMapping, insert, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.application.indexes.models import (
    IndexOperationRecord,
    IndexOperationStatus,
    IndexOperationStep,
)
from ragcore.domain.audit import redact_details
from ragcore.infrastructure.database.indexes.tables import index_build_operations as ops


class PostgresIndexOperationStore:
    """Own one row per alias while it is locked; the row itself is the mutex.

    ``begin`` makes exactly one non-blocking attempt: it first reclaims any
    ``in_progress`` row for the alias whose lease has already expired (turning it
    into ``needs_repair`` so a crashed operation stays detectable instead of
    stranding the lock forever), then tries to insert a fresh ``in_progress`` row.
    A partial unique index on ``alias_name WHERE status = 'in_progress'`` makes the
    insert fail with a database-level conflict whenever another operation still
    holds the alias, which this method reports as ``None`` rather than raising, so
    the caller can implement its own bounded retry/backoff loop.
    """

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def begin(
        self,
        *,
        alias_name: str,
        operation: str,
        collection_name: str,
        owner_token: str,
        now: datetime,
        lease_duration: timedelta,
    ) -> UUID | None:
        if not alias_name or not operation or not collection_name or not owner_token:
            raise ValueError("alias_name, operation, collection_name and owner_token are required")
        if lease_duration <= timedelta(0):
            raise ValueError("lease_duration must be positive")
        operation_id = uuid4()
        lease_until = now + lease_duration
        async with self._session_factory() as session, session.begin():
            await session.execute(
                update(ops)
                .where(
                    ops.c.alias_name == alias_name,
                    ops.c.status == IndexOperationStatus.IN_PROGRESS.value,
                    ops.c.lease_until <= now,
                )
                .values(
                    status=IndexOperationStatus.NEEDS_REPAIR.value,
                    finished_at=now,
                    updated_at=now,
                    error_code="lock_lease_expired",
                    error_details={"reason": "operation lease expired before completion"},
                )
            )
            try:
                await session.execute(
                    insert(ops).values(
                        id=operation_id,
                        alias_name=alias_name,
                        operation=operation,
                        status=IndexOperationStatus.IN_PROGRESS.value,
                        owner_token=owner_token,
                        collection_name=collection_name,
                        previous_collection=None,
                        steps=[],
                        started_at=now,
                        lease_until=lease_until,
                        finished_at=None,
                        error_code=None,
                        error_details={},
                        updated_at=now,
                    )
                )
            except IntegrityError:
                return None
            return operation_id

    async def set_previous_collection(
        self,
        operation_id: UUID,
        owner_token: str,
        previous_collection: str | None,
        *,
        now: datetime,
    ) -> None:
        async with self._session_factory() as session, session.begin():
            await session.execute(
                update(ops)
                .where(
                    ops.c.id == operation_id,
                    ops.c.owner_token == owner_token,
                    ops.c.status == IndexOperationStatus.IN_PROGRESS.value,
                )
                .values(previous_collection=previous_collection, updated_at=now)
            )

    async def record_step(
        self,
        operation_id: UUID,
        owner_token: str,
        step: str,
        *,
        now: datetime,
        details: Mapping[str, object] | None = None,
    ) -> None:
        entry = {
            "step": step,
            "at": now.isoformat(),
            "details": redact_details(details or {}),
        }
        async with self._session_factory() as session, session.begin():
            row = (
                await session.execute(
                    select(ops.c.steps)
                    .where(
                        ops.c.id == operation_id,
                        ops.c.owner_token == owner_token,
                        ops.c.status == IndexOperationStatus.IN_PROGRESS.value,
                    )
                    .with_for_update()
                )
            ).first()
            if row is None:
                return
            steps = [*cast(list[Any], row[0]), entry]
            await session.execute(
                update(ops)
                .where(ops.c.id == operation_id, ops.c.owner_token == owner_token)
                .values(steps=steps, updated_at=now)
            )

    async def renew_lease(
        self,
        operation_id: UUID,
        owner_token: str,
        *,
        now: datetime,
        lease_duration: timedelta,
    ) -> bool:
        """Extend the lease only while this owner still holds the live lock.

        An expired lease is not revived: once ``lease_until`` has passed, any
        ``begin`` may already have reclaimed the alias, so the caller must stop.
        """

        if lease_duration <= timedelta(0):
            raise ValueError("lease_duration must be positive")
        async with self._session_factory() as session, session.begin():
            result = await session.execute(
                update(ops)
                .where(
                    ops.c.id == operation_id,
                    ops.c.owner_token == owner_token,
                    ops.c.status == IndexOperationStatus.IN_PROGRESS.value,
                    ops.c.lease_until > now,
                )
                .values(lease_until=now + lease_duration, updated_at=now)
                .returning(ops.c.id)
            )
            return result.scalar_one_or_none() is not None

    async def list_recent(self, limit: int = 20) -> tuple[IndexOperationRecord, ...]:
        if not 1 <= limit <= 200:
            raise ValueError("limit must be between 1 and 200")
        async with self._session_factory() as session:
            rows = (
                await session.execute(
                    select(ops).order_by(ops.c.started_at.desc(), ops.c.id.desc()).limit(limit)
                )
            ).mappings()
            return tuple(_record(row) for row in rows)

    async def in_progress(self, alias_name: str, *, now: datetime) -> IndexOperationRecord | None:
        async with self._session_factory() as session:
            row = (
                (
                    await session.execute(
                        select(ops).where(
                            ops.c.alias_name == alias_name,
                            ops.c.status == IndexOperationStatus.IN_PROGRESS.value,
                            # A crashed holder's row stays in_progress until the
                            # next begin reclaims it; it holds nothing any more.
                            ops.c.lease_until > now,
                        )
                    )
                )
                .mappings()
                .first()
            )
            return _record(row) if row is not None else None

    async def finish(
        self,
        operation_id: UUID,
        owner_token: str,
        status: IndexOperationStatus,
        *,
        now: datetime,
        error_code: str | None = None,
        error_details: Mapping[str, object] | None = None,
    ) -> bool:
        if status is IndexOperationStatus.IN_PROGRESS:
            raise ValueError("finish must be called with a terminal status")
        async with self._session_factory() as session, session.begin():
            result = await session.execute(
                update(ops)
                .where(
                    ops.c.id == operation_id,
                    ops.c.owner_token == owner_token,
                    ops.c.status == IndexOperationStatus.IN_PROGRESS.value,
                )
                .values(
                    status=status.value,
                    finished_at=now,
                    updated_at=now,
                    error_code=error_code,
                    error_details=redact_details(error_details or {}),
                )
                .returning(ops.c.id)
            )
            return result.scalar_one_or_none() is not None


def _record(row: RowMapping) -> IndexOperationRecord:
    steps = []
    for raw in cast(list[Any], row["steps"] or []):
        if not isinstance(raw, Mapping):
            continue
        details = raw.get("details")
        try:
            at = datetime.fromisoformat(str(raw.get("at")))
        except ValueError:
            # One unreadable log entry must not hide the whole operation.
            continue
        steps.append(
            IndexOperationStep(
                step=str(raw.get("step", "")),
                at=at,
                details=dict(details) if isinstance(details, Mapping) else {},
            )
        )
    return IndexOperationRecord(
        id=row["id"],
        alias_name=row["alias_name"],
        operation=row["operation"],
        collection_name=row["collection_name"],
        status=IndexOperationStatus(row["status"]),
        previous_collection=row["previous_collection"],
        steps=tuple(steps),
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        error_code=row["error_code"],
    )


__all__ = ["PostgresIndexOperationStore"]
