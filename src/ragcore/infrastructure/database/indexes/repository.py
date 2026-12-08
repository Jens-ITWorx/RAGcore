"""PostgreSQL-backed distributed alias lock and compensating-rollback saga log."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import Any, cast
from uuid import UUID, uuid4

from sqlalchemy import insert, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.application.indexes.models import IndexOperationStatus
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


__all__ = ["PostgresIndexOperationStore"]
