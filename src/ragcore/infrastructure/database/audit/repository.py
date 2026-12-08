"""PostgreSQL persistence for append-only audit events."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.domain.audit import AuditEvent, AuditEventType, redact_details
from ragcore.infrastructure.database.audit.tables import audit_events
from ragcore.infrastructure.database.session import session_scope


def _event(row: Mapping[Any, Any]) -> AuditEvent:
    details = row["details"]
    if not isinstance(details, Mapping):
        raise TypeError("persisted audit details must be a mapping")
    return AuditEvent(
        id=row["id"],
        workspace_id=row["workspace_id"],
        event_type=AuditEventType(row["event_type"]),
        occurred_at=row["occurred_at"],
        trace_id=row["trace_id"],
        correlation_id=row["correlation_id"],
        actor_id=row["actor_id"],
        application_id=row["application_id"],
        resource_type=row["resource_type"],
        resource_id=row["resource_id"],
        details=details,
    )


class AuditEventRepository:
    """Append and workspace-scope audit records; no update/delete API exists."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def append(self, event: AuditEvent) -> None:
        await self._session.execute(
            insert(audit_events).values(
                id=event.id,
                workspace_id=event.workspace_id,
                event_type=AuditEventType(event.event_type).value,
                occurred_at=event.occurred_at,
                trace_id=event.trace_id,
                correlation_id=event.correlation_id,
                actor_id=event.actor_id,
                application_id=event.application_id,
                resource_type=event.resource_type,
                resource_id=event.resource_id,
                details=redact_details(event.details),
            )
        )

    async def list_events(
        self,
        workspace_id: UUID,
        *,
        event_types: Iterable[AuditEventType] = (),
        actor_id: UUID | None = None,
        application_id: UUID | None = None,
        before: datetime | None = None,
        limit: int = 100,
    ) -> tuple[AuditEvent, ...]:
        if limit < 1 or limit > 500:
            raise ValueError("limit must be between 1 and 500")
        query = select(audit_events).where(audit_events.c.workspace_id == workspace_id)
        normalized_types = tuple(event_types)
        if normalized_types:
            query = query.where(
                audit_events.c.event_type.in_(event_type.value for event_type in normalized_types)
            )
        if actor_id is not None:
            query = query.where(audit_events.c.actor_id == actor_id)
        if application_id is not None:
            query = query.where(audit_events.c.application_id == application_id)
        if before is not None:
            query = query.where(audit_events.c.occurred_at < before)
        query = query.order_by(
            audit_events.c.occurred_at.desc(), audit_events.c.id.desc()
        ).limit(limit)
        result = await self._session.execute(query)
        return tuple(_event(row) for row in result.mappings())


class SessionScopedAuditEventRepository:
    """Open-and-commit-per-call wrapper around :class:`AuditEventRepository`.

    That class takes an already-open ``AsyncSession`` -- the right shape for a
    single request/transaction that already has one in hand, but unsafe to
    share as a process-lifetime singleton (an ``AsyncSession`` is not safe for
    concurrent use). This is the same "takes a ``session_factory``, opens its
    own session per call" shape every other Postgres-backed singleton in this
    codebase already uses (e.g. ``PostgresDocumentRepository``), so a
    long-lived ``AuditEventService`` can be constructed once at app startup.
    """

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def append(self, event: AuditEvent) -> None:
        async with session_scope(self._session_factory) as session:
            await AuditEventRepository(session).append(event)
            await session.commit()

    async def list_events(
        self,
        workspace_id: UUID,
        *,
        event_types: Iterable[AuditEventType] = (),
        actor_id: UUID | None = None,
        application_id: UUID | None = None,
        before: datetime | None = None,
        limit: int = 100,
    ) -> tuple[AuditEvent, ...]:
        async with session_scope(self._session_factory) as session:
            return await AuditEventRepository(session).list_events(
                workspace_id,
                event_types=event_types,
                actor_id=actor_id,
                application_id=application_id,
                before=before,
                limit=limit,
            )


__all__ = ["AuditEventRepository", "SessionScopedAuditEventRepository"]


