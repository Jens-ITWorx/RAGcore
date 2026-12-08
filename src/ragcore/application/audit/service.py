"""Application use cases for redacted, trace-correlated audit events."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from uuid import UUID, uuid4

from ragcore.application.audit.ports import AuditEventRepository
from ragcore.domain.audit import AuditEvent, AuditEventType


def utc_now() -> datetime:
    """Return an injectable UTC clock."""

    return datetime.now(UTC)


class AuditEventService:
    """Record and filter audit events while keeping workspace scope mandatory."""

    def __init__(
        self, repository: AuditEventRepository, *, clock: Callable[[], datetime] = utc_now
    ) -> None:
        self._repository = repository
        self._clock = clock

    async def record(
        self,
        *,
        workspace_id: UUID,
        event_type: AuditEventType,
        trace_id: str,
        correlation_id: str | None = None,
        actor_id: UUID | None = None,
        application_id: UUID | None = None,
        resource_type: str | None = None,
        resource_id: UUID | None = None,
        details: Mapping[str, object] | None = None,
    ) -> AuditEvent:
        """Redact and append one event; sensitive payloads never reach the repository."""

        event = AuditEvent(
            id=uuid4(),
            workspace_id=workspace_id,
            event_type=event_type,
            occurred_at=self._clock(),
            trace_id=trace_id,
            correlation_id=correlation_id,
            actor_id=actor_id,
            application_id=application_id,
            resource_type=resource_type,
            resource_id=resource_id,
            details={} if details is None else details,
        )
        await self._repository.append(event)
        return event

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
        """List only events owned by the requested workspace."""

        return await self._repository.list_events(
            workspace_id,
            event_types=event_types,
            actor_id=actor_id,
            application_id=application_id,
            before=before,
            limit=limit,
        )


__all__ = ["AuditEventService", "utc_now"]



