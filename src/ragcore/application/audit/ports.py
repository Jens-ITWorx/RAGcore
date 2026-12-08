"""Persistence port for append-only audit use cases."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from typing import Protocol
from uuid import UUID

from ragcore.domain.audit import AuditEvent, AuditEventType


class AuditEventRepository(Protocol):
    """Append and workspace-filter audit records without mutation operations."""

    async def append(self, event: AuditEvent) -> None: ...

    async def list_events(
        self,
        workspace_id: UUID,
        *,
        event_types: Iterable[AuditEventType] = (),
        actor_id: UUID | None = None,
        application_id: UUID | None = None,
        before: datetime | None = None,
        limit: int = 100,
    ) -> tuple[AuditEvent, ...]: ...


__all__ = ["AuditEventRepository"]

