"""Ports for content classification and security-decision auditing."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol
from uuid import UUID

from ragcore.application.security.models import ContentSecurityRequest, SecurityDecision
from ragcore.domain.audit import AuditEvent, AuditEventType


class SecurityAuditPort(Protocol):
    """Append-only audit boundary used by the content security gate."""

    async def record(
        self,
        *,
        workspace_id: UUID,
        event_type: AuditEventType,
        trace_id: str,
        correlation_id: str | None = None,
        resource_type: str | None = None,
        resource_id: UUID | None = None,
        details: Mapping[str, object] | None = None,
    ) -> AuditEvent: ...


class ContentSecurityGate(Protocol):
    """Classify content before parser or index access."""

    async def inspect(self, request: ContentSecurityRequest) -> SecurityDecision: ...


__all__ = ["ContentSecurityGate", "SecurityAuditPort"]
