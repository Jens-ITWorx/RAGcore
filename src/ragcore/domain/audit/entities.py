"""Framework-independent, redacted audit event entities."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from uuid import UUID

from ragcore.domain.audit.errors import InvalidAuditEvent

type JSONScalar = str | int | float | bool | None
type JSONValue = JSONScalar | list[JSONValue] | dict[str, JSONValue]

_SENSITIVE_KEY = re.compile(
    r"(?:token|secret|password|passwd|api[_-]?key|authorization|query|prompt|"
    r"document|content|answer|excerpt|blob|embedding)",
    re.IGNORECASE,
)
_MAX_TEXT = 128


class AuditEventType(StrEnum):
    """Stable categories required by the security and operations contracts."""

    AUTHENTICATION = "authentication"
    AUTHORIZATION = "authorization"
    GRANT_CHANGED = "grant_changed"
    SOURCE_CHANGED = "source_changed"
    PUBLICATION = "publication"
    MODEL_ROUTE = "model_route"
    ADMIN_ACTION = "admin_action"
    SECURITY_FAILURE = "security_failure"


def _require_uuid(value: UUID, field_name: str) -> None:
    if not isinstance(value, UUID):
        raise InvalidAuditEvent(f"{field_name} must be a UUID")


def _require_text(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value or len(value) > _MAX_TEXT:
        raise InvalidAuditEvent(f"{field_name} must be a non-empty bounded string")


def _sanitize(value: object) -> JSONValue:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        sanitized: dict[str, JSONValue] = {}
        for key, nested in value.items():
            if not isinstance(key, str):
                raise InvalidAuditEvent("audit detail keys must be strings")
            if not _SENSITIVE_KEY.search(key):
                sanitized[key] = _sanitize(nested)
        return sanitized
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    raise InvalidAuditEvent("audit details must contain JSON values")


def redact_details(details: Mapping[str, object]) -> dict[str, JSONValue]:
    """Remove secret and content-bearing fields before an event can be stored."""

    sanitized = _sanitize(details)
    if not isinstance(sanitized, dict):
        raise InvalidAuditEvent("audit details must be a mapping")
    return sanitized


@dataclass(frozen=True, slots=True)
class AuditEvent:
    """Immutable, redacted audit record safe for persistence and filtering."""

    id: UUID
    workspace_id: UUID
    event_type: AuditEventType | str
    occurred_at: datetime
    trace_id: str
    correlation_id: str | None = None
    actor_id: UUID | None = None
    application_id: UUID | None = None
    resource_type: str | None = None
    resource_id: UUID | None = None
    details: Mapping[str, object] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        _require_uuid(self.id, "id")
        _require_uuid(self.workspace_id, "workspace_id")
        for field_name, value in (
            ("actor_id", self.actor_id),
            ("application_id", self.application_id),
            ("resource_id", self.resource_id),
        ):
            if value is not None:
                _require_uuid(value, field_name)
        try:
            normalized_type = (
                self.event_type
                if isinstance(self.event_type, AuditEventType)
                else AuditEventType(self.event_type)
            )
        except (TypeError, ValueError) as exc:
            raise InvalidAuditEvent("event_type must use a documented value") from exc
        _require_text(self.trace_id, "trace_id")
        if self.correlation_id is not None:
            _require_text(self.correlation_id, "correlation_id")
        if self.resource_type is not None:
            _require_text(self.resource_type, "resource_type")
        if self.occurred_at.tzinfo is None or self.occurred_at.utcoffset() is None:
            raise InvalidAuditEvent("occurred_at must be timezone-aware")
        if not isinstance(self.details, Mapping):
            raise InvalidAuditEvent("details must be a mapping")

        object.__setattr__(self, "event_type", normalized_type)
        object.__setattr__(self, "occurred_at", self.occurred_at.astimezone(UTC))
        object.__setattr__(self, "details", redact_details(self.details))


__all__: list[str] = ["AuditEvent", "AuditEventType", "JSONValue", "redact_details"]



