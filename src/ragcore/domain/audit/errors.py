"""Domain errors for audit event validation."""

from __future__ import annotations


class AuditError(ValueError):
    """Base error for invalid audit event data."""


class InvalidAuditEvent(AuditError):
    """Raised when an audit event violates the audit contract."""
