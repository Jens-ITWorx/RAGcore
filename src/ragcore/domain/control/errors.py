"""Errors raised by control-plane domain rules."""

from __future__ import annotations


class DomainError(ValueError):
    """Base error for invalid domain state."""


class InvalidEntity(DomainError):
    """Raised when an entity violates its own invariants."""


class CrossWorkspaceRelationship(DomainError):
    """Raised when related control-plane entities cross workspace boundaries."""
