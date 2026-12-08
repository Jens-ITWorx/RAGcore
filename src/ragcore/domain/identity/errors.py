"""Typed errors for service-account credential lifecycle operations."""

from __future__ import annotations


class CredentialError(ValueError):
    """Base error for rejected credential lifecycle operations."""


class CredentialScopeViolation(CredentialError):
    """Requested credential scopes exceed the owning service account."""


class CredentialLimitExceeded(CredentialError):
    """Issuance would exceed the two-credential rotation overlap."""


class InvalidCredentialRecord(CredentialError):
    """A persisted credential record violates its domain invariants."""
