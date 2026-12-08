"""Framework-independent service-account credential entities."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import UUID

from ragcore.domain.control import Scope
from ragcore.domain.identity.errors import InvalidCredentialRecord


def _utc(value: datetime, field_name: str) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise InvalidCredentialRecord(f"{field_name} must be timezone-aware")


@dataclass(frozen=True, slots=True)
class ServiceAccountCredential:
    """Persisted credential metadata; plaintext tokens are deliberately absent."""

    id: UUID
    service_account_id: UUID
    workspace_id: UUID
    token_prefix: str
    token_digest: bytes = field(repr=False, compare=False)
    issue_sequence: int | None = None
    scopes: frozenset[Scope] = field(default_factory=frozenset)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    expires_at: datetime | None = None
    revoked_at: datetime | None = None

    def __post_init__(self) -> None:
        for field_name, field_value in (
            ("id", self.id),
            ("service_account_id", self.service_account_id),
            ("workspace_id", self.workspace_id),
        ):
            if not isinstance(field_value, UUID):
                raise InvalidCredentialRecord(f"{field_name} must be a UUID")
        if not self.token_prefix or len(self.token_prefix) > 32:
            raise InvalidCredentialRecord("token_prefix must be short and non-empty")
        if len(self.token_digest) != 32:
            raise InvalidCredentialRecord("token_digest must be a SHA-256 digest")
        try:
            normalized_scopes = frozenset(
                value if isinstance(value, Scope) else Scope(value) for value in self.scopes
            )
        except (TypeError, ValueError) as exc:
            raise InvalidCredentialRecord("scopes must use documented values") from exc
        object.__setattr__(self, "scopes", normalized_scopes)
        _utc(self.created_at, "created_at")
        for field_name, timestamp in (
            ("expires_at", self.expires_at),
            ("revoked_at", self.revoked_at),
        ):
            if timestamp is not None:
                _utc(timestamp, field_name)
        if self.expires_at is not None and self.expires_at <= self.created_at:
            raise InvalidCredentialRecord("expires_at must be after created_at")

    def is_active(self, now: datetime) -> bool:
        """Return whether this record is currently usable."""

        _utc(now, "now")
        return self.revoked_at is None and (self.expires_at is None or self.expires_at > now)


@dataclass(frozen=True, slots=True)
class AuthenticatedServiceAccount:
    """Safe authentication result without the bearer token."""

    credential_id: UUID
    service_account_id: UUID
    workspace_id: UUID
    scopes: frozenset[Scope]
    application_id: UUID


@dataclass(frozen=True, slots=True)
class IssuedCredential:
    """Issue response; plaintext exists only in this one-time application result."""

    credential: ServiceAccountCredential
    token: str = field(repr=False)


__all__ = [
    "AuthenticatedServiceAccount",
    "IssuedCredential",
    "ServiceAccountCredential",
]
