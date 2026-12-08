"""Framework-independent OIDC identity and session entities.

Role mapping is deny-by-default by construction: :func:`map_roles` only ever
grants a :class:`~ragcore.domain.control.Role` for a group the caller's own
``group_roles`` mapping explicitly names. An unrecognized group contributes
nothing -- there is no fallback role, and an identity whose groups match
nothing at all simply ends up with an empty ``roles`` set, which the
existing :class:`~ragcore.application.authorization.AuthorizationService`
already treats as "denied for everything" (it has no separate "authenticated
but roleless" special case to bypass).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import UUID, uuid5

from ragcore.domain.control.entities import Role

_MAX_CLAIM_LENGTH = 320
_MAX_GROUPS = 100
_CSRF_TOKEN = re.compile(r"^[A-Za-z0-9_-]{32,128}$")
_SESSION_TOKEN_MIN_LENGTH = 32

# Fixed namespace for deriving a stable Principal-compatible UUID from an
# OIDC `sub` claim, which the spec only guarantees is an opaque string, not
# a UUID. uuid5 makes the derivation deterministic without a lookup table.
OIDC_SUBJECT_NAMESPACE = UUID("6f6d6373-6f69-6463-7375-626a656374ff")


def principal_id_for_subject(subject: str) -> UUID:
    return uuid5(OIDC_SUBJECT_NAMESPACE, subject)


class AuthError(ValueError):
    """Base error for invalid OIDC identity or session values."""


class InvalidOidcClaimsError(AuthError):
    pass


class InvalidSessionError(AuthError):
    pass


@dataclass(frozen=True, slots=True)
class OidcClaims:
    """Validated identity claims extracted from a verified ID token.

    Deliberately narrow: only what role mapping and session issuance need,
    never the raw token or unrelated claims.
    """

    subject: str
    email: str | None
    groups: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.subject or len(self.subject) > _MAX_CLAIM_LENGTH:
            raise InvalidOidcClaimsError("subject must be a non-empty bounded string")
        if self.email is not None and (not self.email or len(self.email) > _MAX_CLAIM_LENGTH):
            raise InvalidOidcClaimsError("email must be a non-empty bounded string when present")
        if len(self.groups) > _MAX_GROUPS:
            raise InvalidOidcClaimsError("groups exceeds the bounded count")
        if any(not group or len(group) > _MAX_CLAIM_LENGTH for group in self.groups):
            raise InvalidOidcClaimsError("every group must be a non-empty bounded string")


def map_roles(groups: Sequence[str], group_roles: Mapping[str, Role]) -> frozenset[Role]:
    """Map claimed groups to roles; an unrecognized group grants nothing."""

    return frozenset(group_roles[group] for group in groups if group in group_roles)


@dataclass(frozen=True, slots=True)
class Session:
    """An authenticated human session, deny-by-default if roles is empty."""

    id: UUID
    subject: str
    workspace_id: UUID
    issued_at: datetime
    expires_at: datetime
    csrf_token: str
    roles: frozenset[Role] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.id.int == 0:
            raise InvalidSessionError("session id must not be nil")
        if not self.subject or len(self.subject) > _MAX_CLAIM_LENGTH:
            raise InvalidSessionError("subject must be a non-empty bounded string")
        if self.workspace_id.int == 0:
            raise InvalidSessionError("workspace_id must not be nil")
        if self.issued_at.tzinfo is None or self.expires_at.tzinfo is None:
            raise InvalidSessionError("issued_at and expires_at must be timezone-aware")
        if self.expires_at <= self.issued_at:
            raise InvalidSessionError("expires_at must be after issued_at")
        if not _CSRF_TOKEN.fullmatch(self.csrf_token):
            raise InvalidSessionError("csrf_token must be a bounded url-safe token")
        object.__setattr__(self, "issued_at", self.issued_at.astimezone(UTC))
        object.__setattr__(self, "expires_at", self.expires_at.astimezone(UTC))
        object.__setattr__(self, "roles", frozenset(self.roles))

    @property
    def is_expired(self) -> bool:
        return datetime.now(UTC) >= self.expires_at


__all__ = [
    "AuthError",
    "InvalidOidcClaimsError",
    "InvalidSessionError",
    "OidcClaims",
    "Session",
    "map_roles",
]
