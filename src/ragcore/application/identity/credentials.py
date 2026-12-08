"""Service-account credential issuance, verification and revocation."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import re
import secrets
from collections.abc import Iterable
from datetime import UTC, datetime
from uuid import UUID, uuid4

from ragcore.application.identity.ports import (
    Clock,
    CredentialRepository,
    ServiceAccountLoader,
    TokenFactory,
)
from ragcore.domain.control import Scope, ServiceAccount
from ragcore.domain.identity import (
    AuthenticatedServiceAccount,
    CredentialLimitExceeded,
    CredentialScopeViolation,
    IssuedCredential,
    ServiceAccountCredential,
)

_TOKEN_PATTERN = re.compile(r"^rc_sa_([0-9a-f]{32})_([A-Za-z0-9_-]{43})$")
_MAX_ACTIVE_CREDENTIALS = 2


def utc_now() -> datetime:
    """Return an injectable UTC clock default."""

    return datetime.now(UTC)


def default_token_factory(credential_id: UUID) -> str:
    """Create a 256-bit bearer secret with an opaque credential identifier."""

    return f"rc_sa_{credential_id.hex}_{secrets.token_urlsafe(32)}"


class ServiceAccountCredentialService:
    """Application use cases for bearer credential lifecycle management."""

    def __init__(
        self,
        repository: CredentialRepository,
        pepper: str,
        service_account_loader: ServiceAccountLoader,
        *,
        clock: Clock = utc_now,
        token_factory: TokenFactory = default_token_factory,
    ) -> None:
        if len(pepper) < 32:
            raise ValueError("credential pepper must be at least 32 characters")
        self._repository = repository
        self._service_account_loader = service_account_loader
        self._pepper = pepper.encode("utf-8")
        self._clock = clock
        self._token_factory = token_factory
        self._issuance_lock = asyncio.Lock()

    async def issue(
        self,
        service_account: ServiceAccount,
        *,
        scopes: Iterable[Scope],
        expires_at: datetime | None = None,
        rotate: bool = False,
    ) -> IssuedCredential:
        """Issue a credential and return its plaintext exactly to the caller."""

        now = self._clock()
        requested_scopes = frozenset(scopes)
        if expires_at is not None and (expires_at.tzinfo is None or expires_at.utcoffset() is None):
            raise ValueError("expires_at must be timezone-aware")
        if expires_at is not None and expires_at <= now:
            raise ValueError("expires_at must be in the future")

        await self._issuance_lock.acquire()
        try:
            authoritative = await self._service_account_loader(service_account.id)
            if (
                authoritative is None
                or not authoritative.active
                or authoritative.id != service_account.id
                or authoritative.workspace_id != service_account.workspace_id
            ):
                raise ValueError("authoritative service-account state rejected issuance")
            service_account = authoritative
            if not requested_scopes.issubset(service_account.scopes):
                raise CredentialScopeViolation("credential scopes exceed service-account scopes")
            now = self._clock()
            await self._repository.lock_for_issuance(service_account.id)
            active = await self._repository.list_active(
                service_account.id, service_account.workspace_id, now
            )
            if len(active) >= _MAX_ACTIVE_CREDENTIALS:
                if not rotate:
                    raise CredentialLimitExceeded("at most two active credentials may overlap")
                for old in sorted(
                    active, key=lambda item: (item.created_at, item.issue_sequence or 0, item.id)
                )[: len(active) - _MAX_ACTIVE_CREDENTIALS + 1]:
                    await self._repository.revoke(
                        old.id, service_account.id, service_account.workspace_id, now
                    )

            credential_id = uuid4()
            token = self._token_factory(credential_id)
            parsed = _TOKEN_PATTERN.fullmatch(token)
            if parsed is None or parsed.group(1) != credential_id.hex:
                raise ValueError("token_factory returned an invalid credential token")
            credential = ServiceAccountCredential(
                id=credential_id,
                service_account_id=service_account.id,
                workspace_id=service_account.workspace_id,
                token_prefix=token[:12],
                token_digest=self._digest(token),
                scopes=requested_scopes,
                created_at=now,
                expires_at=expires_at,
            )
            await self._repository.add(credential)
            return IssuedCredential(credential=credential, token=token)
        finally:
            self._issuance_lock.release()

    async def verify(
        self,
        token: str,
        *,
        service_account: ServiceAccount,
        required_scopes: Iterable[Scope] = (),
        now: datetime | None = None,
    ) -> AuthenticatedServiceAccount | None:
        """Verify a token without revealing why rejected credentials failed."""

        if not service_account.active:
            return None
        parsed = _TOKEN_PATTERN.fullmatch(token)
        if parsed is None:
            return None
        try:
            credential_id = UUID(hex=parsed.group(1))
        except ValueError:
            return None
        credential = await self._repository.get(
            credential_id, service_account.id, service_account.workspace_id
        )
        if credential is None:
            return None
        if not hmac.compare_digest(credential.token_digest, self._digest(token)):
            return None
        authoritative = await self._service_account_loader(credential.service_account_id)
        if (
            authoritative is None
            or not authoritative.active
            or authoritative.id != service_account.id
            or authoritative.workspace_id != service_account.workspace_id
        ):
            return None
        check_at = self._clock() if now is None else now
        if not credential.is_active(check_at):
            return None
        requested_scopes = frozenset(required_scopes)
        effective_scopes = credential.scopes & authoritative.scopes
        if not requested_scopes.issubset(effective_scopes):
            return None
        return AuthenticatedServiceAccount(
            credential_id=credential.id,
            service_account_id=credential.service_account_id,
            workspace_id=credential.workspace_id,
            scopes=effective_scopes,
            application_id=authoritative.application_id,
        )

    async def authenticate(
        self,
        token: str,
        *,
        required_scopes: Iterable[Scope] = (),
        now: datetime | None = None,
    ) -> AuthenticatedServiceAccount | None:
        """Verify a bearer token without a caller-supplied service account.

        Used by API surfaces that only have the raw `Authorization` header
        (e.g. machine-to-machine callers such as n8n), unlike `verify()`
        which is used by session-authenticated flows that already know
        which service account they expect.
        """

        parsed = _TOKEN_PATTERN.fullmatch(token)
        if parsed is None:
            return None
        try:
            credential_id = UUID(hex=parsed.group(1))
        except ValueError:
            return None
        credential = await self._repository.get_by_id(credential_id)
        if credential is None:
            return None
        if not hmac.compare_digest(credential.token_digest, self._digest(token)):
            return None
        authoritative = await self._service_account_loader(credential.service_account_id)
        if authoritative is None or not authoritative.active:
            return None
        check_at = self._clock() if now is None else now
        if not credential.is_active(check_at):
            return None
        requested_scopes = frozenset(required_scopes)
        effective_scopes = credential.scopes & authoritative.scopes
        if not requested_scopes.issubset(effective_scopes):
            return None
        return AuthenticatedServiceAccount(
            credential_id=credential.id,
            service_account_id=credential.service_account_id,
            workspace_id=credential.workspace_id,
            scopes=effective_scopes,
            application_id=authoritative.application_id,
        )

    async def revoke(self, credential_id: UUID, service_account: ServiceAccount) -> bool:
        """Revoke an owned credential without exposing whether an ID exists."""

        return await self._repository.revoke(
            credential_id, service_account.id, service_account.workspace_id, self._clock()
        )

    def _digest(self, token: str) -> bytes:
        return hmac.new(self._pepper, token.encode("utf-8"), hashlib.sha256).digest()


__all__ = ["ServiceAccountCredentialService", "default_token_factory", "utc_now"]
