"""Persistence and identity-state ports for credential use cases."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Protocol
from uuid import UUID

from ragcore.domain.control import ServiceAccount
from ragcore.domain.identity import ServiceAccountCredential


class CredentialRepository(Protocol):
    """Async persistence boundary for hashed service-account credentials."""

    async def lock_for_issuance(self, service_account_id: UUID) -> None: ...

    async def add(self, credential: ServiceAccountCredential) -> None: ...

    async def get(
        self, credential_id: UUID, service_account_id: UUID, workspace_id: UUID
    ) -> ServiceAccountCredential | None: ...

    async def get_by_id(self, credential_id: UUID) -> ServiceAccountCredential | None: ...

    async def list_active(
        self, service_account_id: UUID, workspace_id: UUID, now: datetime
    ) -> tuple[ServiceAccountCredential, ...]: ...

    async def revoke(
        self,
        credential_id: UUID,
        service_account_id: UUID,
        workspace_id: UUID,
        revoked_at: datetime,
    ) -> bool: ...


ServiceAccountLoader = Callable[[UUID], Awaitable[ServiceAccount | None]]
Clock = Callable[[], datetime]
TokenFactory = Callable[[UUID], str]

__all__ = ["Clock", "CredentialRepository", "ServiceAccountLoader", "TokenFactory"]
