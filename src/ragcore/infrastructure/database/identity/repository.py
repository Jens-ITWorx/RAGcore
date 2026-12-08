"""Database adapters for credential records."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import insert, or_, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from ragcore.domain.control import Scope
from ragcore.domain.identity import ServiceAccountCredential
from ragcore.infrastructure.database.identity.tables import credentials


def _record(row: Mapping[Any, Any]) -> ServiceAccountCredential:
    return ServiceAccountCredential(
        id=row["id"],
        service_account_id=row["service_account_id"],
        workspace_id=row["workspace_id"],
        token_prefix=row["token_prefix"],
        token_digest=bytes(row["token_digest"]),
        issue_sequence=row["issue_sequence"],
        scopes=frozenset(Scope(value) for value in row["scopes"]),
        created_at=row["created_at"],
        expires_at=row["expires_at"],
        revoked_at=row["revoked_at"],
    )


class PostgresCredentialRepository:
    """Persist only credential metadata and peppered token digests."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def lock_for_issuance(self, service_account_id: UUID) -> None:
        await self._session.execute(
            text(
                "SELECT pg_advisory_xact_lock("
                "hashtextextended(CAST(:service_account_id AS text), 0))"
            ),
            {"service_account_id": str(service_account_id)},
        )

    async def add(self, credential: ServiceAccountCredential) -> None:
        values: dict[str, Any] = {
            "id": credential.id,
            "service_account_id": credential.service_account_id,
            "workspace_id": credential.workspace_id,
            "token_prefix": credential.token_prefix,
            "token_digest": credential.token_digest,
            "scopes": sorted(scope.value for scope in credential.scopes),
            "created_at": credential.created_at,
            "expires_at": credential.expires_at,
            "revoked_at": credential.revoked_at,
        }
        if credential.issue_sequence is not None:
            values["issue_sequence"] = credential.issue_sequence
        await self._session.execute(insert(credentials).values(values))

    async def get(
        self, credential_id: UUID, service_account_id: UUID, workspace_id: UUID
    ) -> ServiceAccountCredential | None:
        result = await self._session.execute(
            select(credentials).where(
                credentials.c.id == credential_id,
                credentials.c.service_account_id == service_account_id,
                credentials.c.workspace_id == workspace_id,
            )
        )
        row = result.mappings().first()
        return _record(row) if row else None

    async def get_by_id(self, credential_id: UUID) -> ServiceAccountCredential | None:
        result = await self._session.execute(
            select(credentials).where(credentials.c.id == credential_id)
        )
        row = result.mappings().first()
        return _record(row) if row else None

    async def list_active(
        self, service_account_id: UUID, workspace_id: UUID, now: datetime
    ) -> tuple[ServiceAccountCredential, ...]:
        result = await self._session.execute(
            select(credentials)
            .where(
                credentials.c.service_account_id == service_account_id,
                credentials.c.workspace_id == workspace_id,
                credentials.c.revoked_at.is_(None),
                or_(credentials.c.expires_at.is_(None), credentials.c.expires_at > now),
            )
            .order_by(credentials.c.issue_sequence)
        )
        return tuple(_record(row) for row in result.mappings())

    async def revoke(
        self,
        credential_id: UUID,
        service_account_id: UUID,
        workspace_id: UUID,
        revoked_at: datetime,
    ) -> bool:
        result = await self._session.execute(
            update(credentials)
            .where(
                credentials.c.id == credential_id,
                credentials.c.service_account_id == service_account_id,
                credentials.c.workspace_id == workspace_id,
                credentials.c.revoked_at.is_(None),
            )
            .values(revoked_at=revoked_at)
            .returning(credentials.c.id)
        )
        return result.first() is not None


__all__ = ["PostgresCredentialRepository"]
