"""Deterministic in-process repository for isolated security tests."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from uuid import UUID

from ragcore.domain.identity import ServiceAccountCredential


class InMemoryCredentialRepository:
    """Repository adapter that stores only credential records, never plaintext."""

    def __init__(self) -> None:
        self._records: dict[UUID, ServiceAccountCredential] = {}
        self._next_sequence = 1

    async def lock_for_issuance(self, service_account_id: UUID) -> None:
        """In-memory adapter relies on the application service lock."""

    async def add(self, credential: ServiceAccountCredential) -> None:
        if credential.issue_sequence is None:
            credential = replace(credential, issue_sequence=self._next_sequence)
            self._next_sequence += 1
        self._records[credential.id] = credential

    async def get(
        self, credential_id: UUID, service_account_id: UUID, workspace_id: UUID
    ) -> ServiceAccountCredential | None:
        record = self._records.get(credential_id)
        if (
            record is None
            or record.service_account_id != service_account_id
            or record.workspace_id != workspace_id
        ):
            return None
        return record

    async def get_by_id(self, credential_id: UUID) -> ServiceAccountCredential | None:
        return self._records.get(credential_id)

    async def list_active(
        self, service_account_id: UUID, workspace_id: UUID, now: datetime
    ) -> tuple[ServiceAccountCredential, ...]:
        return tuple(
            record
            for record in self._records.values()
            if record.service_account_id == service_account_id
            and record.workspace_id == workspace_id
            and record.is_active(now)
        )

    async def revoke(
        self,
        credential_id: UUID,
        service_account_id: UUID,
        workspace_id: UUID,
        revoked_at: datetime,
    ) -> bool:
        record = self._records.get(credential_id)
        if (
            record is None
            or record.service_account_id != service_account_id
            or record.workspace_id != workspace_id
            or record.revoked_at is not None
        ):
            return False
        self._records[credential_id] = replace(record, revoked_at=revoked_at)
        return True

    def snapshot(self) -> tuple[ServiceAccountCredential, ...]:
        """Return metadata for tests without exposing a plaintext token."""

        return tuple(self._records.values())


__all__ = ["InMemoryCredentialRepository"]
