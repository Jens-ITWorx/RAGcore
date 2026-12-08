"""Application-facing orchestration for secure upload acceptance."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol
from uuid import UUID, uuid4

from ragcore.application.jobs import JobService
from ragcore.application.storage import BlobStorage
from ragcore.domain.authorization import Principal
from ragcore.domain.control import KnowledgeSpace

from .policy import UploadPolicy, UploadReader


class UploadTargetAuthorizer(Protocol):
    async def authorize_upload_target(
        self, principal: Principal, space_id: UUID
    ) -> KnowledgeSpace: ...


@dataclass(frozen=True, slots=True)
class UploadAccepted:
    job_id: UUID
    status_url: str

    def as_dict(self) -> dict[str, str]:
        return {"job_id": str(self.job_id), "status_url": self.status_url}


class UploadIdempotencyStore:
    """Process-local replay store shared by upload requests in one API process."""

    def __init__(self) -> None:
        self._records: dict[tuple[UUID, str], tuple[str, UploadAccepted]] = {}
        self._locks: dict[tuple[UUID, str], asyncio.Lock] = {}

    @asynccontextmanager
    async def lock(self, principal_id: UUID, key: str) -> AsyncIterator[None]:
        lock_key = (principal_id, key)
        lock = self._locks.setdefault(lock_key, asyncio.Lock())
        async with lock:
            yield

    def get(self, principal_id: UUID, key: str) -> tuple[str, UploadAccepted] | None:
        return self._records.get((principal_id, key))

    def put(self, principal_id: UUID, key: str, fingerprint: str, value: UploadAccepted) -> None:
        self._records[(principal_id, key)] = (fingerprint, value)


class UploadService:
    """Authorize, persist and enqueue one immutable upload."""

    def __init__(
        self,
        blob_storage: BlobStorage,
        jobs: JobService,
        *,
        policy: UploadPolicy | None = None,
        idempotency: UploadIdempotencyStore | None = None,
    ) -> None:
        self._blob_storage = blob_storage
        self._jobs = jobs
        self._policy = policy or UploadPolicy()
        self._idempotency = idempotency or UploadIdempotencyStore()

    async def accept(
        self,
        principal: Principal,
        target_authorizer: UploadTargetAuthorizer,
        *,
        space_id: UUID,
        source_id: UUID | None,
        idempotency_key: str,
        upload: UploadReader,
        filename: str | None,
        content_type: str | None,
        content_length: int | None,
        trace_id: str,
        external_id: str | None = None,
        locale: str | None = None,
    ) -> UploadAccepted:
        await target_authorizer.authorize_upload_target(principal, space_id)
        metadata = self._policy.validate_metadata(filename, content_type, content_length)
        fingerprint = self._fingerprint(
            space_id,
            source_id,
            metadata.filename,
            metadata.media_type,
            metadata.content_length,
            external_id,
        )
        async with self._idempotency.lock(principal.id, idempotency_key):
            existing = self._idempotency.get(principal.id, idempotency_key)
            if existing is not None:
                if existing[0] != fingerprint:
                    raise UploadIdempotencyConflict
                return existing[1]
            stream = await self._policy.prepare(upload, metadata)
            reference = await self._blob_storage.put(
                stream,
                media_type=metadata.media_type,
                original_name=metadata.filename,
            )
            job = await self._jobs.enqueue(
                job_id=uuid4(),
                workspace_id=principal.workspace_id,
                operation="ingest_upload",
                target_key=reference.digest,
                profile_version="upload-v1",
                payload={
                    "blob_digest": reference.digest,
                    "blob_storage_key": reference.storage_key,
                    "content_length": reference.size,
                    "media_type": metadata.media_type,
                    "original_name": metadata.filename,
                    "source_id": str(source_id) if source_id is not None else None,
                    "external_id": external_id,
                    "locale": locale,
                    "space_id": str(space_id),
                    "workspace_id": str(principal.workspace_id),
                },
                idempotency_key=f"upload:{principal.id}:{idempotency_key}",
                available_at=datetime.now(UTC),
                trace_id=trace_id,
            )
            accepted = UploadAccepted(job.id, f"/v1/jobs/{job.id}")
            self._idempotency.put(principal.id, idempotency_key, fingerprint, accepted)
            return accepted

    @staticmethod
    def _fingerprint(
        space_id: UUID,
        source_id: UUID | None,
        filename: str,
        media_type: str,
        content_length: int,
        external_id: str | None = None,
    ) -> str:
        value = "|".join(
            (
                str(space_id),
                str(source_id) if source_id is not None else "",
                filename,
                media_type,
                str(content_length),
                external_id or "",
            )
        )
        return hashlib.sha256(value.encode("utf-8")).hexdigest()


class UploadIdempotencyConflict(ValueError):
    """Raised when a key is reused for different upload metadata."""


__all__ = [
    "UploadAccepted",
    "UploadIdempotencyConflict",
    "UploadIdempotencyStore",
    "UploadService",
    "UploadTargetAuthorizer",
]
