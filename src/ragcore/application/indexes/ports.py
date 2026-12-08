"""Ports for authoritative index sources, derived-index storage and locking."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import datetime, timedelta
from typing import Protocol
from uuid import UUID

from .models import (
    CollectionProfileLike,
    IndexOperationStatus,
    IndexPointLike,
    MalformedIndexPoint,
    StoredIndexPoint,
)


class AuthoritativeIndexSource(Protocol):
    def iter_points(
        self, profile: CollectionProfileLike
    ) -> AsyncIterator[IndexPointLike]: ...


class GoldenSmokeRunner(Protocol):
    async def run(self, profile: CollectionProfileLike) -> None: ...


class DerivedIndexStore(Protocol):
    async def create_shadow(self, profile: CollectionProfileLike) -> None: ...

    async def delete_shadow(self, profile: CollectionProfileLike) -> None: ...

    async def upsert_points(
        self, profile: CollectionProfileLike, points: Sequence[IndexPointLike]
    ) -> None: ...

    async def delete_points(
        self, profile: CollectionProfileLike, point_ids: Sequence[UUID]
    ) -> None: ...

    async def delete_raw_points(
        self, profile: CollectionProfileLike, raw_ids: Sequence[str]
    ) -> None: ...

    async def count_points(self, profile: CollectionProfileLike) -> int: ...

    async def list_points(
        self, profile: CollectionProfileLike
    ) -> tuple[tuple[StoredIndexPoint, ...], tuple[MalformedIndexPoint, ...]]: ...

    async def current_alias_target(self, alias_name: str) -> str | None: ...

    async def activate(self, profile: CollectionProfileLike) -> None: ...

    async def rollback(
        self, alias_name: str, previous_collection: str | None
    ) -> None: ...


class IndexOperationStore(Protocol):
    """Distributed, per-alias mutex and saga log backed by PostgreSQL.

    ``begin`` is a single, non-blocking acquisition attempt: it returns the new
    operation id when the alias was free (or its previous holder's lease had
    expired), or ``None`` when another operation currently holds it. Callers own
    the bounded retry/backoff loop so acquisition timing stays injectable and
    testable.
    """

    async def begin(
        self,
        *,
        alias_name: str,
        operation: str,
        collection_name: str,
        owner_token: str,
        now: datetime,
        lease_duration: timedelta,
    ) -> UUID | None: ...

    async def set_previous_collection(
        self,
        operation_id: UUID,
        owner_token: str,
        previous_collection: str | None,
        *,
        now: datetime,
    ) -> None: ...

    async def record_step(
        self,
        operation_id: UUID,
        owner_token: str,
        step: str,
        *,
        now: datetime,
        details: Mapping[str, object] | None = None,
    ) -> None: ...

    async def finish(
        self,
        operation_id: UUID,
        owner_token: str,
        status: IndexOperationStatus,
        *,
        now: datetime,
        error_code: str | None = None,
        error_details: Mapping[str, object] | None = None,
    ) -> bool: ...


__all__ = [
    "AuthoritativeIndexSource",
    "DerivedIndexStore",
    "GoldenSmokeRunner",
    "IndexOperationStore",
]
