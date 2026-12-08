"""Persistence port for immutable embedding profiles."""

from __future__ import annotations

from typing import Protocol
from uuid import UUID

from ragcore.domain.models import EmbeddingProfile


class EmbeddingProfileStore(Protocol):
    async def add(self, profile: EmbeddingProfile) -> None: ...

    async def get(self, profile_id: UUID) -> EmbeddingProfile | None: ...

    async def activate(self, profile_id: UUID) -> None: ...

    async def get_active(self) -> EmbeddingProfile | None: ...
