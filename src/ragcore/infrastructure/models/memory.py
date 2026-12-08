"""Small async store used until a durable model-registry repository is introduced."""

from __future__ import annotations

import asyncio
from uuid import UUID

from ragcore.domain.models import EmbeddingProfile


class InMemoryEmbeddingProfileStore:
    """Process-local immutable store with exact-ID activation semantics."""

    def __init__(self) -> None:
        self._profiles: dict[UUID, EmbeddingProfile] = {}
        self._active_id: UUID | None = None
        self._lock = asyncio.Lock()

    async def add(self, profile: EmbeddingProfile) -> None:
        async with self._lock:
            if any(
                existing.profile == profile.profile and existing.version == profile.version
                for existing in self._profiles.values()
            ):
                raise ValueError("embedding profile logical revision is already registered")
            if profile.id in self._profiles:
                raise ValueError("embedding profile ID is already registered")
            self._profiles[profile.id] = profile

    async def get(self, profile_id: UUID) -> EmbeddingProfile | None:
        async with self._lock:
            return self._profiles.get(profile_id)

    async def activate(self, profile_id: UUID) -> None:
        async with self._lock:
            if profile_id not in self._profiles:
                raise KeyError("embedding profile was not found")
            self._active_id = profile_id

    async def get_active(self) -> EmbeddingProfile | None:
        async with self._lock:
            return self._profiles.get(self._active_id) if self._active_id else None
