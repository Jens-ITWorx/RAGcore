"""Application orchestration for immutable embedding profile activation."""

from __future__ import annotations

from uuid import UUID

from ragcore.application.models.ports import EmbeddingProfileStore
from ragcore.domain.models import EmbeddingProfile


class ModelRegistryError(RuntimeError):
    """Base error for profile registration and activation failures."""


class DuplicateEmbeddingProfileError(ModelRegistryError):
    """Raised when a profile identity is already registered."""


class EmbeddingProfileNotFoundError(ModelRegistryError):
    """Raised when an exact profile ID cannot be resolved."""


class EmbeddingProfileRegistry:
    """Register and activate by immutable UUID, never by a floating model name."""

    def __init__(self, store: EmbeddingProfileStore) -> None:
        self._store = store

    async def register(self, profile: EmbeddingProfile) -> EmbeddingProfile:
        if await self._store.get(profile.id) is not None:
            raise DuplicateEmbeddingProfileError("embedding profile ID is already registered")
        await self._store.add(profile)
        return profile

    async def activate(self, profile_id: UUID) -> EmbeddingProfile:
        profile = await self._store.get(profile_id)
        if profile is None:
            raise EmbeddingProfileNotFoundError("embedding profile was not found")
        await self._store.activate(profile_id)
        return profile

    async def active(self) -> EmbeddingProfile:
        profile = await self._store.get_active()
        if profile is None:
            raise EmbeddingProfileNotFoundError("no embedding profile is active")
        return profile


__all__ = [
    "DuplicateEmbeddingProfileError",
    "EmbeddingProfileNotFoundError",
    "EmbeddingProfileRegistry",
    "ModelRegistryError",
]
