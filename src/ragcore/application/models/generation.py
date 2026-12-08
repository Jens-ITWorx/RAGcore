"""Application orchestration for immutable generation profile activation.

Mirrors ``application.models.registry.EmbeddingProfileRegistry`` exactly:
register and activate by immutable UUID, never by a floating model name.
"""

from __future__ import annotations

from typing import Protocol
from uuid import UUID

from ragcore.domain.models import GenerationProfile


class GenerationProfileStore(Protocol):
    async def add(self, profile: GenerationProfile) -> None: ...

    async def get(self, profile_id: UUID) -> GenerationProfile | None: ...

    async def activate(self, profile_id: UUID) -> None: ...

    async def get_active(self) -> GenerationProfile | None: ...


class GenerationRegistryError(RuntimeError):
    """Base error for generation profile registration and activation failures."""


class DuplicateGenerationProfileError(GenerationRegistryError):
    """Raised when a profile identity is already registered."""


class GenerationProfileNotFoundError(GenerationRegistryError):
    """Raised when an exact profile ID cannot be resolved."""


class GenerationProfileRegistry:
    """Register and activate by immutable UUID, never by a floating model name."""

    def __init__(self, store: GenerationProfileStore) -> None:
        self._store = store

    async def register(self, profile: GenerationProfile) -> GenerationProfile:
        if await self._store.get(profile.id) is not None:
            raise DuplicateGenerationProfileError("generation profile ID is already registered")
        await self._store.add(profile)
        return profile

    async def activate(self, profile_id: UUID) -> GenerationProfile:
        profile = await self._store.get(profile_id)
        if profile is None:
            raise GenerationProfileNotFoundError("generation profile was not found")
        await self._store.activate(profile_id)
        return profile

    async def active(self) -> GenerationProfile:
        profile = await self._store.get_active()
        if profile is None:
            raise GenerationProfileNotFoundError("no generation profile is active")
        return profile


__all__ = [
    "DuplicateGenerationProfileError",
    "GenerationProfileNotFoundError",
    "GenerationProfileRegistry",
    "GenerationProfileStore",
    "GenerationRegistryError",
]
