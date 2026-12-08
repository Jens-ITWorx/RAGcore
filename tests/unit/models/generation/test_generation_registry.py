from __future__ import annotations

from uuid import UUID, uuid4

import pytest

from ragcore.application.models import (
    DuplicateGenerationProfileError,
    GenerationProfileNotFoundError,
    GenerationProfileRegistry,
)
from ragcore.domain.control.entities import DataPolicy
from ragcore.domain.models import GenerationProfile, GenerationProvider


class InMemoryGenerationProfileStore:
    def __init__(self) -> None:
        self._profiles: dict[UUID, GenerationProfile] = {}
        self._active_id: UUID | None = None

    async def add(self, profile: GenerationProfile) -> None:
        self._profiles[profile.id] = profile

    async def get(self, profile_id: UUID) -> GenerationProfile | None:
        return self._profiles.get(profile_id)

    async def activate(self, profile_id: UUID) -> None:
        self._active_id = profile_id

    async def get_active(self) -> GenerationProfile | None:
        return self._profiles.get(self._active_id) if self._active_id else None


def _profile(**overrides: object) -> GenerationProfile:
    values: dict[str, object] = {
        "id": uuid4(),
        "profile": "answer-hybrid",
        "version": "v1",
        "provider": GenerationProvider.OLLAMA,
        "model_identifier": "llama3.1:8b-instruct-q4_0",
        "model_digest": "a" * 64,
        "context_limit": 8192,
        "max_output_tokens": 1024,
        "temperature": 0.4,
        "data_policy": DataPolicy.LOCAL_ONLY,
    }
    values.update(overrides)
    return GenerationProfile(**values)


@pytest.mark.asyncio
async def test_register_persists_a_new_profile() -> None:
    registry = GenerationProfileRegistry(InMemoryGenerationProfileStore())
    profile = _profile()
    registered = await registry.register(profile)
    assert registered.id == profile.id


@pytest.mark.asyncio
async def test_register_rejects_a_duplicate_id() -> None:
    store = InMemoryGenerationProfileStore()
    registry = GenerationProfileRegistry(store)
    profile = _profile()
    await registry.register(profile)
    with pytest.raises(DuplicateGenerationProfileError):
        await registry.register(profile)


@pytest.mark.asyncio
async def test_activate_requires_a_registered_profile() -> None:
    registry = GenerationProfileRegistry(InMemoryGenerationProfileStore())
    with pytest.raises(GenerationProfileNotFoundError):
        await registry.activate(uuid4())


@pytest.mark.asyncio
async def test_active_requires_something_activated_first() -> None:
    store = InMemoryGenerationProfileStore()
    registry = GenerationProfileRegistry(store)
    profile = await registry.register(_profile())
    with pytest.raises(GenerationProfileNotFoundError):
        await registry.active()

    activated = await registry.activate(profile.id)
    assert activated.id == profile.id
    assert (await registry.active()).id == profile.id


@pytest.mark.asyncio
async def test_activating_a_second_profile_replaces_the_active_one() -> None:
    store = InMemoryGenerationProfileStore()
    registry = GenerationProfileRegistry(store)
    first = await registry.register(_profile())
    second = await registry.register(_profile(id=uuid4(), version="v2"))
    await registry.activate(first.id)
    await registry.activate(second.id)
    assert (await registry.active()).id == second.id
