"""Real Postgres coverage for the generation profile registry store."""

from __future__ import annotations

from collections.abc import AsyncIterator
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from ragcore.config import Settings
from ragcore.domain.control.entities import DataPolicy
from ragcore.domain.models import GenerationProfile, GenerationProvider
from ragcore.infrastructure.database import create_database_engine, create_session_factory
from ragcore.infrastructure.database.models.generation import (
    GenerationProfileRepositoryError,
    PostgresGenerationProfileStore,
)

pytestmark = pytest.mark.integration


def _profile(**overrides: object) -> GenerationProfile:
    values: dict[str, object] = {
        "id": uuid4(),
        "profile": "answer-hybrid",
        "version": uuid4().hex[:12],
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


@pytest.fixture
async def db_engine() -> AsyncIterator[AsyncEngine]:
    engine = create_database_engine(Settings(env="test"))
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest.fixture
async def store(db_engine: AsyncEngine) -> AsyncIterator[PostgresGenerationProfileStore]:
    async with db_engine.connect() as connection:
        await connection.execute(text("TRUNCATE models.generation_profiles"))
        await connection.commit()
    yield PostgresGenerationProfileStore(create_session_factory(db_engine))


async def test_add_and_get_round_trip(store: PostgresGenerationProfileStore) -> None:
    profile = _profile()
    await store.add(profile)
    fetched = await store.get(profile.id)
    assert fetched == profile


async def test_get_returns_none_for_an_unknown_id(store: PostgresGenerationProfileStore) -> None:
    assert await store.get(uuid4()) is None


async def test_adding_the_same_id_twice_is_rejected(store: PostgresGenerationProfileStore) -> None:
    profile = _profile()
    await store.add(profile)
    with pytest.raises(GenerationProfileRepositoryError):
        await store.add(profile)


async def test_adding_the_same_profile_version_twice_is_rejected(
    store: PostgresGenerationProfileStore,
) -> None:
    profile = _profile()
    await store.add(profile)
    with pytest.raises(GenerationProfileRepositoryError):
        await store.add(_profile(id=uuid4(), profile=profile.profile, version=profile.version))


async def test_activate_requires_a_registered_profile(
    store: PostgresGenerationProfileStore,
) -> None:
    with pytest.raises(GenerationProfileRepositoryError):
        await store.activate(uuid4())


async def test_activating_a_second_profile_deactivates_the_first(
    store: PostgresGenerationProfileStore,
) -> None:
    first = _profile()
    second = _profile(id=uuid4(), version=uuid4().hex[:12])
    await store.add(first)
    await store.add(second)

    await store.activate(first.id)
    assert (await store.get_active()).id == first.id  # type: ignore[union-attr]

    await store.activate(second.id)
    active = await store.get_active()
    assert active is not None
    assert active.id == second.id


async def test_get_active_returns_none_when_nothing_is_activated(
    store: PostgresGenerationProfileStore,
) -> None:
    assert await store.get_active() is None
