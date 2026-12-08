from __future__ import annotations

import json
from uuid import UUID, uuid4

import httpx
import pytest

from ragcore.application.models import GenerationProfileRegistry
from ragcore.domain.control.entities import DataPolicy
from ragcore.domain.models import GenerationProfile, GenerationProvider
from ragcore.infrastructure.models.answer_generator import (
    AnswerGenerationUnavailableError,
    OllamaAnswerGenerator,
)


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
        "context_limit": 4096,
        "max_output_tokens": 512,
        "temperature": 0.2,
        "data_policy": DataPolicy.LOCAL_ONLY,
        "timeout_seconds": 5.0,
        "max_retries": 0,
    }
    values.update(overrides)
    return GenerationProfile(**values)


def _ndjson(*lines: dict[str, object]) -> bytes:
    return b"\n".join(json.dumps(line).encode() for line in lines)


def _client(handler) -> httpx.AsyncClient:  # type: ignore[no-untyped-def]
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False)


@pytest.mark.asyncio
async def test_generates_text_from_the_active_profile() -> None:
    store = InMemoryGenerationProfileStore()
    registry = GenerationProfileRegistry(store)
    profile = await registry.register(_profile())
    await registry.activate(profile.id)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_ndjson(
                {"response": "Restart the ", "done": False},
                {"response": "payment service.", "done": True},
            ),
        )

    generator = OllamaAnswerGenerator(registry, _client(handler), base_url="http://ollama")
    text = await generator.generate(
        prompt="How do I restart it?", generation_profile="anything", spaces=()
    )
    assert text == "Restart the payment service."


@pytest.mark.asyncio
async def test_raises_when_no_active_profile() -> None:
    registry = GenerationProfileRegistry(InMemoryGenerationProfileStore())

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("must not call Ollama without an active profile")

    generator = OllamaAnswerGenerator(registry, _client(handler), base_url="http://ollama")
    with pytest.raises(AnswerGenerationUnavailableError):
        await generator.generate(prompt="anything", generation_profile="anything", spaces=())


@pytest.mark.asyncio
async def test_raises_when_the_provider_rejects_the_request() -> None:
    store = InMemoryGenerationProfileStore()
    registry = GenerationProfileRegistry(store)
    profile = await registry.register(_profile())
    await registry.activate(profile.id)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "model not found"})

    generator = OllamaAnswerGenerator(registry, _client(handler), base_url="http://ollama")
    with pytest.raises(AnswerGenerationUnavailableError):
        await generator.generate(prompt="anything", generation_profile="anything", spaces=())
