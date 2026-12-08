from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from ragcore.config import Settings
from ragcore.domain.control import DataPolicy
from ragcore.domain.models import EmbeddingProfile, EmbeddingProvider
from ragcore.infrastructure.models.embedding_factory import (
    EmbeddingAdapterFactory,
    create_embedding_adapter_factory,
)
from ragcore.infrastructure.models.ollama import EmbeddingProviderError


def ollama_profile() -> EmbeddingProfile:
    return EmbeddingProfile(
        id=uuid4(),
        profile="test-ollama",
        version="v1",
        provider=EmbeddingProvider.OLLAMA,
        model_identifier="nomic-embed-text:v1",
        model_digest="a" * 64,
        dimensions=2,
        context_limit=8192,
        tokenizer="sentencepiece-v1",
        data_policy=DataPolicy.LOCAL_ONLY,
        document_prefix="doc: ",
        query_prefix="query: ",
    )


def modelforge_profile(**changes: object) -> EmbeddingProfile:
    values: dict[str, object] = {
        "id": uuid4(),
        "profile": "test-modelforge",
        "version": "v1",
        "provider": EmbeddingProvider.MODELFORGE,
        "model_identifier": "rag.embedding@1",
        "model_digest": "b" * 64,
        "dimensions": 3,
        "context_limit": 8192,
        "tokenizer": "capability-managed",
        "data_policy": DataPolicy.LOCAL_ONLY,
        "max_retries": 0,
        "embedding_space_id": uuid4(),
    }
    values.update(changes)
    return EmbeddingProfile(**values)


def gateway_response(profile: EmbeddingProfile, count: int) -> dict[str, object]:
    return {
        "capability": "rag.embedding@1",
        "dimension": profile.dimensions,
        "normalized": True,
        "embedding_space_id": str(profile.embedding_space_id),
        "data": [[1.0, 0.0, 0.0] for _ in range(count)],
        "request_id": str(uuid4()),
    }


def factory(
    client: httpx.AsyncClient,
    *,
    credential_file: Path,
    modelforge_base_url: str = "http://modelforge:8000",
    experiment_route: str | None = None,
) -> EmbeddingAdapterFactory:
    settings = Settings(
        env="test",
        ollama_url="http://ollama:11434",
        modelforge_base_url=modelforge_base_url,
        modelforge_credential_file=credential_file,
        modelforge_embedding_capability="rag.embedding@1",
        modelforge_embedding_experiment_route=experiment_route,
    )
    return create_embedding_adapter_factory(settings=settings, http_client=client)


def write_credential(path: Path) -> None:
    path.write_text("mf_" + "x" * 48, encoding="utf-8")
    path.chmod(0o600)


@pytest.mark.asyncio
async def test_factory_routes_modelforge_profile_to_pinned_capability(tmp_path: Path) -> None:
    profile = modelforge_profile()
    credential_file = tmp_path / "credential"
    write_credential(credential_file)
    seen: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = json.loads(request.content)
        return httpx.Response(200, json=gateway_response(profile, len(body["input"])))

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), follow_redirects=False
    ) as client:
        adapter = factory(client, credential_file=credential_file)(profile)
        vectors = await adapter.embed(["question"], query=True)

    assert vectors == ((1.0, 0.0, 0.0),)
    assert len(seen) == 1
    assert seen[0].url.host == "modelforge"
    assert seen[0].url.path == "/api/v1/capabilities/rag.embedding@1/invoke"
    assert json.loads(seen[0].content) == {"input": ["question"], "input_type": "query"}
    assert seen[0].headers["authorization"].startswith("Bearer mf_")


@pytest.mark.asyncio
async def test_factory_routes_exact_selection_experiment_key(
    tmp_path: Path,
) -> None:
    profile = modelforge_profile()
    credential_file = tmp_path / "credential"
    write_credential(credential_file)
    seen: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = json.loads(request.content)
        return httpx.Response(200, json=gateway_response(profile, len(body["input"])))

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), follow_redirects=False
    ) as client:
        adapter = factory(
            client,
            credential_file=credential_file,
            experiment_route="ignored-global-route",
        )(profile, experiment_route_key="rc-canary-2026-09")
        vectors = await adapter.embed(["document"])

    assert vectors == ((1.0, 0.0, 0.0),)
    assert len(seen) == 1
    assert seen[0].url.path == ("/api/v1/capability-experiments/rc-canary-2026-09/invoke")
    assert json.loads(seen[0].content) == {"input": ["document"], "input_type": "document"}


@pytest.mark.asyncio
async def test_factory_rejects_an_unsafe_configured_experiment_route(tmp_path: Path) -> None:
    def unused_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(unused_handler), follow_redirects=False
    ) as client:
        configured = factory(
            client,
            credential_file=tmp_path / "credential",
            experiment_route="valid-global-route",
        )
        with pytest.raises(ValueError, match="experiment_route"):
            configured(modelforge_profile(), experiment_route_key="../production")


@pytest.mark.asyncio
async def test_missing_modelforge_credential_fails_before_any_provider_request(
    tmp_path: Path,
) -> None:
    seen: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"embeddings": [[0.0, 1.0]]})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), follow_redirects=False
    ) as client:
        adapter = factory(client, credential_file=tmp_path / "missing")(modelforge_profile())
        with pytest.raises(EmbeddingProviderError, match="credential file"):
            await adapter.embed(["question"])

    assert seen == []


@pytest.mark.asyncio
async def test_failed_modelforge_gateway_never_falls_back_to_ollama(tmp_path: Path) -> None:
    profile = modelforge_profile()
    credential_file = tmp_path / "credential"
    write_credential(credential_file)
    seen: list[str] = []

    def unavailable(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.host + request.url.path)
        return httpx.Response(503)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(unavailable), follow_redirects=False
    ) as client:
        adapter = factory(client, credential_file=credential_file)(profile)
        with pytest.raises(EmbeddingProviderError, match="unavailable"):
            await adapter.embed(["question"])

    assert seen == ["modelforge/api/v1/capabilities/rag.embedding@1/invoke"]


@pytest.mark.asyncio
async def test_factory_keeps_ollama_request_model_and_prefix_contract(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"embeddings": [[0.6, 0.8]]})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), follow_redirects=False
    ) as client:
        adapter = factory(client, credential_file=tmp_path / "unused")(ollama_profile())
        vectors = await adapter.embed(["question"], query=True)

    assert vectors == ((0.6, 0.8),)
    assert len(seen) == 1
    assert seen[0].url.host == "ollama"
    assert seen[0].url.path == "/api/embed"
    assert json.loads(seen[0].content) == {
        "model": "nomic-embed-text:v1",
        "input": ["query: question"],
    }
