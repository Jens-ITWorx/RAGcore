from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from ragcore.domain.control import DataPolicy
from ragcore.domain.models import EmbeddingProfile, EmbeddingProvider
from ragcore.infrastructure.models import EmbeddingProviderError, ModelForgeEmbeddingAdapter


def profile(*, max_batch_size: int = 2) -> EmbeddingProfile:
    return EmbeddingProfile(
        id=uuid4(),
        profile="modelforge-rag",
        version="v1",
        provider=EmbeddingProvider.MODELFORGE,
        model_identifier="rag.embedding@1",
        model_digest="a" * 64,
        dimensions=3,
        context_limit=8192,
        tokenizer="capability-managed",
        data_policy=DataPolicy.LOCAL_ONLY,
        max_batch_size=max_batch_size,
        max_retries=1,
        embedding_space_id=uuid4(),
    )


def credential(tmp_path: Path) -> Path:
    path = tmp_path / "credential"
    path.write_text("mf_" + "x" * 48, encoding="utf-8")
    path.chmod(0o600)
    return path


def response(item: EmbeddingProfile, vectors: list[list[float]]) -> dict[str, object]:
    return {
        "capability": "rag.embedding@1",
        "dimension": item.dimensions,
        "normalized": True,
        "embedding_space_id": str(item.embedding_space_id),
        "data": vectors,
        "request_id": str(uuid4()),
        "execution": {
            "cold": False,
            "node": "gpu-node-1",
            "residency": "warm",
            "load_count": 1,
            "timings": {
                "gateway_ms": 1,
                "queue_ms": 0,
                "load_ms": 0,
                "inference_ms": 2,
                "total_ms": 3,
            },
        },
        "usage": {"input_count": len(vectors), "input_tokens": 1},
    }


@pytest.mark.asyncio
async def test_capability_first_batch_auth_space_and_correlation(tmp_path: Path) -> None:
    item = profile()
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        count = len(json.loads(request.content)["input"])
        return httpx.Response(200, json=response(item, [[1.0, 0.0, 0.0]] * count))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = ModelForgeEmbeddingAdapter(
            item, client, base_url="http://modelforge:8000", credential_file=credential(tmp_path)
        )
        vectors, evidence = await adapter.embed_with_evidence(["one", "two", "three"])
    assert len(vectors) == 3
    assert len(seen) == 2
    assert all(
        request.url.path.endswith("/capabilities/rag.embedding@1/invoke") for request in seen
    )
    assert all(request.headers["authorization"].startswith("Bearer mf_") for request in seen)
    assert all(request.headers["x-correlation-id"].startswith("ragcore-") for request in seen)
    assert all(
        b"model" not in request.content and b"gpu-node-1" not in request.content for request in seen
    )
    assert evidence.total_ms >= evidence.gateway_round_trip_ms >= 0
    assert evidence.preparation_ms >= 0 and evidence.response_validation_ms >= 0


@pytest.mark.asyncio
async def test_oversized_profile_batches_keep_input_order(tmp_path: Path) -> None:
    item = profile(max_batch_size=32)
    texts = [f"document {number}" for number in range(17)]
    batches: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        batch = json.loads(request.content)["input"]
        assert len(batch) <= 8
        batches.append(batch)
        return httpx.Response(200, json=response(item, [[1.0, 0.0, 0.0]] * len(batch)))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = ModelForgeEmbeddingAdapter(
            item, client, base_url="http://modelforge:8000", credential_file=credential(tmp_path)
        )
        result = await adapter.embed(texts)

    assert batches == [texts[:8], texts[8:16], texts[16:]]
    assert len(result) == len(texts)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["capability", "space", "dimension", "nan"])
async def test_response_contract_fails_closed(tmp_path: Path, failure: str) -> None:
    item = profile()
    body = response(item, [[1.0, 0.0, 0.0]])
    if failure == "capability":
        body["capability"] = "other.embedding@1"
    elif failure == "space":
        body["embedding_space_id"] = str(uuid4())
    elif failure == "dimension":
        body["dimension"] = 4
    else:
        body["data"] = [[float("nan"), 0.0, 0.0]]

    def handler(_request: httpx.Request) -> httpx.Response:
        if failure == "nan":
            raw = json.dumps(body, allow_nan=True).encode()
            return httpx.Response(200, content=raw, headers={"content-type": "application/json"})
        return httpx.Response(200, json=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = ModelForgeEmbeddingAdapter(
            item, client, base_url="http://127.0.0.1:8000", credential_file=credential(tmp_path)
        )
        with pytest.raises(EmbeddingProviderError):
            await adapter.embed(["one"])


@pytest.mark.asyncio
async def test_adapter_rejects_profile_that_does_not_match_configured_capability(
    tmp_path: Path,
) -> None:
    item = profile()
    async with httpx.AsyncClient(follow_redirects=False) as async_client:
        with pytest.raises(ValueError, match="capability does not match"):
            ModelForgeEmbeddingAdapter(
                item,
                async_client,
                base_url="http://modelforge:8000",
                credential_file=credential(tmp_path),
                capability="other.embedding@1",
            )


@pytest.mark.asyncio
async def test_normalization_uses_the_m5_bfloat16_contract_tolerance(tmp_path: Path) -> None:
    item = profile()

    def handler(request: httpx.Request) -> httpx.Response:
        text = json.loads(request.content)["input"][0]
        vector = [1.019, 0.0, 0.0] if text == "inside" else [1.021, 0.0, 0.0]
        return httpx.Response(200, json=response(item, [vector]))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = ModelForgeEmbeddingAdapter(
            item,
            client,
            base_url="http://127.0.0.1:8000",
            credential_file=credential(tmp_path),
        )
        assert await adapter.embed(["inside"]) == ((1.019, 0.0, 0.0),)
        with pytest.raises(EmbeddingProviderError, match="not normalized"):
            await adapter.embed(["outside"])


@pytest.mark.asyncio
async def test_retry_transient_but_not_unauthorized(tmp_path: Path) -> None:
    item = profile()
    attempts = 0

    def transient(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503 if attempts == 1 else 200, json=response(item, [[1, 0, 0]]))

    async def no_sleep(_seconds: float) -> None:
        return None

    async with httpx.AsyncClient(transport=httpx.MockTransport(transient)) as client:
        adapter = ModelForgeEmbeddingAdapter(
            item,
            client,
            base_url="http://127.0.0.1:8000",
            credential_file=credential(tmp_path),
            sleep=no_sleep,
        )
        assert await adapter.embed(["one"]) == ((1.0, 0.0, 0.0),)
    assert attempts == 2

    denied_attempts = 0

    def denied(_request: httpx.Request) -> httpx.Response:
        nonlocal denied_attempts
        denied_attempts += 1
        return httpx.Response(401)

    async with httpx.AsyncClient(transport=httpx.MockTransport(denied)) as client:
        adapter = ModelForgeEmbeddingAdapter(
            item,
            client,
            base_url="http://127.0.0.1:8000",
            credential_file=credential(tmp_path),
            sleep=no_sleep,
        )
        with pytest.raises(EmbeddingProviderError, match="credential"):
            await adapter.embed(["one"])
    assert denied_attempts == 1


@pytest.mark.asyncio
async def test_remote_cloud_host_is_rejected(tmp_path: Path) -> None:
    async with httpx.AsyncClient() as client:
        with pytest.raises(ValueError, match="local/private"):
            ModelForgeEmbeddingAdapter(
                profile(),
                client,
                base_url="https://api.example.com",
                credential_file=credential(tmp_path),
            )


@pytest.mark.asyncio
async def test_successful_batch_gateway_ids_are_retained_in_order(tmp_path: Path) -> None:
    item = profile()
    identifiers = [uuid4(), uuid4()]
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        count = len(json.loads(request.content)["input"])
        body = response(item, [[1, 0, 0]] * count)
        body["request_id"] = str(identifiers[calls])
        calls += 1
        return httpx.Response(200, json=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = ModelForgeEmbeddingAdapter(
            item, client, base_url="http://modelforge:8000", credential_file=credential(tmp_path)
        )
        vectors, evidence = await adapter.embed_with_evidence(["one", "two", "three"])
        assert len(vectors) == 3
        assert evidence.gateway_request_ids == tuple(identifiers)
        empty, empty_evidence = await adapter.embed_with_evidence([])
        assert empty == () and empty_evidence.gateway_request_ids == ()
        assert calls == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "identifier", [None, "not-a-uuid", "00000000-0000-0000-0000-000000000000", 12, True]
)
async def test_missing_or_invalid_gateway_identity_fails_closed(
    tmp_path: Path, identifier: object
) -> None:
    item = profile()
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = response(item, [[1, 0, 0]])
        body["request_id"] = identifier
        return httpx.Response(200, json=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = ModelForgeEmbeddingAdapter(
            item, client, base_url="http://modelforge:8000", credential_file=credential(tmp_path)
        )
        with pytest.raises(EmbeddingProviderError, match="gateway request identity"):
            await adapter.embed_with_evidence(["one"])
    assert calls == 1


@pytest.mark.asyncio
async def test_duplicate_gateway_identity_across_batches_is_rejected(tmp_path: Path) -> None:
    item = profile()
    identifier = uuid4()

    def handler(request: httpx.Request) -> httpx.Response:
        count = len(json.loads(request.content)["input"])
        body = response(item, [[1, 0, 0]] * count)
        body["request_id"] = str(identifier)
        return httpx.Response(200, json=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = ModelForgeEmbeddingAdapter(
            item, client, base_url="http://modelforge:8000", credential_file=credential(tmp_path)
        )
        with pytest.raises(EmbeddingProviderError, match="gateway request identity"):
            await adapter.embed_with_evidence(["one", "two", "three"])


@pytest.mark.asyncio
async def test_only_successful_retry_contributes_gateway_evidence(tmp_path: Path) -> None:
    item = profile()
    identifiers = [uuid4(), uuid4()]
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        body = response(item, [[1, 0, 0]])
        body["request_id"] = str(identifiers[calls])
        calls += 1
        return httpx.Response(503 if calls == 1 else 200, json=body)

    async def no_sleep(_seconds: float) -> None:
        return None

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = ModelForgeEmbeddingAdapter(
            item,
            client,
            base_url="http://modelforge:8000",
            credential_file=credential(tmp_path),
            sleep=no_sleep,
        )
        _, evidence = await adapter.embed_with_evidence(["unchanged exact query"], query=True)
        assert evidence.gateway_request_ids == (identifiers[1],)
    assert calls == 2
