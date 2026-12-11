from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from qdrant_client.http import models

from ragcore.application.models.selection import ResolvedEmbeddingSelection
from ragcore.application.retrieval.authorization import AuthorizedRetrievalScope
from ragcore.config import Settings
from ragcore.domain.authorization import Principal, PrincipalType
from ragcore.domain.control import DataPolicy
from ragcore.domain.models import EmbeddingProfile, EmbeddingProvider, EmbeddingSelection
from ragcore.infrastructure.models.embedding_factory import create_embedding_adapter_factory
from ragcore.infrastructure.models.persistence import JsonEmbeddingProfileStore
from ragcore.web.query_lab.executor import PipelineQueryLabExecutor, QueryLabExecutionRequest
from ragcore.web.query_lab.models import QueryLabQuery

WORKSPACE_ID = uuid4()
SPACE_ID = uuid4()
DOCUMENT_ID = uuid4()
DOCUMENT_VERSION_ID = uuid4()
CHUNK_ID = uuid4()
SOURCE_ID = uuid4()

EMBEDDING_PROFILE = EmbeddingProfile(
    id=uuid4(),
    profile="hybrid",
    version="v1",
    provider=EmbeddingProvider.OLLAMA,
    model_identifier="nomic-embed-text:v1",
    model_digest="0" * 64,
    dimensions=2,
    context_limit=2048,
    tokenizer="cl100k",
    data_policy=DataPolicy.LOCAL_ONLY,
)

_PAYLOAD = {
    "workspace_id": str(WORKSPACE_ID),
    "space_id": str(SPACE_ID),
    "document_id": str(DOCUMENT_ID),
    "document_version_id": str(DOCUMENT_VERSION_ID),
    "chunk_id": str(CHUNK_ID),
    "source_id": str(SOURCE_ID),
    "parent_chunk_id": None,
    "status": "published",
    "content_type": "text/plain",
    "language": "en",
    "trust_level": "source",
    "embedding_model_digest": EMBEDDING_PROFILE.model_digest,
    "chunk_profile_version": EMBEDDING_PROFILE.version,
    "text": "The runbook says to restart the payment service after a failover.",
    "location": {"page": 1},
}


class FakeQdrantClient:
    def __init__(
        self,
        *,
        alias_target: str = "rag_dense_hybrid_v1",
        payload: dict[str, object] = _PAYLOAD,
    ) -> None:
        self.alias_target = alias_target
        self.payload = payload
        self.retrieve_calls: list[dict[str, object]] = []
        self.query_collections: list[str] = []

    async def get_aliases(self, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            aliases=[
                SimpleNamespace(
                    alias_name="rag_dense_hybrid_active", collection_name=self.alias_target
                )
            ]
        )

    async def get_collection(self, collection_name: str, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(
                    vectors={"dense": models.VectorParams(size=2, distance=models.Distance.COSINE)},
                    sparse_vectors={"sparse": models.SparseVectorParams()},
                )
            )
        )

    async def query_points(self, **kwargs: object) -> models.QueryResponse:
        self.query_collections.append(str(kwargs.get("collection_name")))
        return models.QueryResponse(
            points=[
                models.ScoredPoint(id=str(CHUNK_ID), version=0, score=0.9, payload=self.payload)
            ]
        )

    async def retrieve(self, **kwargs: object) -> list[SimpleNamespace]:
        self.retrieve_calls.append(kwargs)
        ids = kwargs.get("ids", [])
        return [SimpleNamespace(id=raw_id, payload=self.payload) for raw_id in ids]


def _embed_transport(vector: tuple[float, ...] = (0.1, 0.2)) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [list(vector)]})

    return httpx.MockTransport(handler)


def _failing_transport(status_code: int = 503) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json={"error": "unavailable"})

    return httpx.MockTransport(handler)


def _embedding_adapter_factory(transport: httpx.MockTransport, *, settings: Settings | None = None):
    client = httpx.AsyncClient(transport=transport, follow_redirects=False)
    return create_embedding_adapter_factory(
        settings=settings or Settings(env="test", ollama_url="http://localhost:11434"),
        http_client=client,
    )


def _empty_store() -> JsonEmbeddingProfileStore:
    path = Path(tempfile.mkdtemp()) / "profiles.json"
    return JsonEmbeddingProfileStore(path)


async def _activated_store() -> JsonEmbeddingProfileStore:
    store = _empty_store()
    await store.add(EMBEDDING_PROFILE)
    await store.activate(EMBEDDING_PROFILE.id)
    return store


async def _activated_store_for(profile: EmbeddingProfile) -> JsonEmbeddingProfileStore:
    store = _empty_store()
    await store.add(profile)
    await store.activate(profile.id)
    return store


def _modelforge_profile(*, version: str = "v1") -> EmbeddingProfile:
    return EmbeddingProfile(
        id=uuid4(),
        profile="hybrid",
        version=version,
        provider=EmbeddingProvider.MODELFORGE,
        model_identifier="rag.embedding@1",
        model_digest="c" * 64,
        dimensions=2,
        context_limit=8192,
        tokenizer="capability-managed",
        data_policy=DataPolicy.LOCAL_ONLY,
        embedding_space_id=uuid4(),
    )


class FixedSelectionResolver:
    def __init__(self, profile: EmbeddingProfile, *, route: str) -> None:
        self.selected = ResolvedEmbeddingSelection(
            generation=4,
            profile=profile,
            selection=EmbeddingSelection.from_profile(profile, experiment_route_key=route),
        )

    async def resolve_active(self) -> ResolvedEmbeddingSelection:
        return self.selected


def _request(query: str = "how do I restart the payment service") -> QueryLabExecutionRequest:
    return QueryLabExecutionRequest(
        principal=Principal(uuid4(), WORKSPACE_ID, PrincipalType.HUMAN, frozenset()),
        query=QueryLabQuery(query=query, max_results=5),
        scope=AuthorizedRetrievalScope(WORKSPACE_ID, frozenset({SPACE_ID})),
        retrieval_run_id=uuid4(),
    )


class SearchableVersions:
    """PostgreSQL stand-in for M11-07's authoritative version gate."""

    def __init__(self, *, searchable: bool = True, error: Exception | None = None) -> None:
        self.searchable = searchable
        self.error = error

    async def searchable_version_ids(self, version_ids) -> frozenset:  # type: ignore[no-untyped-def]
        if self.error is not None:
            raise self.error
        return frozenset(version_ids) if self.searchable else frozenset()


@pytest.mark.asyncio
async def test_degrades_when_no_active_embedding_profile() -> None:
    executor = PipelineQueryLabExecutor(
        qdrant_client=FakeQdrantClient(),
        searchable_versions=SearchableVersions(),
        embedding_profile_store=_empty_store(),
        embedding_adapter_factory=_embedding_adapter_factory(_embed_transport()),
    )
    trace = await executor.execute(_request())
    assert trace.degraded is True
    assert "no_active_embedding_profile" in trace.degradation_codes
    assert trace.dense_candidates == ()
    assert trace.revisions.embedding_profile is None


@pytest.mark.asyncio
async def test_degrades_when_embedding_provider_unavailable() -> None:
    executor = PipelineQueryLabExecutor(
        qdrant_client=FakeQdrantClient(),
        searchable_versions=SearchableVersions(),
        embedding_profile_store=await _activated_store(),
        embedding_adapter_factory=_embedding_adapter_factory(_failing_transport()),
    )
    trace = await executor.execute(_request())
    assert trace.degraded is True
    assert "embedding_provider_unavailable" in trace.degradation_codes


@pytest.mark.asyncio
async def test_full_pipeline_happy_path_produces_a_bounded_trace() -> None:
    """M8-01: no reranking -- the rerank trace section always reports
    'skipped', never 'reranked' or 'degraded', since the step no longer runs
    (the deployed Ollama never had a working /api/rerank endpoint)."""

    executor = PipelineQueryLabExecutor(
        qdrant_client=FakeQdrantClient(),
        searchable_versions=SearchableVersions(),
        embedding_profile_store=await _activated_store(),
        embedding_adapter_factory=_embedding_adapter_factory(_embed_transport()),
    )
    trace = await executor.execute(_request())

    assert trace.degraded is False
    assert len(trace.dense_candidates) == 1
    assert len(trace.sparse_candidates) == 1
    assert len(trace.fusion.candidates) == 1
    assert trace.rerank.state == "skipped"
    assert trace.rerank.degradation_code is None
    assert len(trace.citations) == 1
    assert trace.citations[0].document_id == DOCUMENT_ID
    assert "restart the payment service" in trace.citations[0].excerpt_preview
    assert trace.answerability.status in {"partially_answerable", "not_answerable", "answerable"}
    assert trace.revisions.embedding_profile == "hybrid/v1"
    assert trace.revisions.reranker_profile is None
    assert trace.revisions.collection_alias == "rag_dense_hybrid_active"
    assert set(trace.timings_ms) >= {"embed_query", "dense_search", "sparse_search", "rerank"}


@pytest.mark.asyncio
async def test_query_lab_uses_durable_route_and_collection_selection(
    tmp_path: Path,
) -> None:
    profile = _modelforge_profile()
    credential_file = tmp_path / "credential"
    credential_file.write_text("mf_" + "x" * 48, encoding="utf-8")
    credential_file.chmod(0o600)
    seen: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "capability": "rag.embedding@1",
                "dimension": profile.dimensions,
                "normalized": True,
                "embedding_space_id": str(profile.embedding_space_id),
                "data": [[1.0, 0.0]],
                "request_id": str(uuid4()),
            },
        )

    settings = Settings(
        env="test",
        ollama_url="http://localhost:11434",
        modelforge_base_url="http://modelforge:8000",
        modelforge_credential_file=credential_file,
        modelforge_embedding_experiment_route="stale-global-route",
    )
    payload = {
        **_PAYLOAD,
        "embedding_model_digest": profile.model_digest,
        "embedding_space_id": str(profile.embedding_space_id),
    }
    qdrant = FakeQdrantClient(alias_target="rag_dense_hybrid_old", payload=payload)
    executor = PipelineQueryLabExecutor(
        qdrant_client=qdrant,
        searchable_versions=SearchableVersions(),
        embedding_profile_store=await _activated_store_for(profile),
        embedding_adapter_factory=_embedding_adapter_factory(
            httpx.MockTransport(respond), settings=settings
        ),
        embedding_selection_resolver=FixedSelectionResolver(profile, route="rc-canary-2026-09"),
    )

    trace = await executor.execute(_request())

    assert trace.degraded is False
    assert trace.dense_candidates
    assert trace.revisions.embedding_profile == "hybrid/v1"
    assert trace.revisions.collection_alias == "rag_dense_hybrid_active"
    assert qdrant.query_collections == ["rag_dense_hybrid_v1", "rag_dense_hybrid_v1"]
    assert len(seen) == 1
    assert seen[0].url.path == "/api/v1/capability-experiments/rc-canary-2026-09/invoke"
    assert json.loads(seen[0].content) == {
        "input": ["how do I restart the payment service"],
        "input_type": "query",
    }


@pytest.mark.asyncio
async def test_query_lab_uses_selected_collection_after_alias_changes(
    tmp_path: Path,
) -> None:
    profile = _modelforge_profile(version="v2")
    credential_file = tmp_path / "credential"
    credential_file.write_text("mf_" + "x" * 48, encoding="utf-8")
    credential_file.chmod(0o600)
    seen: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "capability": "rag.embedding@1",
                "dimension": profile.dimensions,
                "normalized": True,
                "embedding_space_id": str(profile.embedding_space_id),
                "data": [[1.0, 0.0]],
                "request_id": str(uuid4()),
            },
        )

    settings = Settings(
        env="test",
        ollama_url="http://localhost:11434",
        modelforge_base_url="http://modelforge:8000",
        modelforge_credential_file=credential_file,
        modelforge_embedding_experiment_route="rc-canary-2026-09",
    )
    payload = {
        **_PAYLOAD,
        "embedding_model_digest": profile.model_digest,
        "embedding_space_id": str(profile.embedding_space_id),
        "chunk_profile_version": profile.version,
    }
    qdrant = FakeQdrantClient(alias_target="rag_dense_hybrid_v1", payload=payload)
    executor = PipelineQueryLabExecutor(
        qdrant_client=qdrant,
        searchable_versions=SearchableVersions(),
        embedding_profile_store=await _activated_store_for(profile),
        embedding_adapter_factory=_embedding_adapter_factory(
            httpx.MockTransport(respond), settings=settings
        ),
        embedding_selection_resolver=FixedSelectionResolver(profile, route="rc-canary-2026-09"),
    )

    trace = await executor.execute(_request())

    assert trace.degraded is False
    assert qdrant.query_collections == ["rag_dense_hybrid_v2", "rag_dense_hybrid_v2"]
    assert len(seen) == 1


async def test_query_lab_never_shows_a_version_that_is_no_longer_searchable() -> None:
    # M11-07: not in the backend traces, not in fusion, not as a citation.
    executor = PipelineQueryLabExecutor(
        qdrant_client=FakeQdrantClient(),
        searchable_versions=SearchableVersions(searchable=False),
        embedding_profile_store=await _activated_store(),
        embedding_adapter_factory=_embedding_adapter_factory(_embed_transport()),
    )
    trace = await executor.execute(_request())
    assert trace.dense_candidates == ()
    assert trace.sparse_candidates == ()
    assert trace.fusion.candidates == ()
    assert trace.citations == ()


async def test_query_lab_fails_closed_when_the_version_authority_is_unavailable() -> None:
    executor = PipelineQueryLabExecutor(
        qdrant_client=FakeQdrantClient(),
        searchable_versions=SearchableVersions(error=RuntimeError("postgres unavailable")),
        embedding_profile_store=await _activated_store(),
        embedding_adapter_factory=_embedding_adapter_factory(_embed_transport()),
    )
    trace = await executor.execute(_request())
    assert trace.citations == ()
    assert trace.degraded is True
    assert "searchable_versions_unavailable" in trace.degradation_codes
