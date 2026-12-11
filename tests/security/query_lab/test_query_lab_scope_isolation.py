"""Negative tests: no evidence outside the effective scope reaches the rendered Query Lab.

These run the real authorization, the real ``QueryLabService`` and the real
``PipelineQueryLabExecutor`` end to end through the HTTP route; only Qdrant and
the embedding provider are faked. The fake Qdrant deliberately misbehaves: it
ignores the compiled filter and returns a chunk from another space or another
workspace alongside the legitimate one.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
from fastapi.testclient import TestClient
from qdrant_client.http import models

from ragcore.api.v1.control.dependencies import get_principal
from ragcore.api.v1.search.service import AuthorizationInputs
from ragcore.application.authorization import AuthorizationService
from ragcore.application.retrieval.authorization import RetrievalAuthorizationService
from ragcore.config import Settings
from ragcore.domain.authorization import Principal, PrincipalType
from ragcore.domain.control import DataPolicy, KnowledgeSpace, Role, UserGrant
from ragcore.domain.models import EmbeddingProfile, EmbeddingProvider
from ragcore.infrastructure.models.embedding_factory import create_embedding_adapter_factory
from ragcore.infrastructure.models.persistence import JsonEmbeddingProfileStore
from ragcore.main import create_app
from ragcore.web.query_lab.dependencies import get_query_lab_service
from ragcore.web.query_lab.executor import PipelineQueryLabExecutor
from ragcore.web.query_lab.routes import QueryLabCatalog, get_query_lab_catalog
from ragcore.web.query_lab.service import QueryLabService

WORKSPACE_ID = uuid4()
FOREIGN_WORKSPACE_ID = uuid4()
SPACE_ID = uuid4()
FOREIGN_SPACE_ID = uuid4()
OWN_TEXT = "Granted runbook: restart the payment service after failover."
FOREIGN_TEXT = "FOREIGN-SPACE-SECRET payroll export credentials live here."
FOREIGN_TITLE = "Foreign payroll handbook"

PROFILE = EmbeddingProfile(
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


def _payload(*, workspace_id: UUID, space_id: UUID, chunk_id: UUID, text: str) -> dict[str, object]:
    return {
        "workspace_id": str(workspace_id),
        "space_id": str(space_id),
        "document_id": str(uuid4()),
        "document_version_id": str(uuid4()),
        "chunk_id": str(chunk_id),
        "source_id": str(uuid4()),
        "parent_chunk_id": None,
        "status": "published",
        "content_type": "text/plain",
        "language": "en",
        "trust_level": "source",
        "embedding_model_digest": PROFILE.model_digest,
        "chunk_profile_version": PROFILE.version,
        "text": text,
        "location": {"page": 1},
    }


class FilterIgnoringQdrant:
    """Returns the foreign point from the dense query only, whatever the filter says."""

    def __init__(self, foreign_workspace_id: UUID, foreign_space_id: UUID) -> None:
        self.own_id = uuid4()
        self.foreign_id = uuid4()
        self.points = {
            self.own_id: _payload(
                workspace_id=WORKSPACE_ID, space_id=SPACE_ID, chunk_id=self.own_id, text=OWN_TEXT
            ),
            self.foreign_id: _payload(
                workspace_id=foreign_workspace_id,
                space_id=foreign_space_id,
                chunk_id=self.foreign_id,
                text=FOREIGN_TEXT,
            ),
        }

    async def get_aliases(self, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            aliases=[
                SimpleNamespace(
                    alias_name="rag_dense_hybrid_active", collection_name="rag_dense_hybrid_v1"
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
        dense = isinstance(kwargs.get("query"), list)
        ids = [self.own_id, self.foreign_id] if dense else [self.own_id]
        return models.QueryResponse(
            points=[
                models.ScoredPoint(id=str(i), version=0, score=0.9, payload=self.points[i])
                for i in ids
            ]
        )

    async def retrieve(self, **kwargs: object) -> list[SimpleNamespace]:
        result = []
        for raw_id in kwargs.get("ids", []):  # type: ignore[union-attr]
            payload = self.points.get(UUID(str(raw_id)))
            if payload is not None:
                result.append(SimpleNamespace(id=raw_id, payload=payload))
        return result


class InputsProvider:
    def __init__(self, principal_id: UUID) -> None:
        self._principal_id = principal_id

    async def load(self, principal: Principal) -> AuthorizationInputs:
        spaces = tuple(
            KnowledgeSpace(
                id=space_id,
                workspace_id=WORKSPACE_ID,
                name=name,
                slug=name.lower(),
                active=True,
                trust_required=False,
                data_policy=DataPolicy.LOCAL_ONLY,
                retention_days=None,
            )
            for space_id, name in ((SPACE_ID, "Operations"), (FOREIGN_SPACE_ID, "Payroll"))
        )
        grant = UserGrant(
            id=uuid4(),
            workspace_id=WORKSPACE_ID,
            user_id=self._principal_id,
            knowledge_space_id=SPACE_ID,
            role=Role.SPACE_MANAGER,
            active=True,
        )
        return AuthorizationInputs(spaces=spaces, grants=(), user_grants=(grant,), application=None)


def _embedding_factory():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2]]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False)
    return create_embedding_adapter_factory(
        settings=Settings(env="test", ollama_url="http://localhost:11434"), http_client=client
    )


async def _store() -> JsonEmbeddingProfileStore:
    store = JsonEmbeddingProfileStore(Path(tempfile.mkdtemp()) / "profiles.json")
    await store.add(PROFILE)
    await store.activate(PROFILE.id)
    return store


class SearchableVersions:
    def __init__(self, retired: frozenset[UUID]) -> None:
        self.retired = retired

    async def searchable_version_ids(self, version_ids) -> frozenset[UUID]:  # type: ignore[no-untyped-def]
        return frozenset(version_ids) - self.retired


class CountingExecutor:
    def __init__(self, inner: PipelineQueryLabExecutor) -> None:
        self.inner = inner
        self.calls = 0

    async def execute(self, request):  # type: ignore[no-untyped-def]
        self.calls += 1
        return await self.inner.execute(request)


async def _client(
    qdrant: FilterIgnoringQdrant, *, retired: frozenset[UUID] = frozenset()
) -> tuple[TestClient, CountingExecutor]:
    principal = Principal(
        uuid4(), WORKSPACE_ID, PrincipalType.HUMAN, frozenset({Role.SPACE_MANAGER})
    )
    executor = CountingExecutor(
        PipelineQueryLabExecutor(
            qdrant_client=qdrant,
            searchable_versions=SearchableVersions(retired),
            embedding_profile_store=await _store(),
            embedding_adapter_factory=_embedding_factory(),
        )
    )
    service = QueryLabService(
        authorization=AuthorizationService(),
        retrieval_authorization=RetrievalAuthorizationService(),
        inputs=InputsProvider(principal.id),
        executor=executor,
    )
    app = create_app()
    app.dependency_overrides[get_principal] = lambda: principal
    app.dependency_overrides[get_query_lab_service] = lambda: service
    # The selector catalog is workspace-wide (it lists ungranted spaces too),
    # so the scope explanation itself must not attach names to them.
    app.dependency_overrides[get_query_lab_catalog] = lambda: QueryLabCatalog(
        spaces=((SPACE_ID, "Operations"), (FOREIGN_SPACE_ID, "Payroll"))
    )
    return TestClient(app, raise_server_exceptions=False), executor


def _scope_section(body: str) -> str:
    start = body.index('id="lab-scope"')
    return body[start : body.index("</details>", start)]


def _assert_no_foreign_evidence(body: str, qdrant: FilterIgnoringQdrant) -> None:
    assert "FOREIGN-SPACE-SECRET" not in body
    assert "payroll export" not in body
    assert str(qdrant.foreign_id) not in body
    assert str(qdrant.foreign_id)[:8] not in body
    assert str(qdrant.points[qdrant.foreign_id]["document_id"])[:8] not in body


async def test_foreign_space_candidate_never_reaches_the_rendered_page() -> None:
    qdrant = FilterIgnoringQdrant(WORKSPACE_ID, FOREIGN_SPACE_ID)
    client, _ = await _client(qdrant)
    response = client.post(
        "/admin/query-lab/run",
        data={
            "query": "restart payment",
            "max_results": 5,
            "requested_space_ids": str(SPACE_ID),
        },
    )
    assert response.status_code == 200
    _assert_no_foreign_evidence(response.text, qdrant)
    # The backend that returned out-of-scope data is discarded as a whole and
    # the page says so; the legitimate sparse evidence is still shown.
    assert "candidate_scope_mismatch" in response.text
    assert "outside your effective scope" in response.text
    assert OWN_TEXT in response.text


async def test_retired_version_in_a_granted_space_never_reaches_the_page() -> None:
    qdrant = FilterIgnoringQdrant(WORKSPACE_ID, SPACE_ID)
    stale = UUID(str(qdrant.points[qdrant.foreign_id]["document_version_id"]))
    client, executor = await _client(qdrant, retired=frozenset({stale}))
    response = client.post(
        "/admin/query-lab/run",
        data={"query": "restart payment", "max_results": 5, "requested_space_ids": str(SPACE_ID)},
    )
    assert response.status_code == 200
    assert executor.calls == 1
    assert OWN_TEXT in response.text
    assert str(stale) not in response.text
    _assert_no_foreign_evidence(response.text, qdrant)


async def test_foreign_workspace_candidate_never_reaches_the_rendered_page() -> None:
    qdrant = FilterIgnoringQdrant(FOREIGN_WORKSPACE_ID, SPACE_ID)
    client, _ = await _client(qdrant)
    response = client.post(
        "/admin/query-lab/run",
        data={
            "query": "restart payment",
            "max_results": 5,
            "requested_space_ids": str(SPACE_ID),
        },
    )
    assert response.status_code == 200
    _assert_no_foreign_evidence(response.text, qdrant)
    assert "candidate_scope_mismatch" in response.text


async def test_requesting_only_an_ungranted_space_never_runs_retrieval() -> None:
    qdrant = FilterIgnoringQdrant(WORKSPACE_ID, FOREIGN_SPACE_ID)
    client, executor = await _client(qdrant)
    response = client.post(
        "/admin/query-lab/run",
        data={"query": "payroll", "max_results": 5, "requested_space_ids": str(FOREIGN_SPACE_ID)},
    )
    assert response.status_code == 200
    assert executor.calls == 0
    _assert_no_foreign_evidence(response.text, qdrant)
    assert OWN_TEXT not in response.text
    assert "Payroll" not in _scope_section(response.text)  # never named as searched scope
    assert "Not searched" in response.text


async def test_mixed_request_searches_only_the_granted_space() -> None:
    qdrant = FilterIgnoringQdrant(WORKSPACE_ID, FOREIGN_SPACE_ID)
    client, executor = await _client(qdrant)
    response = client.post(
        "/admin/query-lab/run",
        data={
            "query": "restart payment",
            "max_results": 5,
            "requested_space_ids": f"{SPACE_ID},{FOREIGN_SPACE_ID}",
        },
    )
    assert response.status_code == 200
    assert executor.calls == 1
    _assert_no_foreign_evidence(response.text, qdrant)
    assert "Payroll" not in _scope_section(response.text)
