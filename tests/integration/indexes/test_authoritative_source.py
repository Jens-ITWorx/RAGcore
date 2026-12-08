"""Real Postgres + real Qdrant coverage for the production ``AuthoritativeIndexSource``.

Mirrors ``test_rebuild.py``/``test_profile_activation.py``'s fixture style, but --
unlike those, which both stay on a fixture source deliberately -- seeds real
published content through ``PostgresDocumentRepository``/``DocumentPublicationService``
and proves ``ProductionAuthoritativeIndexSource`` reads it back, re-embeds it, and
carries it through a real shadow build, validation and alias activation.
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import AsyncIterator
from uuid import uuid4

import httpx
import pytest
from qdrant_client import AsyncQdrantClient
from sqlalchemy.ext.asyncio import AsyncEngine

from ragcore.application.documents import (
    ChunkRecord,
    DocumentPublicationService,
    DocumentRecord,
    DocumentVersionRecord,
    DocumentVersionState,
)
from ragcore.application.indexes import IndexBuildService, IndexBuildState
from ragcore.application.sources import implicit_source_record
from ragcore.config import Settings
from ragcore.domain.control import DataPolicy
from ragcore.domain.models import EmbeddingProfile, EmbeddingProvider, NormalizationMode
from ragcore.infrastructure.database import create_database_engine, create_session_factory
from ragcore.infrastructure.database.content import PostgresDocumentRepository
from ragcore.infrastructure.database.content.tables import documents as documents_table
from ragcore.infrastructure.database.indexes import PostgresIndexOperationStore
from ragcore.infrastructure.database.sources import PostgresSourceRegistry
from ragcore.infrastructure.indexes import ProductionAuthoritativeIndexSource
from ragcore.infrastructure.qdrant import CollectionKind, CollectionProfile
from ragcore.infrastructure.qdrant.rebuild import QdrantRebuildStore
from ragcore.infrastructure.qdrant.smoke import QdrantGoldenSmoke

pytestmark = pytest.mark.integration


@pytest.fixture(scope="session")
def event_loop_policy() -> asyncio.AbstractEventLoopPolicy:
    if sys.platform == "win32":
        return asyncio.WindowsSelectorEventLoopPolicy()
    return asyncio.get_event_loop_policy()


class FakeEmbeddingClient:
    """Duck-typed ``httpx.AsyncClient`` stand-in: echoes one dummy vector per
    requested input, no network. ``iter_published_content`` scans every
    published chunk in this shared test database, not just the one this test
    seeds, so the batch size here is whatever else happens to be published --
    echoing rather than pre-queuing a fixed-size response keeps this correct
    regardless of that ambient state."""

    async def post(self, url: str, **kwargs: object) -> httpx.Response:
        body = kwargs["json"]
        assert isinstance(body, dict)
        input_count = len(body["input"])
        return httpx.Response(
            200,
            json={"embeddings": [[0.1, 0.2, 0.3, 0.4] for _ in range(input_count)]},
            request=httpx.Request("POST", "http://test"),
        )


def _embedding_profile() -> EmbeddingProfile:
    return EmbeddingProfile(
        id=uuid4(),
        profile="reindex-test",
        version=uuid4().hex[:12],
        provider=EmbeddingProvider.OLLAMA,
        model_identifier="nomic-embed-text:1.5",
        model_digest="b" * 64,
        dimensions=4,
        context_limit=4096,
        tokenizer="sentencepiece-v1",
        data_policy=DataPolicy.LOCAL_ONLY,
        max_batch_size=8,
        normalization=NormalizationMode.NONE,
    )


def _collection_profile(embedding_profile: EmbeddingProfile) -> CollectionProfile:
    return CollectionProfile(
        kind=CollectionKind.DENSE,
        profile=embedding_profile.profile,
        version=embedding_profile.version,
        dimensions=embedding_profile.dimensions,
        model_digest=embedding_profile.model_digest,
    )


@pytest.fixture
async def qdrant() -> AsyncIterator[AsyncQdrantClient]:
    client = AsyncQdrantClient(
        url=os.getenv("RAGCORE_QDRANT_URL", "http://qdrant:6333"),
        api_key=os.getenv("RAGCORE_QDRANT_API_KEY", "replace-me"),
        timeout=60,
    )
    try:
        yield client
    finally:
        await client.close()


@pytest.fixture
async def db_engine() -> AsyncIterator[AsyncEngine]:
    engine = create_database_engine(Settings(env="test"))
    try:
        yield engine
    finally:
        await engine.dispose()


async def _register_source(factory, document) -> None:  # type: ignore[no-untyped-def]
    """The content schema requires a registry row for every document's source."""

    await PostgresSourceRegistry(factory).ensure_source(
        implicit_source_record(
            source_id=document.source_id,
            workspace_id=document.workspace_id,
            space_id=document.space_id,
        )
    )


async def test_published_chunks_flow_through_shadow_build_validation_and_activation(
    qdrant: AsyncQdrantClient,
    db_engine: AsyncEngine,
) -> None:
    session_factory = create_session_factory(db_engine)
    documents = PostgresDocumentRepository(session_factory)
    publication = DocumentPublicationService(documents)

    embedding_profile = _embedding_profile()
    profile = _collection_profile(embedding_profile)

    document = DocumentRecord(
        id=uuid4(),
        workspace_id=uuid4(),
        space_id=uuid4(),
        source_key="authoritative-source-test",
        external_id=f"doc-{uuid4()}",
        title="Authoritative Source Runbook",
    )
    await _register_source(session_factory, document)
    await documents.create_document(document)
    version = DocumentVersionRecord(
        id=uuid4(),
        document_id=document.id,
        source_fingerprint="f" * 64,
        content_hash="c" * 64,
        parser_version="text-v1",
        chunk_profile_version="prose-v1",
        state=DocumentVersionState.VALIDATED,
    )
    await documents.create_version(version)
    chunk = ChunkRecord(
        id=uuid4(),
        document_version_id=version.id,
        structure_path="/blocks/0000",
        content_hash="d" * 64,
        chunk_profile_version="prose-v1",
        content="Restart the payment service before escalating to on-call.",
        token_count=10,
        metadata={
            "role": "child",
            "content_type": "text/plain",
            "language": "en",
            "trust_level": "user_uploaded",
        },
    )
    await publication.publish_validated(version.id, artifacts=(), chunks=(chunk,))

    source = ProductionAuthoritativeIndexSource(
        document_repository=documents,
        embedding_profile=embedding_profile,
        embedding_http_client=FakeEmbeddingClient(),  # type: ignore[arg-type]
        embedding_base_url="http://ollama",
    )
    store = QdrantRebuildStore(qdrant)
    operations = PostgresIndexOperationStore(session_factory)
    builder = IndexBuildService(store, operations)

    try:
        report = await builder.build(profile, source, QdrantGoldenSmoke(qdrant))

        assert report.state is IndexBuildState.ACTIVE
        assert report.validation.passed is True
        assert report.validation.expected_count >= 1
        assert await store.current_alias_target(profile.alias_name) == profile.collection_name

        stored_points, malformed = await store.list_points(profile)
        assert malformed == ()
        # This shared test database accumulates published content across
        # runs (``iter_published_content`` is deliberately unscoped), so
        # assert *our* chunk made it through rather than an exact total.
        assert chunk.id in {point.point_id for point in stored_points}
    finally:
        await store.rollback(profile.alias_name, None)
        await qdrant.delete_collection(profile.collection_name)
        async with session_factory() as session:
            await session.execute(
                documents_table.delete().where(documents_table.c.id == document.id)
            )
            await session.commit()
