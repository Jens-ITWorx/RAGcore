"""Incremental ingest and authoritative rebuild must agree on every logical
payload field -- the one canonical ``IndexableChunk`` mapping, exercised from
both ends.

The handler indexes a document (fake Qdrant store records the points, fake
repository records the chunk rows exactly as PostgreSQL would store them).
The rebuild source then reads those *stored* chunk rows back as
``PublishedChunkRecord``s -- the same shape ``iter_published_content`` yields --
and re-embeds them. Apart from the embedding vector (a different profile
would produce a different one) every payload field must be identical: source
identity, document/version/chunk identity, language, content type, trust
level, section, page/line ranges, structure path, parser version.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest

from ragcore.application.documents import (
    ChunkRecord,
    DocumentRecord,
    DocumentVersionRecord,
    DocumentVersionState,
    PublishedChunkRecord,
)
from ragcore.application.jobs.models import Job, JobContext
from ragcore.application.sources import SourceRecord
from ragcore.config import Settings
from ragcore.domain.control import DataPolicy
from ragcore.domain.models import EmbeddingProfile, EmbeddingProvider
from ragcore.infrastructure.blob.filesystem import FilesystemBlobStorage
from ragcore.infrastructure.indexes import ProductionAuthoritativeIndexSource
from ragcore.infrastructure.ingestion.handler import IngestUploadHandler
from ragcore.infrastructure.models.embedding_factory import create_embedding_adapter_factory
from ragcore.infrastructure.models.persistence import JsonEmbeddingProfileStore
from ragcore.infrastructure.parsers.publisher import FilesystemArtifactPublisher
from ragcore.infrastructure.qdrant.models import CollectionProfile, IndexPoint
from ragcore.infrastructure.security import (
    ContentSecurityGateService,
    production_content_security_policy,
)

WORKSPACE_ID = uuid4()
SPACE_ID = uuid4()
SOURCE_ID = uuid4()
DIMENSIONS = 4


class RecordingRepository:
    """Stores documents, versions and chunk rows; replays them as published content."""

    def __init__(self) -> None:
        self.documents: list[DocumentRecord] = []
        self.versions: dict[UUID, DocumentVersionRecord] = {}
        self.chunks: dict[UUID, tuple[ChunkRecord, ...]] = {}

    async def create_document(self, document: DocumentRecord) -> DocumentRecord:
        self.documents.append(document)
        return document

    async def create_version(self, version: DocumentVersionRecord) -> DocumentVersionRecord:
        self.versions[version.id] = version
        return version

    async def get_version(self, version_id: UUID) -> DocumentVersionRecord | None:
        return self.versions.get(version_id)

    async def get_document_by_source(
        self, workspace_id: UUID, source_key: str, external_id: str
    ) -> DocumentRecord | None:
        return None

    async def publish_validated(self, version_id, artifacts, chunks):  # type: ignore[no-untyped-def]
        self.chunks[version_id] = tuple(chunks)
        version = self.versions[version_id]
        self.versions[version_id] = DocumentVersionRecord(
            id=version.id,
            document_id=version.document_id,
            source_fingerprint=version.source_fingerprint,
            content_hash=version.content_hash,
            parser_version=version.parser_version,
            chunk_profile_version=version.chunk_profile_version,
            state=DocumentVersionState.PUBLISHED,
            job_id=version.job_id,
        )
        return self.versions[version_id]

    async def iter_published_content(self) -> AsyncIterator[PublishedChunkRecord]:
        for version_id, chunk_rows in self.chunks.items():
            version = self.versions[version_id]
            document = next(d for d in self.documents if d.id == version.document_id)
            for chunk in chunk_rows:
                yield PublishedChunkRecord(
                    workspace_id=document.workspace_id,
                    space_id=document.space_id,
                    source_id=document.source_id,
                    document_id=document.id,
                    document_version_id=version.id,
                    chunk_id=chunk.id,
                    parent_id=chunk.parent_id,
                    structure_path=chunk.structure_path,
                    content=chunk.content,
                    parser_version=version.parser_version,
                    metadata=dict(chunk.metadata),
                )


class RecordingQdrant:
    def __init__(self) -> None:
        self.points: list[IndexPoint] = []
        self.alias_target: str | None = None

    async def current_alias_target(self, alias_name: str) -> str | None:
        return self.alias_target

    async def create_shadow(self, profile: CollectionProfile) -> None:
        return None

    async def activate(self, profile: CollectionProfile) -> None:
        self.alias_target = profile.collection_name

    async def upsert_points(self, profile: CollectionProfile, points: list[IndexPoint]) -> None:
        self.points.extend(points)


class NullRegistry:
    async def ensure_source(self, record: SourceRecord) -> SourceRecord:
        return record


class NullAudit:
    async def record(self, **event: object) -> None:
        return None


def _embed(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    return httpx.Response(200, json={"embeddings": [[0.5, 0.5, 0.5, 0.5] for _ in body["input"]]})


async def _profile_store(tmp_path: Path) -> tuple[JsonEmbeddingProfileStore, EmbeddingProfile]:
    store = JsonEmbeddingProfileStore(tmp_path / "profiles.json")
    profile = EmbeddingProfile(
        id=uuid4(),
        profile="parity-embed",
        version="v1",
        provider=EmbeddingProvider.OLLAMA,
        model_identifier="parity:v1",
        model_digest="d" * 64,
        dimensions=DIMENSIONS,
        context_limit=2048,
        tokenizer="test",
        data_policy=DataPolicy.LOCAL_ONLY,
    )
    await store.add(profile)
    await store.activate(profile.id)
    return store, profile


async def _bytes(data: bytes) -> AsyncIterator[bytes]:
    yield data


@pytest.mark.asyncio
async def test_incremental_ingest_and_authoritative_rebuild_produce_identical_payloads(
    tmp_path: Path,
) -> None:
    store, profile = await _profile_store(tmp_path)
    repository = RecordingRepository()
    qdrant = RecordingQdrant()
    client = httpx.AsyncClient(transport=httpx.MockTransport(_embed), follow_redirects=False)
    adapter_factory = create_embedding_adapter_factory(
        settings=Settings(env="test", ollama_url="http://ollama:11434"), http_client=client
    )
    handler = IngestUploadHandler(
        document_repository=repository,  # type: ignore[arg-type]
        blob_storage=FilesystemBlobStorage(tmp_path / "blobs"),
        artifact_publisher=FilesystemArtifactPublisher(tmp_path / "parsed"),
        embedding_profile_store=store,
        embedding_adapter_factory=adapter_factory,
        qdrant_store=qdrant,  # type: ignore[arg-type]
        source_registry=NullRegistry(),
        security_gate=ContentSecurityGateService(
            NullAudit(), policy=production_content_security_policy()
        ),
    )
    blob = FilesystemBlobStorage(tmp_path / "blobs")
    reference = await blob.put(
        _bytes(
            b"# Backup Runbook\n\n"
            b"## Nightly snapshot\n\n"
            b"Run the snapshot job SNAP-22 before midnight and verify the checksum.\n\n"
            b"## Restore drill\n\n"
            b"Restore into the disposable database and compare row counts with production.\n"
        ),
        media_type="text/markdown",
        original_name="backup.md",
    )
    job = Job(
        id=uuid4(),
        job_key="parity",
        operation="ingest_upload",
        target_key=reference.digest,
        profile_version="upload-v1",
        payload={
            "blob_digest": reference.digest,
            "media_type": "text/markdown",
            "original_name": "backup.md",
            "space_id": str(SPACE_ID),
            "workspace_id": str(WORKSPACE_ID),
            "source_id": str(SOURCE_ID),
            "external_id": "runbooks/backup.md",
            "locale": "en",
            "trust_level": "trusted_internal",
        },
        available_at=datetime.now(UTC),
    )
    await handler(
        JobContext(job=job, attempt_number=1, idempotency_key="k", cancellation=asyncio.Event())
    )
    ingested = {point.point_id: point for point in qdrant.points}
    assert ingested

    rebuilt_source = ProductionAuthoritativeIndexSource(
        document_repository=repository,  # type: ignore[arg-type]
        embedding_profile=profile,
        embedding_http_client=client,
        embedding_base_url="http://ollama:11434",
    )
    collection = CollectionProfile(
        kind="dense",  # type: ignore[arg-type]
        profile=profile.profile,
        version=profile.version,
        dimensions=profile.dimensions,
        model_digest=profile.model_digest,
    )
    rebuilt = {point.point_id: point async for point in rebuilt_source.iter_points(collection)}

    assert set(rebuilt) == set(ingested), "rebuild must cover exactly the ingested child chunks"
    for point_id, original in ingested.items():
        again = rebuilt[point_id]
        assert isinstance(again, IndexPoint)
        assert again.payload.as_dict() == original.payload.as_dict(), point_id
        assert again.sparse_indices == original.sparse_indices
        assert again.sparse_values == original.sparse_values
        # And the provenance that matters is really there, not vacuously equal.
        payload = again.payload
        assert payload.source_id == SOURCE_ID
        assert payload.trust_level == "trusted_internal"
        assert payload.language == "en"
        assert payload.content_type == "text/markdown"
        assert payload.location["structure_path"]
        assert isinstance(payload.location.get("line_start"), int)
        assert isinstance(payload.location.get("line_end"), int)
    sections = {point.payload.location.get("section") for point in rebuilt.values()}
    assert sections & {"Nightly snapshot", "Restore drill"}, sections
    await client.aclose()
