from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest

from ragcore.application.documents import (
    DocumentFailureCode,
    DocumentRecord,
    DocumentVersionRecord,
    DocumentVersionState,
)
from ragcore.application.jobs.models import (
    Job,
    JobContext,
    RetryableJobError,
    TerminalJobError,
)
from ragcore.application.models.selection import (
    ActiveEmbeddingSelectionProvider,
    ResolvedEmbeddingSelection,
)
from ragcore.application.sources import (
    SourceItemSummary,
    SourceOwnershipConflict,
    SourceRecord,
)
from ragcore.config import Settings
from ragcore.domain.audit import AuditEventType
from ragcore.domain.control import DataPolicy
from ragcore.domain.models import EmbeddingProfile, EmbeddingProvider, EmbeddingSelection
from ragcore.domain.sources import SourceSyncState, upload_source_id
from ragcore.infrastructure.blob.filesystem import FilesystemBlobStorage
from ragcore.infrastructure.ingestion.handler import (
    IngestUploadHandler,
    build_ingest_upload_handler,
)
from ragcore.infrastructure.models.embedding_factory import (
    EmbeddingAdapterFactory,
    create_embedding_adapter_factory,
)
from ragcore.infrastructure.models.persistence import JsonEmbeddingProfileStore
from ragcore.infrastructure.parsers.publisher import FilesystemArtifactPublisher
from ragcore.infrastructure.qdrant.models import CollectionProfile, IndexPoint
from ragcore.infrastructure.qdrant.rebuild import QdrantRebuildStore
from ragcore.infrastructure.security import (
    ContentSecurityGateService,
    production_content_security_policy,
)
from ragcore.retrieval.sparse import SparseEncoder

WORKSPACE_ID = uuid4()
SPACE_ID = uuid4()

_MODEL_DIGEST = "a" * 64


class FakeDocumentRepository:
    """Enough of DocumentRepository to drive the handler through a full publish."""

    def __init__(self) -> None:
        self.created: list[DocumentRecord] = []
        self.versions: dict[object, DocumentVersionRecord] = {}
        self.create_document_calls = 0
        self.create_version_calls = 0
        self.failed_versions: list[DocumentVersionRecord] = []

    async def mark_version_failed(  # type: ignore[no-untyped-def]
        self, version_id, *, failure_code: str, retryable: bool, failed_at
    ):
        current = self.versions.get(version_id)
        if current is None:
            return None
        failed = replace(
            current,
            state=DocumentVersionState.FAILED,
            failure_code=failure_code,
            failure_retryable=retryable,
            failed_at=failed_at,
        )
        self.versions[version_id] = failed
        self.failed_versions.append(failed)
        return failed

    async def record_failed_version(self, version: DocumentVersionRecord) -> DocumentVersionRecord:
        self.versions[version.id] = version
        self.failed_versions.append(version)
        return version

    async def create_document(self, document: DocumentRecord) -> DocumentRecord:
        self.created.append(document)
        self.create_document_calls += 1
        return document

    async def create_version(self, version: DocumentVersionRecord) -> DocumentVersionRecord:
        self.versions[version.id] = version
        self.create_version_calls += 1
        return version

    async def get_version(self, version_id: object) -> DocumentVersionRecord | None:
        return self.versions.get(version_id)

    async def get_document_by_source(
        self, workspace_id: object, source_key: str, external_id: str
    ) -> DocumentRecord | None:
        return next(
            (
                document
                for document in self.created
                if document.workspace_id == workspace_id
                and document.source_key == source_key
                and document.external_id == external_id
            ),
            None,
        )

    async def list_versions(self, document_id: object):  # type: ignore[no-untyped-def]
        raise AssertionError("should not be reached in these tests")

    async def publish_validated(self, version_id, artifacts, chunks):  # type: ignore[no-untyped-def]
        published = replace(self.versions[version_id], state=DocumentVersionState.PUBLISHED)
        self.versions[version_id] = published
        return published

    async def mark_source_deleted(self, document_id):  # type: ignore[no-untyped-def]
        raise AssertionError("should not be reached in these tests")

    async def reactivate_source(self, document_id):  # type: ignore[no-untyped-def]
        self.reactivated = [*getattr(self, "reactivated", []), document_id]
        self.created = [
            replace(document, source_deleted=False) if document.id == document_id else document
            for document in self.created
        ]

    async def list_searchable_versions(self, document_id):  # type: ignore[no-untyped-def]
        raise AssertionError("should not be reached in these tests")

    async def list_documents_by_space(self, space_id):  # type: ignore[no-untyped-def]
        raise AssertionError("should not be reached in these tests")


class FakeQdrantStore:
    """Records what the handler sends instead of talking to real Qdrant."""

    def __init__(self, *, alias_target: str | None = None) -> None:
        self.shadows: list[CollectionProfile] = []
        self.activated: list[CollectionProfile] = []
        self.verified: list[CollectionProfile] = []
        self.upserted: list[tuple[CollectionProfile, tuple[IndexPoint, ...]]] = []
        self.alias_target = alias_target
        self.call_log: list[str] = []

    async def current_alias_target(self, alias_name: str) -> str | None:
        self.call_log.append("current_alias_target")
        return self.alias_target

    async def create_shadow(self, profile: CollectionProfile) -> None:
        self.call_log.append("create_shadow")
        self.shadows.append(profile)

    async def verify_existing_selection(self, profile: CollectionProfile) -> int:
        self.call_log.append("verify_existing_selection")
        self.verified.append(profile)
        return 1

    async def activate(self, profile: CollectionProfile) -> None:
        self.call_log.append("activate")
        self.activated.append(profile)
        self.alias_target = profile.collection_name

    async def upsert_points(self, profile: CollectionProfile, points: list[IndexPoint]) -> None:
        self.call_log.append("upsert_points")
        self.upserted.append((profile, tuple(points)))


class FakeSourceRegistry:
    """Remembers what the handler reported back, so a test can tell an ingest
    that *ran* from one that also closed the sync loop it belongs to."""

    def __init__(self) -> None:
        self.ensured: list[SourceRecord] = []
        # external_id -> the discovered fingerprint the sync is waiting on.
        self.pending: dict[str, str] = {}
        self.applied: list[tuple[str, str, UUID | None]] = []
        self.failed: list[tuple[str, str, str, bool]] = []
        self.failed_job_ids: list[object] = []
        self.converged: list[tuple[SourceSyncState, bool]] = []
        self.summary = SourceItemSummary()

    async def ensure_source(self, record: SourceRecord) -> SourceRecord:
        self.ensured.append(record)
        return record

    async def mark_item_ingested(
        self, source_id, external_id, *, fingerprint, document_id, now
    ) -> bool:
        if self.pending.get(external_id) != fingerprint:
            return False
        self.applied.append((external_id, fingerprint, document_id))
        return True

    async def mark_item_failed(
        self, source_id, external_id, *, fingerprint, failure_code, retryable, now, job_id=None
    ) -> bool:
        if self.pending.get(external_id) != fingerprint:
            return False
        self.failed.append((external_id, fingerprint, failure_code, retryable))
        # The job that failed is what an operator retries: an item whose
        # discovered fingerprint is unchanged is never re-enqueued by a sync.
        self.failed_job_ids.append(job_id)
        return True

    async def summarize_items(self, source_id) -> SourceItemSummary:
        return self.summary

    async def converge_sync_state(self, source_id, state, *, now, successful=False):
        self.converged.append((state, successful))
        return None


class RecordingAudit:
    def __init__(self) -> None:
        self.events: list[dict[str, object]] = []

    async def record(self, **event: object) -> None:
        self.events.append(event)


def _embed_response(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    vectors = [[0.1, 0.2, 0.3, 0.4] for _ in body["input"]]
    return httpx.Response(200, json={"embeddings": vectors})


def _handler(
    *,
    blob_root: Path,
    profile_store: JsonEmbeddingProfileStore,
    document_repository: object | None = None,
    qdrant_store: object | None = None,
    source_registry: object | None = None,
    audit: RecordingAudit | None = None,
    embed_response: object | None = None,
    security_audit: RecordingAudit | None = None,
    embedding_adapter_factory: EmbeddingAdapterFactory | None = None,
    embedding_selection_resolver: ActiveEmbeddingSelectionProvider | None = None,
) -> IngestUploadHandler:
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(embed_response or _embed_response),  # type: ignore[arg-type]
        follow_redirects=False,
    )
    configured_factory = embedding_adapter_factory or create_embedding_adapter_factory(
        settings=Settings(env="test", ollama_url="http://ollama:11434"),
        http_client=client,
    )
    return IngestUploadHandler(
        document_repository=document_repository or FakeDocumentRepository(),  # type: ignore[arg-type]
        blob_storage=FilesystemBlobStorage(blob_root),
        artifact_publisher=FilesystemArtifactPublisher(blob_root / "parsed"),
        embedding_profile_store=profile_store,
        embedding_adapter_factory=configured_factory,
        qdrant_store=qdrant_store or QdrantRebuildStore(client=None),  # type: ignore[arg-type]
        embedding_selection_resolver=embedding_selection_resolver,
        source_registry=source_registry or FakeSourceRegistry(),  # type: ignore[arg-type]
        # The real production gate with the real production policy: the unit
        # tests exercise the exact security boundary the worker runs.
        security_gate=ContentSecurityGateService(
            audit or RecordingAudit(), policy=production_content_security_policy()
        ),
        security_audit=security_audit,  # type: ignore[arg-type]
    )


def _job(payload: dict[str, object], *, job_id: UUID | None = None) -> Job:
    return Job(
        id=job_id or uuid4(),
        job_key="test-job",
        operation="ingest_upload",
        target_key="abc",
        profile_version="upload-v1",
        payload=payload,
        available_at=datetime.now(UTC),
    )


def _ctx(
    payload: dict[str, object], *, job_id: UUID | None = None, attempt_number: int = 1
) -> JobContext:
    job = _job(payload, job_id=job_id)
    return JobContext(
        job=job,
        attempt_number=attempt_number,
        idempotency_key="test",
        cancellation=asyncio.Event(),
    )


def _empty_profile_store(tmp_path: Path) -> JsonEmbeddingProfileStore:
    return JsonEmbeddingProfileStore(tmp_path / "profiles.json")


async def _active_profile_store(tmp_path: Path) -> JsonEmbeddingProfileStore:
    store = JsonEmbeddingProfileStore(tmp_path / "profiles.json")
    profile = EmbeddingProfile(
        id=uuid4(),
        profile="test-embed",
        version="v1",
        provider=EmbeddingProvider.OLLAMA,
        model_identifier="test-embed:v1",
        model_digest=_MODEL_DIGEST,
        dimensions=4,
        context_limit=2048,
        tokenizer="test",
        data_policy=DataPolicy.LOCAL_ONLY,
    )
    await store.add(profile)
    await store.activate(profile.id)
    return store


async def _active_modelforge_profile_store(
    tmp_path: Path,
) -> tuple[JsonEmbeddingProfileStore, EmbeddingProfile]:
    store = JsonEmbeddingProfileStore(tmp_path / "profiles.json")
    profile = EmbeddingProfile(
        id=uuid4(),
        profile="test-modelforge",
        version="v1",
        provider=EmbeddingProvider.MODELFORGE,
        model_identifier="rag.embedding@1",
        model_digest="c" * 64,
        dimensions=4,
        context_limit=8192,
        tokenizer="capability-managed",
        data_policy=DataPolicy.LOCAL_ONLY,
        embedding_space_id=uuid4(),
    )
    await store.add(profile)
    await store.activate(profile.id)
    return store, profile


class FixedSelectionResolver:
    def __init__(self, profile: EmbeddingProfile, *, route: str) -> None:
        self.selected = ResolvedEmbeddingSelection(
            generation=3,
            profile=profile,
            selection=EmbeddingSelection.from_profile(profile, experiment_route_key=route),
        )

    async def resolve_active(self) -> ResolvedEmbeddingSelection:
        return self.selected


@pytest.mark.asyncio
async def test_malformed_payload_is_a_terminal_error(tmp_path: Path) -> None:
    handler = _handler(blob_root=tmp_path, profile_store=_empty_profile_store(tmp_path))
    with pytest.raises(TerminalJobError, match="malformed"):
        await handler(_ctx({"blob_digest": "x"}))


@pytest.mark.asyncio
async def test_missing_blob_is_a_terminal_error(tmp_path: Path) -> None:
    handler = _handler(blob_root=tmp_path, profile_store=_empty_profile_store(tmp_path))
    payload: dict[str, object] = {
        "blob_digest": "0" * 64,
        "media_type": "text/plain",
        "original_name": "runbook.txt",
        "space_id": str(SPACE_ID),
        "workspace_id": str(WORKSPACE_ID),
    }
    with pytest.raises(TerminalJobError, match="no longer present"):
        await handler(_ctx(payload))


@pytest.mark.asyncio
async def test_no_active_embedding_profile_is_retryable(tmp_path: Path) -> None:
    blob_storage = FilesystemBlobStorage(tmp_path)
    reference = await blob_storage.put(
        _bytes_iter(b"The runbook says to restart the service."),
        media_type="text/plain",
        original_name="runbook.txt",
    )
    handler = _handler(blob_root=tmp_path, profile_store=_empty_profile_store(tmp_path))
    payload: dict[str, object] = {
        "blob_digest": reference.digest,
        "media_type": "text/plain",
        "original_name": "runbook.txt",
        "space_id": str(SPACE_ID),
        "workspace_id": str(WORKSPACE_ID),
    }
    with pytest.raises(RetryableJobError, match="embedding profile"):
        await handler(_ctx(payload))


async def _make_payload(tmp_path: Path, *, filename: str = "runbook.txt") -> dict[str, object]:
    blob_storage = FilesystemBlobStorage(tmp_path)
    reference = await blob_storage.put(
        _bytes_iter(
            b"Fleet Restart Runbook\n\n"
            b"Step one: confirm the gateway is unreachable.\n"
            b"Step two: cycle the breaker and wait ten seconds.\n"
        ),
        media_type="text/plain",
        original_name=filename,
    )
    return {
        "blob_digest": reference.digest,
        "media_type": "text/plain",
        "original_name": filename,
        "space_id": str(SPACE_ID),
        "workspace_id": str(WORKSPACE_ID),
    }


@pytest.mark.asyncio
async def test_happy_path_publishes_and_indexes_a_document_with_a_matching_chunk_profile(
    tmp_path: Path,
) -> None:
    """Regression test for a real production bug: the indexed payload's
    ``chunk_profile_version`` must equal the *collection* profile's version
    (what ``QdrantIndexAdapter.upsert_points`` actually validates against),
    not the domain ``ChunkProfile`` enum value the handler used to send --
    every real upload failed indexing until this was fixed.
    """

    documents = FakeDocumentRepository()
    qdrant = FakeQdrantStore()
    handler = _handler(
        blob_root=tmp_path,
        profile_store=await _active_profile_store(tmp_path),
        document_repository=documents,
        qdrant_store=qdrant,
    )
    payload = await _make_payload(tmp_path)

    await handler(_ctx(payload))

    assert documents.create_document_calls == 1
    assert documents.create_version_calls == 1
    [(profile, points)] = qdrant.upserted
    assert points
    encoder = SparseEncoder()
    for point in points:
        assert point.payload.chunk_profile_version == profile.version
        assert point.payload.embedding_model_digest == profile.model_digest
        assert point.payload.status == "published"
        assert len(point.dense_vector) == profile.dimensions
        # Hybrid indexing: every point must carry the same sparse lexical
        # vector the query-side encoder would produce for its text.
        expected_sparse = encoder.encode_document(point.payload.text)
        assert point.sparse_indices == expected_sparse.indices
        assert point.sparse_values == expected_sparse.values
        assert point.sparse_indices


@pytest.mark.asyncio
async def test_ingest_uses_durable_route_and_collection_selection(
    tmp_path: Path,
) -> None:
    credential_file = tmp_path / "modelforge-credential"
    credential_file.write_text("mf_" + "x" * 48, encoding="utf-8")
    credential_file.chmod(0o600)
    settings = Settings(
        env="test",
        blob_root=tmp_path,
        parsed_root=tmp_path / "parsed",
        temp_root=tmp_path / "temp",
        model_state_root=tmp_path / "models",
        ollama_url="http://ollama:11434",
        modelforge_base_url="http://modelforge:8000",
        modelforge_credential_file=credential_file,
        modelforge_embedding_experiment_route="stale-global-route",
    )
    profile = EmbeddingProfile(
        id=uuid4(),
        profile="test-modelforge",
        version="v1",
        provider=EmbeddingProvider.MODELFORGE,
        model_identifier="rag.embedding@1",
        model_digest="c" * 64,
        dimensions=4,
        context_limit=8192,
        tokenizer="capability-managed",
        data_policy=DataPolicy.LOCAL_ONLY,
        embedding_space_id=uuid4(),
    )
    profile_store = JsonEmbeddingProfileStore(settings.embedding_profiles_path)
    await profile_store.add(profile)
    await profile_store.activate(profile.id)
    seen: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        data = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "capability": "rag.embedding@1",
                "dimension": profile.dimensions,
                "normalized": True,
                "embedding_space_id": str(profile.embedding_space_id),
                "data": [[1.0, 0.0, 0.0, 0.0] for _ in data["input"]],
                "request_id": str(uuid4()),
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond), follow_redirects=False)
    documents = FakeDocumentRepository()
    qdrant = FakeQdrantStore()
    handler = build_ingest_upload_handler(
        settings=settings,
        document_repository=documents,
        source_registry=FakeSourceRegistry(),  # type: ignore[arg-type]
        security_audit=RecordingAudit(),  # type: ignore[arg-type]
        embedding_http_client=client,
        qdrant_store=qdrant,  # type: ignore[arg-type]
        embedding_selection_resolver=FixedSelectionResolver(profile, route="rc-canary-2026-09"),
    )

    await handler(_ctx(await _make_payload(tmp_path)))

    assert seen
    assert all(
        request.url.path == "/api/v1/capability-experiments/rc-canary-2026-09/invoke"
        for request in seen
    )
    assert all(json.loads(request.content)["input_type"] == "document" for request in seen)
    [(collection_profile, points)] = qdrant.upserted
    assert collection_profile.collection_name == "rag_dense_test-modelforge_v1"
    assert collection_profile.model_digest == profile.model_digest
    assert collection_profile.embedding_space_id == profile.embedding_space_id
    assert qdrant.call_log.count("verify_existing_selection") == 1
    assert qdrant.call_log.count("create_shadow") == 0
    assert "current_alias_target" not in qdrant.call_log
    assert qdrant.activated == []
    assert all(point.payload.embedding_space_id == profile.embedding_space_id for point in points)


@pytest.mark.asyncio
async def test_selected_ingest_fails_closed_when_pinned_collection_is_missing(
    tmp_path: Path,
) -> None:
    class MissingCollectionStore(FakeQdrantStore):
        async def verify_existing_selection(self, profile: CollectionProfile) -> int:
            self.call_log.append("verify_existing_selection")
            raise RuntimeError("pinned collection is missing")

    profile_store, profile = await _active_modelforge_profile_store(tmp_path)
    qdrant = MissingCollectionStore()

    class FakeEmbedder:
        async def embed(
            self, texts: object, *, query: bool = False
        ) -> tuple[tuple[float, ...], ...]:
            return tuple((1.0, 0.0, 0.0, 0.0) for _ in texts)  # type: ignore[arg-type]

    handler = _handler(
        blob_root=tmp_path,
        profile_store=profile_store,
        qdrant_store=qdrant,
        embedding_adapter_factory=lambda _profile, *, experiment_route_key=None: FakeEmbedder(),
        embedding_selection_resolver=FixedSelectionResolver(profile, route="lab-current-route"),
    )

    with pytest.raises(RetryableJobError, match="selected index collection could not be verified"):
        await handler(_ctx(await _make_payload(tmp_path)))

    assert qdrant.call_log.count("verify_existing_selection") == 1
    assert qdrant.call_log.count("create_shadow") == 0
    assert qdrant.upserted == []


@pytest.mark.asyncio
async def test_retrying_the_same_job_does_not_recreate_the_document(tmp_path: Path) -> None:
    """A retry after a failure (e.g. a transient indexing error) must not
    crash on a duplicate-key error when it reaches ``create_document`` again.
    """

    documents = FakeDocumentRepository()
    profile_store = await _active_profile_store(tmp_path)
    job_id = uuid4()
    payload = await _make_payload(tmp_path)

    first_qdrant = FakeQdrantStore()
    handler = _handler(
        blob_root=tmp_path,
        profile_store=profile_store,
        document_repository=documents,
        qdrant_store=first_qdrant,
    )
    await handler(_ctx(payload, job_id=job_id))
    assert documents.create_document_calls == 1

    second_qdrant = FakeQdrantStore()
    retry_handler = _handler(
        blob_root=tmp_path,
        profile_store=profile_store,
        document_repository=documents,
        qdrant_store=second_qdrant,
    )
    await retry_handler(_ctx(payload, job_id=job_id))

    assert documents.create_document_calls == 1
    assert documents.create_version_calls == 1
    assert second_qdrant.upserted


@pytest.mark.asyncio
async def test_same_source_and_external_id_reuses_the_document_for_a_new_version(
    tmp_path: Path,
) -> None:
    """The wikisync case: a page edited between syncs must land as a new
    version of the *same* document, not a new document -- re-ingesting the
    same (source_id, external_id) with different content must not hit
    content.documents' unique constraint on (workspace_id, source_key,
    external_id).
    """

    documents = FakeDocumentRepository()
    profile_store = await _active_profile_store(tmp_path)
    source_id = str(uuid4())

    first_payload = await _make_payload(tmp_path, filename="page.md")
    first_payload["source_id"] = source_id
    first_payload["external_id"] = "wiki-page-42"
    first_handler = _handler(
        blob_root=tmp_path,
        profile_store=profile_store,
        document_repository=documents,
        qdrant_store=FakeQdrantStore(),
    )
    await first_handler(_ctx(first_payload))
    assert documents.create_document_calls == 1
    assert documents.create_version_calls == 1
    [first_document] = documents.created

    blob_storage = FilesystemBlobStorage(tmp_path)
    edited_reference = await blob_storage.put(
        _bytes_iter(
            b"Fleet Restart Runbook (v2)\n\n"
            b"Step one: page the on-call engineer first.\n"
            b"Step two: cycle the breaker and wait ten seconds.\n"
        ),
        media_type="text/plain",
        original_name="page.md",
    )
    second_payload = dict(first_payload)
    second_payload["blob_digest"] = edited_reference.digest
    second_handler = _handler(
        blob_root=tmp_path,
        profile_store=profile_store,
        document_repository=documents,
        qdrant_store=FakeQdrantStore(),
    )
    await second_handler(_ctx(second_payload))

    assert documents.create_document_calls == 1
    assert documents.create_version_calls == 2
    assert {version.document_id for version in documents.versions.values()} == {first_document.id}


async def test_re_presented_retired_document_is_reactivated(tmp_path: Path) -> None:
    """A sync retired an item, then the source presents it again: the new version
    must attach to the same document AND clear source_deleted, otherwise the
    freshly published version would stay unsearchable forever."""

    documents = FakeDocumentRepository()
    profile_store = await _active_profile_store(tmp_path)
    source_id = str(uuid4())
    payload = await _make_payload(tmp_path, filename="page.md")
    payload["source_id"] = source_id
    payload["external_id"] = "record-7"
    await _handler(
        blob_root=tmp_path,
        profile_store=profile_store,
        document_repository=documents,
        qdrant_store=FakeQdrantStore(),
    )(_ctx(payload))
    [document] = documents.created
    documents.created = [replace(document, source_deleted=True)]

    blob_storage = FilesystemBlobStorage(tmp_path)
    edited = await blob_storage.put(
        _bytes_iter(b"Record seven, revised. It came back after a retirement."),
        media_type="text/plain",
        original_name="page.md",
    )
    second = dict(payload)
    second["blob_digest"] = edited.digest
    await _handler(
        blob_root=tmp_path,
        profile_store=profile_store,
        document_repository=documents,
        qdrant_store=FakeQdrantStore(),
    )(_ctx(second))

    assert documents.create_document_calls == 1
    assert documents.create_version_calls == 2
    assert getattr(documents, "reactivated", []) == [document.id]
    assert documents.created[0].source_deleted is False


@pytest.mark.asyncio
async def test_first_run_bootstraps_the_collection_and_alias_exactly_once(
    tmp_path: Path,
) -> None:
    qdrant = FakeQdrantStore(alias_target=None)
    handler = _handler(
        blob_root=tmp_path,
        profile_store=await _active_profile_store(tmp_path),
        qdrant_store=qdrant,
    )
    await handler(_ctx(await _make_payload(tmp_path)))

    assert qdrant.call_log.count("create_shadow") == 1
    assert qdrant.call_log.count("activate") == 1


@pytest.mark.asyncio
async def test_ingest_into_the_already_active_collection_never_touches_the_alias(
    tmp_path: Path,
) -> None:
    profile_store = await _active_profile_store(tmp_path)
    qdrant = FakeQdrantStore(alias_target="rag_dense_test-embed_v1")
    handler = _handler(blob_root=tmp_path, profile_store=profile_store, qdrant_store=qdrant)
    await handler(_ctx(await _make_payload(tmp_path)))

    assert qdrant.shadows == []
    assert qdrant.activated == []
    assert qdrant.upserted


@pytest.mark.asyncio
async def test_alias_pointing_at_another_collection_makes_the_job_retry(
    tmp_path: Path,
) -> None:
    """A profile migration owns the alias; a normal ingest must never flip it
    back to the old collection or write into the wrong one."""

    qdrant = FakeQdrantStore(alias_target="rag_dense_test-embed_v2-shadow")
    handler = _handler(
        blob_root=tmp_path,
        profile_store=await _active_profile_store(tmp_path),
        qdrant_store=qdrant,
    )
    with pytest.raises(RetryableJobError, match="does not match the active embedding profile"):
        await handler(_ctx(await _make_payload(tmp_path)))

    assert qdrant.shadows == []
    assert qdrant.activated == []
    assert qdrant.upserted == []


@pytest.mark.asyncio
async def test_version_is_published_only_after_a_successful_index_upsert(
    tmp_path: Path,
) -> None:
    """A version PostgreSQL calls PUBLISHED must already be searchable: when
    the Qdrant upsert fails, the job retries and the version stays unpublished."""

    class FailingQdrantStore(FakeQdrantStore):
        async def upsert_points(self, profile: CollectionProfile, points: list[IndexPoint]) -> None:
            raise RuntimeError("qdrant is down")

    documents = FakeDocumentRepository()
    handler = _handler(
        blob_root=tmp_path,
        profile_store=await _active_profile_store(tmp_path),
        document_repository=documents,
        qdrant_store=FailingQdrantStore(alias_target=None),
    )
    with pytest.raises(RetryableJobError, match="indexing the document failed"):
        await handler(_ctx(await _make_payload(tmp_path)))

    assert all(
        version.state is not DocumentVersionState.PUBLISHED
        for version in documents.versions.values()
    )


@pytest.mark.asyncio
async def test_document_language_is_detected_not_defaulted(tmp_path: Path) -> None:
    """Dutch content without an explicit locale must be indexed as ``nl``,
    and an explicit locale must win over detection."""

    blob_storage = FilesystemBlobStorage(tmp_path)
    dutch = (
        b"Dit is een handleiding voor het herstarten van de dienst.\n\n"
        b"Controleer eerst of de gateway niet bereikbaar is en wacht daarna tien\n"
        b"seconden voordat de schakelaar opnieuw wordt omgezet. Het systeem moet\n"
        b"daarna weer normaal werken en de storing zou verholpen moeten zijn.\n"
    )
    reference = await blob_storage.put(
        _bytes_iter(dutch), media_type="text/plain", original_name="handleiding.txt"
    )
    payload: dict[str, object] = {
        "blob_digest": reference.digest,
        "media_type": "text/plain",
        "original_name": "handleiding.txt",
        "space_id": str(SPACE_ID),
        "workspace_id": str(WORKSPACE_ID),
    }
    profile_store = await _active_profile_store(tmp_path)

    detected = FakeQdrantStore()
    await _handler(blob_root=tmp_path, profile_store=profile_store, qdrant_store=detected)(
        _ctx(payload)
    )
    [(_, points)] = detected.upserted
    assert {point.payload.language for point in points} == {"nl"}

    explicit = FakeQdrantStore()
    await _handler(blob_root=tmp_path, profile_store=profile_store, qdrant_store=explicit)(
        _ctx({**payload, "locale": "EN-us"})
    )
    [(_, points)] = explicit.upserted
    assert {point.payload.language for point in points} == {"en"}


@pytest.mark.asyncio
async def test_code_uploads_use_the_code_chunk_profile(tmp_path: Path) -> None:
    blob_storage = FilesystemBlobStorage(tmp_path)
    reference = await blob_storage.put(
        _bytes_iter(b"def restart_gateway():\n    return cycle_breaker(wait_seconds=10)\n"),
        media_type="text/plain",
        original_name="restart.py",
    )
    documents = FakeDocumentRepository()
    await _handler(
        blob_root=tmp_path,
        profile_store=await _active_profile_store(tmp_path),
        document_repository=documents,
        qdrant_store=FakeQdrantStore(),
    )(
        _ctx(
            {
                "blob_digest": reference.digest,
                "media_type": "text/plain",
                "original_name": "restart.py",
                "space_id": str(SPACE_ID),
                "workspace_id": str(WORKSPACE_ID),
            }
        )
    )
    [version] = documents.versions.values()
    assert version.chunk_profile_version == "code-v1"


@pytest.mark.asyncio
async def test_chunk_locations_carry_source_line_numbers(tmp_path: Path) -> None:
    qdrant = FakeQdrantStore()
    handler = _handler(
        blob_root=tmp_path,
        profile_store=await _active_profile_store(tmp_path),
        qdrant_store=qdrant,
    )
    await handler(_ctx(await _make_payload(tmp_path)))
    [(_, points)] = qdrant.upserted
    assert all(
        isinstance(point.payload.location.get("line_start"), int)
        and isinstance(point.payload.location.get("line_end"), int)
        for point in points
    )


async def _bytes_iter(data: bytes):  # type: ignore[no-untyped-def]
    yield data


# --- canonical source identity --------------------------------------------


@pytest.mark.asyncio
async def test_every_point_carries_the_callers_source_id_and_the_registry_learns_it(
    tmp_path: Path,
) -> None:
    """The source identity a caller hands to the upload API is the one and
    only source identity every indexed point stores -- never a synthetic
    per-document UUID (the bug this test pins): two documents of one source
    share one ``source_id``, which is what ``source_ids`` filters match."""

    documents = FakeDocumentRepository()
    qdrant = FakeQdrantStore()
    registry = FakeSourceRegistry()
    source_a = uuid4()
    handler = _handler(
        blob_root=tmp_path,
        profile_store=await _active_profile_store(tmp_path),
        document_repository=documents,
        qdrant_store=qdrant,
        source_registry=registry,
    )
    first = {
        **(await _make_payload(tmp_path, filename="one.txt")),
        "source_id": str(source_a),
        "external_id": "one",
    }
    second = {
        **(await _make_payload(tmp_path, filename="two.txt")),
        "source_id": str(source_a),
        "external_id": "two",
    }
    await handler(_ctx(first))
    await handler(_ctx(second))

    stored = {point.payload.source_id for _, points in qdrant.upserted for point in points}
    assert stored == {source_a}
    assert {document.source_id for document in documents.created} == {source_a}
    assert {document.source_key for document in documents.created} == {str(source_a)}
    assert registry.ensured and all(record.id == source_a for record in registry.ensured)


@pytest.mark.asyncio
async def test_an_ad_hoc_upload_belongs_to_the_spaces_builtin_uploads_source(
    tmp_path: Path,
) -> None:
    documents = FakeDocumentRepository()
    qdrant = FakeQdrantStore()
    registry = FakeSourceRegistry()
    handler = _handler(
        blob_root=tmp_path,
        profile_store=await _active_profile_store(tmp_path),
        document_repository=documents,
        qdrant_store=qdrant,
        source_registry=registry,
    )
    await handler(_ctx(await _make_payload(tmp_path)))

    expected = upload_source_id(SPACE_ID)
    [(_, points)] = qdrant.upserted
    assert {point.payload.source_id for point in points} == {expected}
    [document] = documents.created
    assert document.source_id == expected
    assert registry.ensured[0].id == expected
    assert registry.ensured[0].name == "Uploads"


@pytest.mark.asyncio
async def test_version_records_its_job_and_the_points_carry_full_locations(
    tmp_path: Path,
) -> None:
    documents = FakeDocumentRepository()
    qdrant = FakeQdrantStore()
    job_id = uuid4()
    handler = _handler(
        blob_root=tmp_path,
        profile_store=await _active_profile_store(tmp_path),
        document_repository=documents,
        qdrant_store=qdrant,
    )
    await handler(_ctx(await _make_payload(tmp_path), job_id=job_id))
    [version] = documents.versions.values()
    assert version.job_id == job_id
    [(_, points)] = qdrant.upserted
    for point in points:
        assert point.payload.location["structure_path"]
        assert isinstance(point.payload.location.get("line_start"), int)


# --- terminal failure lifecycle -------------------------------------------


@pytest.mark.asyncio
async def test_unsupported_media_type_is_terminal_and_leaves_a_failed_version(
    tmp_path: Path,
) -> None:
    documents = FakeDocumentRepository()
    handler = _handler(
        blob_root=tmp_path,
        profile_store=await _active_profile_store(tmp_path),
        document_repository=documents,
    )
    payload = await _make_payload(tmp_path, filename="data.bin")
    payload["media_type"] = "application/octet-stream"
    job_id = uuid4()

    with pytest.raises(TerminalJobError) as error:
        await handler(_ctx(payload, job_id=job_id))

    # The upload policy would normally reject this type at the API; the gate
    # is the worker-side boundary that does so fail-closed here.
    assert error.value.details["failure_code"] in {
        DocumentFailureCode.SECURITY_QUARANTINED.value,
        DocumentFailureCode.UNSUPPORTED_MEDIA_TYPE.value,
    }
    [failed] = documents.failed_versions
    assert failed.state is DocumentVersionState.FAILED
    assert failed.failure_code == error.value.details["failure_code"]
    assert failed.failure_retryable is False
    assert failed.job_id == job_id
    assert failed.failed_at is not None
    # The document itself exists so the Control Plane can show it as Failed.
    [document] = documents.created
    assert failed.document_id == document.id


@pytest.mark.asyncio
async def test_quarantined_content_is_terminal_audited_and_never_parsed(tmp_path: Path) -> None:
    documents = FakeDocumentRepository()
    audit = RecordingAudit()
    handler = _handler(
        blob_root=tmp_path,
        profile_store=await _active_profile_store(tmp_path),
        document_repository=documents,
        audit=audit,
    )
    blob_storage = FilesystemBlobStorage(tmp_path)
    reference = await blob_storage.put(
        _bytes_iter(b"%PDF-1.7 pretending to be a text file"),
        media_type="text/plain",
        original_name="note.txt",
    )
    payload: dict[str, object] = {
        "blob_digest": reference.digest,
        "media_type": "text/plain",
        "original_name": "note.txt",
        "space_id": str(SPACE_ID),
        "workspace_id": str(WORKSPACE_ID),
    }

    with pytest.raises(TerminalJobError) as error:
        await handler(_ctx(payload))

    assert error.value.details["failure_code"] == DocumentFailureCode.SECURITY_QUARANTINED.value
    [event] = audit.events
    assert event["details"]["reason"] == "mime_mismatch"  # type: ignore[index]
    [failed] = documents.failed_versions
    assert failed.failure_code == DocumentFailureCode.SECURITY_QUARANTINED.value
    assert failed.parser_version == "none"


def _failing_embed_response(request: httpx.Request) -> httpx.Response:
    return httpx.Response(503, json={"error": "model loading"})


@pytest.mark.asyncio
async def test_a_retryable_failure_is_recorded_only_on_the_final_attempt(tmp_path: Path) -> None:
    documents = FakeDocumentRepository()
    profile_store = await _active_profile_store(tmp_path)
    handler = _handler(
        blob_root=tmp_path,
        profile_store=profile_store,
        document_repository=documents,
        embed_response=_failing_embed_response,
    )
    payload = await _make_payload(tmp_path)
    job_id = uuid4()

    with pytest.raises(RetryableJobError):
        await handler(_ctx(payload, job_id=job_id, attempt_number=1))
    assert documents.failed_versions == []  # the worker will retry; nothing to show yet

    with pytest.raises(RetryableJobError) as error:
        await handler(_ctx(payload, job_id=job_id, attempt_number=3))
    assert error.value.details["failure_code"] == DocumentFailureCode.EMBEDDING_FAILED.value
    [failed] = documents.failed_versions
    assert failed.failure_code == DocumentFailureCode.EMBEDDING_FAILED.value
    assert failed.failure_retryable is True
    assert failed.job_id == job_id


class _BrokenIndexStore(FakeQdrantStore):
    async def upsert_points(self, profile: CollectionProfile, points: list[IndexPoint]) -> None:
        raise RuntimeError("qdrant down")


@pytest.mark.asyncio
async def test_index_failure_on_the_last_attempt_fails_the_created_version(
    tmp_path: Path,
) -> None:
    """By the time indexing runs the VALIDATED version already exists; a
    final failure must flip *that* version to FAILED, never leave it
    'processing' forever next to a failed job."""

    documents = FakeDocumentRepository()
    handler = _handler(
        blob_root=tmp_path,
        profile_store=await _active_profile_store(tmp_path),
        document_repository=documents,
        qdrant_store=_BrokenIndexStore(),
    )
    payload = await _make_payload(tmp_path)
    job_id = uuid4()

    with pytest.raises(RetryableJobError):
        await handler(_ctx(payload, job_id=job_id, attempt_number=3))

    [version] = documents.versions.values()
    assert version.state is DocumentVersionState.FAILED
    assert version.failure_code == DocumentFailureCode.INDEX_FAILED.value
    assert version.failure_retryable is True
    assert version.job_id == job_id


# -- closing the loop a sync opened -----------------------------------------


async def _sync_payload(tmp_path: Path, source_id: UUID, external_id: str) -> dict[str, object]:
    """What SourceSyncService enqueues: a canonical source id, a stable
    external id, and a blob stored under the discovered fingerprint."""

    payload = await _make_payload(tmp_path, filename=external_id)
    payload["source_id"] = str(source_id)
    payload["external_id"] = external_id
    return payload


@pytest.mark.asyncio
async def test_a_published_sync_item_is_reported_applied_and_settles_the_source(
    tmp_path: Path,
) -> None:
    source_id = uuid4()
    registry = FakeSourceRegistry()
    payload = await _sync_payload(tmp_path, source_id, "runbooks/fleet.txt")
    registry.pending["runbooks/fleet.txt"] = str(payload["blob_digest"])
    registry.summary = SourceItemSummary(total=1, applied=1)
    handler = _handler(
        blob_root=tmp_path,
        profile_store=await _active_profile_store(tmp_path),
        document_repository=FakeDocumentRepository(),
        qdrant_store=FakeQdrantStore(),
        source_registry=registry,
    )

    await handler(_ctx(payload))

    [(external_id, fingerprint, document_id)] = registry.applied
    assert (external_id, fingerprint) == ("runbooks/fleet.txt", payload["blob_digest"])
    assert document_id is not None, "the applied item must point at the document it produced"
    assert registry.converged == [(SourceSyncState.COMPLETED, True)]


@pytest.mark.asyncio
async def test_a_source_with_work_left_is_not_settled_as_completed(tmp_path: Path) -> None:
    source_id = uuid4()
    registry = FakeSourceRegistry()
    payload = await _sync_payload(tmp_path, source_id, "runbooks/fleet.txt")
    registry.pending["runbooks/fleet.txt"] = str(payload["blob_digest"])
    # A sibling item this job knows nothing about is still in flight.
    registry.summary = SourceItemSummary(total=2, applied=1, pending=1)
    handler = _handler(
        blob_root=tmp_path,
        profile_store=await _active_profile_store(tmp_path),
        document_repository=FakeDocumentRepository(),
        qdrant_store=FakeQdrantStore(),
        source_registry=registry,
    )

    await handler(_ctx(payload))

    assert registry.converged == [(SourceSyncState.AWAITING_INGEST, False)]


@pytest.mark.asyncio
async def test_an_ad_hoc_upload_never_settles_a_source(tmp_path: Path) -> None:
    """No remembered item means no sync is waiting: the marks miss and the
    source's own state is left exactly as it was."""

    registry = FakeSourceRegistry()
    handler = _handler(
        blob_root=tmp_path,
        profile_store=await _active_profile_store(tmp_path),
        document_repository=FakeDocumentRepository(),
        qdrant_store=FakeQdrantStore(),
        source_registry=registry,
    )

    await handler(_ctx(await _make_payload(tmp_path)))

    assert registry.applied == []
    assert registry.converged == []


@pytest.mark.asyncio
async def test_a_terminally_failed_sync_item_is_reported_failed(tmp_path: Path) -> None:
    source_id = uuid4()
    registry = FakeSourceRegistry()
    payload = await _sync_payload(tmp_path, source_id, "runbooks/fleet.txt")
    registry.pending["runbooks/fleet.txt"] = str(payload["blob_digest"])
    registry.summary = SourceItemSummary(total=1, failed=1)
    handler = _handler(
        blob_root=tmp_path,
        # No active embedding profile: the ingest cannot proceed.
        profile_store=_empty_profile_store(tmp_path),
        document_repository=FakeDocumentRepository(),
        qdrant_store=FakeQdrantStore(),
        source_registry=registry,
    )

    with pytest.raises(RetryableJobError):
        # The last allowed attempt: a retryable error that will not be retried
        # again is a final failure, and final failures are what a sync needs.
        await handler(_ctx(payload, attempt_number=5))

    [(external_id, fingerprint, code, retryable)] = registry.failed
    assert (external_id, fingerprint) == ("runbooks/fleet.txt", payload["blob_digest"])
    assert code == "no_embedding_profile" and retryable is True
    assert registry.converged == [(SourceSyncState.COMPLETED_WITH_FAILURES, False)]


@pytest.mark.asyncio
async def test_a_retryable_failure_that_will_be_retried_reports_nothing(tmp_path: Path) -> None:
    """A source item is not failed while the job still has attempts left --
    reporting it would settle the source on a conclusion that is not final."""

    source_id = uuid4()
    registry = FakeSourceRegistry()
    payload = await _sync_payload(tmp_path, source_id, "runbooks/fleet.txt")
    registry.pending["runbooks/fleet.txt"] = str(payload["blob_digest"])
    handler = _handler(
        blob_root=tmp_path,
        profile_store=_empty_profile_store(tmp_path),
        document_repository=FakeDocumentRepository(),
        qdrant_store=FakeQdrantStore(),
        source_registry=registry,
    )

    with pytest.raises(RetryableJobError):
        await handler(_ctx(payload, attempt_number=1))

    assert registry.failed == []
    assert registry.converged == []


@pytest.mark.asyncio
async def test_a_late_report_cannot_apply_content_that_has_since_changed(tmp_path: Path) -> None:
    """The registry is keyed on the fingerprint the job carried. When the file
    changed after this job was enqueued, the remembered item is waiting on a
    different fingerprint and this job's success applies nothing."""

    source_id = uuid4()
    registry = FakeSourceRegistry()
    payload = await _sync_payload(tmp_path, source_id, "runbooks/fleet.txt")
    registry.pending["runbooks/fleet.txt"] = "f" * 64
    handler = _handler(
        blob_root=tmp_path,
        profile_store=await _active_profile_store(tmp_path),
        document_repository=FakeDocumentRepository(),
        qdrant_store=FakeQdrantStore(),
        source_registry=registry,
    )

    await handler(_ctx(payload))

    assert registry.applied == []
    assert registry.converged == [], "a stale success must not settle the source"


# -- a caller-supplied source id is an assertion, and it is checked ----------


class ConflictingSourceRegistry(FakeSourceRegistry):
    """Stands in for a registry whose row for this id belongs elsewhere."""

    def __init__(self, *, owning_workspace_id: UUID, owning_space_id: UUID) -> None:
        super().__init__()
        self._owning_workspace_id = owning_workspace_id
        self._owning_space_id = owning_space_id

    async def ensure_source(self, record: SourceRecord) -> SourceRecord:
        raise SourceOwnershipConflict(
            record.id,
            requested_workspace_id=record.workspace_id,
            requested_space_id=record.space_id,
            owning_workspace_id=self._owning_workspace_id,
            owning_space_id=self._owning_space_id,
        )


@pytest.mark.asyncio
async def test_a_source_id_owned_by_another_workspace_fails_terminally(tmp_path: Path) -> None:
    """Continuing would attach this document to another tenant's source: it
    would answer their retrieval filters and be cited as their content."""

    documents = FakeDocumentRepository()
    qdrant = FakeQdrantStore()
    registry = ConflictingSourceRegistry(owning_workspace_id=uuid4(), owning_space_id=uuid4())
    handler = _handler(
        blob_root=tmp_path,
        profile_store=await _active_profile_store(tmp_path),
        document_repository=documents,
        qdrant_store=qdrant,
        source_registry=registry,
    )
    payload = await _make_payload(tmp_path)
    payload["source_id"] = str(uuid4())

    with pytest.raises(TerminalJobError, match="another workspace or knowledge space"):
        await handler(_ctx(payload))

    assert qdrant.upserted == [], "nothing may be indexed under a source that is not the caller's"
    assert documents.create_document_calls == 0, (
        "recording the failure must not create a document pointing at the disputed source"
    )
    assert registry.failed == [], (
        "the failure must not be written into another tenant's remembered items"
    )


@pytest.mark.asyncio
async def test_an_ownership_conflict_is_audited_with_identifiers_only(tmp_path: Path) -> None:
    owning_workspace = uuid4()
    audit = RecordingAudit()
    registry = ConflictingSourceRegistry(
        owning_workspace_id=owning_workspace, owning_space_id=uuid4()
    )
    handler = _handler(
        blob_root=tmp_path,
        profile_store=await _active_profile_store(tmp_path),
        document_repository=FakeDocumentRepository(),
        qdrant_store=FakeQdrantStore(),
        source_registry=registry,
        security_audit=audit,
    )
    claimed = uuid4()
    payload = await _make_payload(tmp_path)
    payload["source_id"] = str(claimed)

    with pytest.raises(TerminalJobError):
        await handler(_ctx(payload))

    [event] = [e for e in audit.events if e.get("resource_type") == "source"]
    assert event["event_type"] is AuditEventType.SECURITY_FAILURE
    # Recorded against the workspace that made the claim, not the one that
    # owns the source: the trail belongs to the tenant that acted.
    assert event["workspace_id"] == WORKSPACE_ID
    assert event["resource_id"] == claimed
    details = event["details"]
    assert isinstance(details, dict)
    assert details["boundary"] == "workspace"
    assert details["reason"] == "source_ownership_conflict"
    # Identifier-only: nothing about the source that was claimed leaks back.
    assert "owning_workspace_id" not in details
    assert not any("name" in str(key) for key in details)
