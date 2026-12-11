"""Global Documents, Ingestion Jobs (detail/retry) and System Health screens
render real state and enforce role gates."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from fastapi.testclient import TestClient

from ragcore.api.v1.control.dependencies import get_control_application, get_principal
from ragcore.application.documents import (
    ArtifactRecord,
    ChunkRecord,
    DocumentDetail,
    DocumentFailureCode,
    DocumentListFilter,
    DocumentListPage,
    DocumentRecord,
    DocumentStatusRecord,
    DocumentVersionRecord,
    DocumentVersionState,
)
from ragcore.application.jobs import Job, JobAttempt, JobListFilter, JobListPage, JobStatus
from ragcore.application.sources import SourceRecord
from ragcore.domain.authorization import Principal, PrincipalType
from ragcore.domain.control import KnowledgeSpace, Role
from ragcore.domain.sources import ConnectorKind
from ragcore.main import create_app
from ragcore.web.documents import get_source_registry

WORKSPACE_ID = uuid4()
SPACE_ID = uuid4()
SOURCE_ID = uuid4()
JOB_ID = uuid4()


def _principal(role: Role = Role.WORKSPACE_ADMIN) -> Principal:
    return Principal(uuid4(), WORKSPACE_ID, PrincipalType.HUMAN, frozenset({role}))


class FakeRegistry:
    def __init__(self) -> None:
        self.source = SourceRecord(
            id=SOURCE_ID,
            workspace_id=WORKSPACE_ID,
            space_id=SPACE_ID,
            name="Infra runbooks",
            kind=ConnectorKind.GIT,
        )

    async def get_sources(
        self, source_ids: tuple[UUID, ...], *, workspace_id: UUID | None = None
    ) -> dict[UUID, SourceRecord]:
        if workspace_id is not None and self.source.workspace_id != workspace_id:
            return {}
        return {SOURCE_ID: self.source} if SOURCE_ID in source_ids else {}

    async def get_source(self, source_id: UUID) -> SourceRecord | None:
        return self.source if source_id == SOURCE_ID else None

    async def get_owned_source(
        self, source_id: UUID, *, workspace_id: UUID, space_id: UUID | None = None
    ) -> SourceRecord | None:
        if source_id != SOURCE_ID or workspace_id != WORKSPACE_ID:
            return None
        if space_id is not None and space_id != SPACE_ID:
            return None
        return self.source


class FakeControl:
    def __init__(self) -> None:
        self.document = DocumentRecord(
            id=uuid4(),
            workspace_id=WORKSPACE_ID,
            space_id=SPACE_ID,
            source_key=str(SOURCE_ID),
            external_id="runbooks/backup.md",
            title="Backup runbook",
            source_id=SOURCE_ID,
        )
        self.failed_document = DocumentRecord(
            id=uuid4(),
            workspace_id=WORKSPACE_ID,
            space_id=SPACE_ID,
            source_key=str(SOURCE_ID),
            external_id="broken.pdf",
            title="Broken scan",
            source_id=SOURCE_ID,
        )
        self.version = DocumentVersionRecord(
            id=uuid4(),
            document_id=self.document.id,
            source_fingerprint="a" * 64,
            content_hash="b" * 64,
            parser_version="text-parser-1",
            chunk_profile_version="prose-v1",
            state=DocumentVersionState.PUBLISHED,
            created_at=datetime(2026, 8, 20, 9, 0, tzinfo=UTC),
            job_id=JOB_ID,
            source_revision="3fc821a9bd",
        )
        self.failed_version = DocumentVersionRecord(
            id=uuid4(),
            document_id=self.failed_document.id,
            source_fingerprint="c" * 64,
            content_hash="c" * 64,
            parser_version="none",
            chunk_profile_version="none",
            state=DocumentVersionState.FAILED,
            created_at=datetime(2026, 8, 20, 9, 5, tzinfo=UTC),
            job_id=uuid4(),
            failure_code=DocumentFailureCode.SECURITY_QUARANTINED.value,
            failure_retryable=False,
            failed_at=datetime(2026, 8, 20, 9, 6, tzinfo=UTC),
        )

    async def list_spaces(self, principal: Principal) -> tuple[KnowledgeSpace, ...]:
        return (
            KnowledgeSpace(
                id=SPACE_ID, workspace_id=WORKSPACE_ID, name="Runbooks space", slug="runbooks"
            ),
        )

    async def list_workspace_documents(self, principal: Principal, filters: DocumentListFilter):
        items = [
            DocumentStatusRecord(
                document=self.document,
                latest_state=DocumentVersionState.PUBLISHED,
                parser_version="text-parser-1",
                chunk_profile_version="prose-v1",
                updated_at=datetime(2026, 8, 20, 9, 0, tzinfo=UTC),
            ),
            DocumentStatusRecord(
                document=self.failed_document,
                latest_state=DocumentVersionState.FAILED,
                parser_version="none",
                chunk_profile_version="none",
                updated_at=datetime(2026, 8, 20, 9, 6, tzinfo=UTC),
                failure_code=DocumentFailureCode.SECURITY_QUARANTINED.value,
                failure_retryable=False,
            ),
        ]
        if filters.state == "failed":
            items = [item for item in items if item.failed]
        if filters.search:
            items = [
                item for item in items if filters.search.lower() in item.document.title.lower()
            ]
        return DocumentListPage(items=tuple(items), total=len(items), limit=filters.limit, offset=0)

    async def get_document_detail(
        self, principal: Principal, document_id: UUID, *, version_id: UUID | None = None
    ):
        if document_id == self.document.id:
            chunk = ChunkRecord(
                id=uuid4(),
                document_version_id=self.version.id,
                structure_path="doc/section[1]/p[2]",
                content_hash="d" * 64,
                chunk_profile_version="prose-v1",
                content="Run the nightly snapshot SNAP-22 before midnight.",
                token_count=9,
                metadata={
                    "role": "child",
                    "section": "Nightly snapshot",
                    "line_start": 12,
                    "line_end": 14,
                    "content_type": "text/markdown",
                    "language": "en",
                    "trust_level": "trusted_internal",
                },
            )
            return DocumentDetail(
                document=self.document,
                versions=(self.version,),
                shown_version=self.version,
                chunks=(chunk,),
                artifacts=(
                    ArtifactRecord(
                        id=uuid4(),
                        document_version_id=self.version.id,
                        kind="canonical",
                        content_hash="e" * 64,
                        storage_key="parsed/ee",
                        size_bytes=1234,
                    ),
                ),
            )
        if document_id == self.failed_document.id:
            return DocumentDetail(
                document=self.failed_document,
                versions=(self.failed_version,),
                shown_version=self.failed_version,
                chunks=(),
                artifacts=(),
            )
        raise LookupError("document not found")

    async def get_document_by_source(
        self, workspace_id: UUID, source_key: str, external_id: str
    ) -> DocumentRecord | None:
        if (
            workspace_id == WORKSPACE_ID
            and source_key == str(SOURCE_ID)
            and external_id == self.document.external_id
        ):
            return self.document
        return None


class FakeJobRepository:
    def __init__(self) -> None:
        now = datetime.now(UTC)
        self.jobs: dict[UUID, Job] = {
            JOB_ID: Job(
                id=JOB_ID,
                workspace_id=WORKSPACE_ID,
                job_key="k1",
                operation="ingest_upload",
                target_key="digest",
                profile_version="upload-v1",
                payload={
                    "original_name": "backup.md",
                    "external_id": "runbooks/backup.md",
                    "source_id": str(SOURCE_ID),
                    "workspace_id": str(WORKSPACE_ID),
                    "space_id": str(SPACE_ID),
                    "media_type": "text/markdown",
                },
                status=JobStatus.TERMINAL,
                available_at=now - timedelta(minutes=5),
                attempt_count=3,
                last_error_code="retryable_error",
                last_error_details={"failure_code": "embedding_failed"},
            )
        }
        self.requeued: list[UUID] = []
        self.scopes: list[UUID | None] = []
        self.fail_requeue_race = False

    async def list_jobs(
        self, *, workspace_id: UUID | None, filters: JobListFilter
    ) -> JobListPage:
        self.scopes.append(workspace_id)
        matching = [
            job
            for job in self.jobs.values()
            if (workspace_id is None or job.workspace_id == workspace_id)
            and (filters.status is None or job.status is filters.status)
            and (filters.operation is None or job.operation == filters.operation)
        ]
        return JobListPage(
            items=tuple(matching[filters.offset : filters.offset + filters.limit]),
            total=len(matching),
            limit=filters.limit,
            offset=filters.offset,
        )

    async def status_counts(self, *, workspace_id: UUID | None) -> dict[str, int]:
        self.scopes.append(workspace_id)
        return {"terminal": 1}

    async def get(self, job_id: UUID) -> Job | None:
        return self.jobs.get(job_id)

    async def get_owned(self, job_id: UUID, *, workspace_id: UUID | None) -> Job | None:
        self.scopes.append(workspace_id)
        job = self.jobs.get(job_id)
        if job is None or (workspace_id is not None and job.workspace_id != workspace_id):
            return None
        return job

    async def list_attempts(self, job_id: UUID) -> tuple[JobAttempt, ...]:
        started = datetime(2026, 8, 20, 9, 0, tzinfo=UTC)
        return (
            JobAttempt(
                attempt_number=1,
                worker_id="worker-1",
                status="retry_wait",
                leased_at=started,
                heartbeat_at=started,
                finished_at=started + timedelta(seconds=12),
                error_code="retryable_error",
            ),
        )

    async def requeue(
        self, job_id: UUID, *, workspace_id: UUID | None, now: datetime
    ) -> Job | None:
        self.scopes.append(workspace_id)
        if self.fail_requeue_race:
            return None
        job = self.jobs.get(job_id)
        if job is None or job.status is not JobStatus.TERMINAL:
            return None
        if workspace_id is not None and job.workspace_id != workspace_id:
            return None
        self.requeued.append(job_id)
        return job


def _client(
    principal: Principal | None = None,
    *,
    registry: object | None = None,
    document_repository: object | None = None,
) -> tuple[TestClient, FakeJobRepository, FakeControl]:
    app = create_app()
    control = FakeControl()
    jobs = FakeJobRepository()
    app.dependency_overrides[get_principal] = lambda: principal or _principal()
    app.dependency_overrides[get_control_application] = lambda: control
    app.dependency_overrides[get_source_registry] = lambda: registry or FakeRegistry()
    app.state.job_repository = jobs
    app.state.document_repository = document_repository or control
    app.state.session_factory = None  # no real DB: audit/source-name lookups must degrade quietly
    return TestClient(app), jobs, control


def test_documents_list_shows_state_source_and_filters() -> None:
    client, _, control = _client()
    response = client.get("/admin/documents")
    assert response.status_code == 200
    body = response.text
    assert "Backup runbook" in body and "Broken scan" in body
    assert "Infra runbooks" in body  # source name, not a UUID
    assert "Runbooks space" in body
    assert "Searchable" in body and "Failed" in body
    assert "security_quarantined" in body
    assert f'href="/admin/sources/{SOURCE_ID}"' in body
    assert 'data-operations-journey="source-to-search"' in body
    assert 'data-mobile-records="documents"' in body
    assert 'data-status-tone="ok"' in body and 'status-badge__icon' in body
    failed_only = client.get("/admin/documents?state=failed")
    assert "Broken scan" in failed_only.text and "Backup runbook" not in failed_only.text
    assert client.get(f"/admin/documents/{control.document.id}").status_code == 200


def test_document_pagination_preserves_the_source_and_state_filters() -> None:
    client, _, _ = _client()

    response = client.get(
        f"/admin/documents?source_id={SOURCE_ID}&state=published&limit=1"
    )

    assert response.status_code == 200
    assert (
        f"source_id={SOURCE_ID}&amp;state=published&amp;offset=1&amp;limit=1"
        in response.text
    )
    assert "Filtered to Infra runbooks" in response.text


def test_filtered_document_empty_state_does_not_suggest_initial_setup() -> None:
    client, _, _ = _client()

    response = client.get("/admin/documents?q=no-such-document")

    assert response.status_code == 200
    assert "No documents match these filters" in response.text
    assert "Clear filters" in response.text
    assert "Upload a document into a knowledge space" not in response.text


def test_document_detail_shows_chunks_provenance_versions_and_jobs() -> None:
    client, _, control = _client()
    response = client.get(f"/admin/documents/{control.document.id}")
    assert response.status_code == 200
    body = response.text
    assert "Run the nightly snapshot SNAP-22" in body
    assert "Nightly snapshot" in body and "lines 12" in body
    assert "doc/section[1]/p[2]" in body
    assert "3fc821a9bd" in body  # source revision
    assert "text/markdown" in body and "trusted_internal" in body
    assert f'href="/admin/jobs/{JOB_ID}"' in body
    assert "Infra runbooks" in body


def test_failed_document_detail_explains_failure_and_links_job() -> None:
    client, _, control = _client()
    response = client.get(f"/admin/documents/{control.failed_document.id}")
    assert response.status_code == 200
    assert 'role="alert"' in response.text
    assert "security gate quarantined" in response.text
    assert "not retryable" in response.text
    assert "failed before any chunk" in response.text


def test_unknown_document_is_404() -> None:
    client, _, _ = _client()
    response = client.get(f"/admin/documents/{uuid4()}")
    assert response.status_code == 404
    assert "Document not found" in response.text


def test_jobs_list_and_detail_show_real_fields_and_retry_for_retryable_terminal_jobs() -> None:
    client, jobs, control = _client()
    listing = client.get("/admin/jobs")
    assert listing.status_code == 200
    assert "Ingest document" in listing.text
    assert "backup.md" in listing.text
    assert "embedding_failed" in listing.text
    detail = client.get(f"/admin/jobs/{JOB_ID}")
    assert detail.status_code == 200
    assert "worker-1" in detail.text
    assert "Retry" in detail.text
    assert "12.0 s" in detail.text
    assert f'href="/admin/documents/{control.document.id}"' in detail.text
    assert 'data-operations-journey="source-to-search"' in detail.text
    retried = client.post(f"/admin/jobs/{JOB_ID}/retry", follow_redirects=False)
    assert retried.status_code == 303
    assert jobs.requeued == [JOB_ID]


def test_job_detail_never_links_a_document_from_another_workspace() -> None:
    foreign_document = DocumentRecord(
        id=uuid4(),
        workspace_id=uuid4(),
        space_id=SPACE_ID,
        source_key=str(SOURCE_ID),
        external_id="runbooks/backup.md",
        title="Foreign runbook",
        source_id=SOURCE_ID,
    )

    class ForeignDocumentRepository:
        async def get_document_by_source(
            self, workspace_id: UUID, source_key: str, external_id: str
        ) -> DocumentRecord | None:
            return foreign_document

    client, _, _ = _client(document_repository=ForeignDocumentRepository())

    response = client.get(f"/admin/jobs/{JOB_ID}")

    assert response.status_code == 200
    assert f'/admin/documents/{foreign_document.id}' not in response.text


def test_job_links_are_suppressed_when_the_target_route_is_not_authorized() -> None:
    auditor, _, control = _client(_principal(Role.AUDITOR))

    auditor_list = auditor.get("/admin/jobs")
    auditor_detail = auditor.get(f"/admin/jobs/{JOB_ID}")

    assert auditor_list.status_code == 200
    assert '<span title="Sources"' in auditor_list.text
    assert '<span title="Documents"' in auditor_list.text
    assert auditor_detail.status_code == 200
    assert f'href="/admin/sources/{SOURCE_ID}"' not in auditor_detail.text
    assert f'href="/admin/documents/{control.document.id}"' not in auditor_detail.text
    assert "Document unavailable" in auditor_detail.text

    foreign_workspace = uuid4()
    platform = Principal(
        uuid4(), foreign_workspace, PrincipalType.HUMAN, frozenset({Role.PLATFORM_ADMIN})
    )
    platform_client, _, _ = _client(platform)
    platform_detail = platform_client.get(f"/admin/jobs/{JOB_ID}")

    assert platform_detail.status_code == 200
    assert f'href="/admin/sources/{SOURCE_ID}"' not in platform_detail.text
    assert f'href="/admin/documents/{control.document.id}"' not in platform_detail.text


def test_document_links_are_suppressed_when_related_resources_are_unavailable() -> None:
    viewer, _, control = _client(_principal(Role.VIEWER))

    listing = viewer.get("/admin/documents")
    detail = viewer.get(f"/admin/documents/{control.document.id}")
    failed = viewer.get(f"/admin/documents/{control.failed_document.id}")

    assert listing.status_code == 200
    assert '<span title="Sources"' in listing.text
    assert '<span title="Processing"' in listing.text
    assert f'href="/admin/sources/{SOURCE_ID}"' not in listing.text
    assert detail.status_code == 200
    assert f'href="/admin/sources/{SOURCE_ID}"' not in detail.text
    assert f'href="/admin/jobs/{JOB_ID}"' not in detail.text
    assert "Source unavailable" in detail.text
    assert failed.status_code == 200
    assert f'href="/admin/jobs/{control.failed_version.job_id}"' not in failed.text
    assert "Job: <span" in failed.text


def test_retry_reports_a_concurrent_state_change_instead_of_claiming_success() -> None:
    client, jobs, _ = _client()
    jobs.fail_requeue_race = True

    response = client.post(f"/admin/jobs/{JOB_ID}/retry", follow_redirects=False)

    assert response.status_code == 409
    assert "changed before it could be requeued" in response.text
    assert "notice=retried" not in response.text
    assert jobs.requeued == []


def test_operational_tables_have_an_intentional_compact_mobile_contract() -> None:
    client, _, _ = _client()

    jobs = client.get("/admin/jobs")
    styles = client.get("/static/admin.css")

    assert 'data-mobile-records="jobs"' in jobs.text
    assert 'data-label="Status"' in jobs.text
    assert "[data-mobile-records]" in styles.text
    assert "content: attr(data-label)" in styles.text
    assert "min-height: 2.75rem" in styles.text


def test_auditor_sees_jobs_but_cannot_retry_and_viewer_is_forbidden() -> None:
    client, jobs, _ = _client(_principal(Role.AUDITOR))
    assert client.get("/admin/jobs").status_code == 200
    detail = client.get(f"/admin/jobs/{JOB_ID}")
    assert detail.status_code == 200
    assert 'action="/admin/jobs/' not in detail.text
    assert client.post(f"/admin/jobs/{JOB_ID}/retry").status_code == 403
    assert jobs.requeued == []
    viewer, _, _ = _client(_principal(Role.VIEWER))
    assert viewer.get("/admin/jobs").status_code == 403
    assert viewer.get("/admin/system").status_code == 403


def test_system_page_renders_runtime_facts() -> None:
    client, _, _ = _client()
    response = client.get("/admin/system")
    assert response.status_code == 200
    assert "System Health" in response.text
    assert "RAGCore version" in response.text
    assert "Ingestion queue" in response.text


def _platform_rebuild_job(jobs: FakeJobRepository) -> UUID:
    """An operator-started index rebuild that ran out of retryable attempts."""

    job_id = uuid4()
    jobs.jobs[job_id] = Job(
        id=job_id,
        workspace_id=WORKSPACE_ID,
        job_key=f"index_rebuild:{uuid4()}:{uuid4()}",
        operation="index_rebuild",
        target_key="rag_dense_hybrid_v2",
        profile_version="v2",
        payload={"embedding_profile_id": str(uuid4()), "collection_name": "rag_dense_hybrid_v2"},
        status=JobStatus.TERMINAL,
        available_at=datetime.now(UTC) - timedelta(minutes=5),
        attempt_count=3,
        last_error_code="max_attempts_exceeded",
    )
    return job_id


def test_workspace_admin_cannot_requeue_a_platform_wide_index_rebuild() -> None:
    # The rebuild job is owned by the requesting platform admin's workspace,
    # but starting it again is a platform-admin decision (M11-02).
    client, jobs, _ = _client(_principal(Role.WORKSPACE_ADMIN))
    job_id = _platform_rebuild_job(jobs)

    detail = client.get(f"/admin/jobs/{job_id}")
    assert detail.status_code == 200
    assert f'action="/admin/jobs/{job_id}/retry"' not in detail.text
    assert client.post(f"/admin/jobs/{job_id}/retry").status_code == 403
    assert jobs.requeued == []


def test_platform_admin_can_requeue_an_exhausted_index_rebuild() -> None:
    client, jobs, _ = _client(_principal(Role.PLATFORM_ADMIN))
    job_id = _platform_rebuild_job(jobs)

    retried = client.post(f"/admin/jobs/{job_id}/retry", follow_redirects=False)
    assert retried.status_code == 303
    assert jobs.requeued == [job_id]
