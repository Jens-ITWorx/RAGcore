"""Unit tests for the document read/retire use cases a sync client drives:
look a document up by its own (source_id, external_id) identity, list every
version, and soft-retire a document that's disappeared at the source."""

from __future__ import annotations

from uuid import UUID, uuid4

import pytest

from ragcore.application.authorization import AuthorizationService
from ragcore.application.control.api import ControlPlaneApplication
from ragcore.application.documents import (
    DocumentRecord,
    DocumentVersionRecord,
    DocumentVersionState,
)
from ragcore.domain.authorization import AuthorizationError, Principal, PrincipalType
from ragcore.domain.control import Role


class FakeDocumentRepository:
    def __init__(self) -> None:
        self.documents: dict[object, DocumentRecord] = {}
        self.versions: dict[object, list[DocumentVersionRecord]] = {}
        self.retired: list[object] = []

    def seed(self, document: DocumentRecord, *versions: DocumentVersionRecord) -> None:
        self.documents[document.id] = document
        self.versions[document.id] = list(versions)

    async def get_document(self, document_id: object) -> DocumentRecord | None:
        return self.documents.get(document_id)

    async def get_document_by_source(
        self, workspace_id: object, source_key: str, external_id: str
    ) -> DocumentRecord | None:
        return next(
            (
                document
                for document in self.documents.values()
                if document.workspace_id == workspace_id
                and document.source_key == source_key
                and document.external_id == external_id
            ),
            None,
        )

    async def list_versions(self, document_id: object) -> tuple[DocumentVersionRecord, ...]:
        return tuple(self.versions.get(document_id, ()))

    async def list_searchable_versions(
        self, document_id: object
    ) -> tuple[DocumentVersionRecord, ...]:
        document = self.documents[document_id]
        if document.source_deleted:
            return ()
        return tuple(
            version
            for version in self.versions.get(document_id, ())
            if version.state is DocumentVersionState.PUBLISHED
        )

    async def mark_source_deleted(self, document_id: object) -> None:
        self.retired.append(document_id)
        document = self.documents[document_id]
        self.documents[document_id] = DocumentRecord(
            id=document.id,
            workspace_id=document.workspace_id,
            space_id=document.space_id,
            source_key=document.source_key,
            external_id=document.external_id,
            title=document.title,
            source_deleted=True,
        )


def _principal(workspace_id: object, role: Role = Role.EDITOR) -> Principal:
    return Principal(uuid4(), workspace_id, PrincipalType.SERVICE_ACCOUNT, frozenset({role}))


def _document(workspace_id: object, *, source_deleted: bool = False) -> DocumentRecord:
    return DocumentRecord(
        id=uuid4(),
        workspace_id=workspace_id,
        space_id=uuid4(),
        source_key=str(uuid4()),
        external_id="wiki-page-1",
        title="Wiki page",
        source_deleted=source_deleted,
    )


def _version(document_id: object, state: DocumentVersionState) -> DocumentVersionRecord:
    return DocumentVersionRecord(
        id=uuid4(),
        document_id=document_id,
        source_fingerprint="a" * 64,
        content_hash="b" * 64,
        parser_version="text-v1",
        chunk_profile_version="prose-v1",
        state=state,
    )


def _service(repository: FakeDocumentRepository) -> ControlPlaneApplication:
    return ControlPlaneApplication(
        repository=None,  # type: ignore[arg-type]
        authorization=AuthorizationService(),
        document_repository=repository,  # type: ignore[arg-type]
    )


@pytest.mark.asyncio
async def test_get_document_by_source_returns_the_active_version() -> None:
    workspace_id = uuid4()
    repository = FakeDocumentRepository()
    document = _document(workspace_id)
    published = _version(document.id, DocumentVersionState.PUBLISHED)
    repository.seed(document, published)
    service = _service(repository)

    found, active = await service.get_document_by_source(
        _principal(workspace_id),
        source_id=UUID(document.source_key),
        external_id=document.external_id,
    )

    assert found == document
    assert active == published


@pytest.mark.asyncio
async def test_get_document_by_source_unknown_pair_raises_lookup_error() -> None:
    service = _service(FakeDocumentRepository())
    with pytest.raises(LookupError):
        await service.get_document_by_source(
            _principal(uuid4()), source_id=uuid4(), external_id="missing"
        )


@pytest.mark.asyncio
async def test_get_document_by_source_wrong_workspace_raises_lookup_error() -> None:
    repository = FakeDocumentRepository()
    document = _document(uuid4())
    repository.seed(document)
    service = _service(repository)

    with pytest.raises(LookupError):
        await service.get_document_by_source(
            _principal(uuid4()),
            source_id=UUID(document.source_key),
            external_id=document.external_id,
        )


@pytest.mark.asyncio
async def test_get_document_by_source_insufficient_role_raises_authorization_error() -> None:
    workspace_id = uuid4()
    repository = FakeDocumentRepository()
    document = _document(workspace_id)
    repository.seed(document)
    service = _service(repository)

    with pytest.raises(AuthorizationError):
        await service.get_document_by_source(
            _principal(workspace_id, role=Role.AUDITOR),
            source_id=UUID(document.source_key),
            external_id=document.external_id,
        )


@pytest.mark.asyncio
async def test_list_document_versions_returns_every_state() -> None:
    workspace_id = uuid4()
    repository = FakeDocumentRepository()
    document = _document(workspace_id)
    superseded = _version(document.id, DocumentVersionState.SUPERSEDED)
    published = _version(document.id, DocumentVersionState.PUBLISHED)
    repository.seed(document, superseded, published)
    service = _service(repository)

    versions = await service.list_document_versions(_principal(workspace_id), document.id)

    assert {version.id for version in versions} == {superseded.id, published.id}


@pytest.mark.asyncio
async def test_list_document_versions_wrong_workspace_raises_lookup_error() -> None:
    repository = FakeDocumentRepository()
    document = _document(uuid4())
    repository.seed(document)
    service = _service(repository)

    with pytest.raises(LookupError):
        await service.list_document_versions(_principal(uuid4()), document.id)


@pytest.mark.asyncio
async def test_retire_document_marks_source_deleted() -> None:
    workspace_id = uuid4()
    repository = FakeDocumentRepository()
    document = _document(workspace_id)
    repository.seed(document)
    service = _service(repository)

    retired = await service.retire_document(_principal(workspace_id), document.id)

    assert retired.source_deleted is True
    assert repository.retired == [document.id]


@pytest.mark.asyncio
async def test_retire_document_is_idempotent() -> None:
    workspace_id = uuid4()
    repository = FakeDocumentRepository()
    document = _document(workspace_id, source_deleted=True)
    repository.seed(document)
    service = _service(repository)

    retired = await service.retire_document(_principal(workspace_id), document.id)

    assert retired.source_deleted is True
    assert repository.retired == []


@pytest.mark.asyncio
async def test_retire_document_wrong_workspace_raises_lookup_error() -> None:
    repository = FakeDocumentRepository()
    document = _document(uuid4())
    repository.seed(document)
    service = _service(repository)

    with pytest.raises(LookupError):
        await service.retire_document(_principal(uuid4()), document.id)


@pytest.mark.asyncio
async def test_retire_document_requires_source_manage_permission() -> None:
    workspace_id = uuid4()
    repository = FakeDocumentRepository()
    document = _document(workspace_id)
    repository.seed(document)
    service = _service(repository)

    with pytest.raises(AuthorizationError):
        await service.retire_document(_principal(workspace_id, role=Role.AUDITOR), document.id)
