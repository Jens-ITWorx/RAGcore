"""Application boundary for the versioned control-plane API."""

from __future__ import annotations

from dataclasses import replace
from typing import Protocol
from uuid import UUID, uuid4

from ragcore.application.authorization import AuthorizationService
from ragcore.application.control.spaces import KnowledgeSpaceLifecycle
from ragcore.application.documents import (
    DocumentDetail,
    DocumentListFilter,
    DocumentListPage,
    DocumentRecord,
    DocumentStatusRecord,
    DocumentVersionRecord,
)
from ragcore.application.documents.ports import DocumentRepository
from ragcore.application.indexes.space_reconcile import (
    SpaceIndexReconciler,
    SpaceReconciliationReport,
)
from ragcore.domain.authorization import Permission, Principal, ResourceNotFound
from ragcore.domain.control import (
    Application,
    DataPolicy,
    Grant,
    KnowledgeSpace,
    Policy,
    Role,
    Scope,
    ServiceAccount,
    UserGrant,
    Workspace,
)


class ControlRepository(Protocol):
    async def get_workspace(self, workspace_id: UUID) -> Workspace | None: ...

    async def create_application(self, entity: Application) -> Application: ...

    async def get_application(
        self, application_id: UUID, workspace_id: UUID
    ) -> Application | None: ...

    async def list_applications(self, workspace_id: UUID) -> tuple[Application, ...]: ...

    async def create_service_account(self, entity: ServiceAccount) -> ServiceAccount: ...

    async def get_service_account(
        self, service_account_id: UUID, workspace_id: UUID
    ) -> ServiceAccount | None: ...

    async def create_space(self, entity: KnowledgeSpace) -> KnowledgeSpace: ...

    async def list_spaces(self, workspace_id: UUID) -> tuple[KnowledgeSpace, ...]: ...

    async def update_space(self, entity: KnowledgeSpace) -> KnowledgeSpace: ...

    async def create_grant(self, entity: Grant) -> Grant: ...

    async def create_user_grant(self, entity: UserGrant) -> UserGrant: ...

    async def create_policy(self, entity: Policy) -> Policy: ...

    async def list_policies(self, workspace_id: UUID) -> tuple[Policy, ...]: ...

    async def list_grants(self, workspace_id: UUID) -> tuple[Grant, ...]: ...


class ControlPlaneApplication:
    """Use cases that authorize before calling the workspace-scoped repository."""

    def __init__(
        self,
        repository: ControlRepository,
        authorization: AuthorizationService,
        *,
        document_repository: DocumentRepository | None = None,
    ) -> None:
        self._repository = repository
        self._authorization = authorization
        self._documents = document_repository
        self._space_lifecycle = KnowledgeSpaceLifecycle()

    async def create_application(
        self,
        principal: Principal,
        *,
        slug: str,
        display_name: str,
        default_space_ids: frozenset[UUID],
        scopes: frozenset[Scope] = frozenset(),
    ) -> Application:
        self._authorization.authorize(
            principal, Permission.APPLICATION_MANAGE, resource_workspace_id=principal.workspace_id
        )
        workspace = await self._repository.get_workspace(principal.workspace_id)
        if workspace is None:
            raise LookupError("workspace not found")
        spaces = await self._repository.list_spaces(principal.workspace_id)
        if not default_space_ids.issubset({space.id for space in spaces}):
            raise ValueError("default knowledge spaces must belong to the workspace")
        entity = workspace.create_application(
            id=uuid4(),
            name=display_name,
            slug=slug,
            scopes=scopes,
            default_knowledge_space_ids=default_space_ids,
        )
        return await self._repository.create_application(entity)

    async def get_application(self, principal: Principal, application_id: UUID) -> Application:
        self._authorization.authorize(
            principal, Permission.APPLICATION_READ, resource_workspace_id=principal.workspace_id
        )
        entity = await self._repository.get_application(application_id, principal.workspace_id)
        if entity is None:
            raise LookupError("application not found")
        return entity

    async def list_applications(self, principal: Principal) -> tuple[Application, ...]:
        self._authorization.authorize(
            principal, Permission.APPLICATION_READ, resource_workspace_id=principal.workspace_id
        )
        return await self._repository.list_applications(principal.workspace_id)

    async def create_service_account(
        self,
        principal: Principal,
        *,
        application_id: UUID,
        name: str,
        scopes: frozenset[Scope],
    ) -> ServiceAccount:
        self._authorization.authorize(
            principal, Permission.CREDENTIAL_ISSUE, resource_workspace_id=principal.workspace_id
        )
        application = await self.get_application(principal, application_id)
        entity = application.create_service_account(id=uuid4(), name=name, scopes=scopes)
        return await self._repository.create_service_account(entity)

    async def create_space(
        self,
        principal: Principal,
        *,
        slug: str,
        display_name: str,
        data_policy: DataPolicy,
        retention_days: int,
    ) -> KnowledgeSpace:
        self._authorization.authorize(
            principal, Permission.SPACE_MANAGE, resource_workspace_id=principal.workspace_id
        )
        workspace = await self._repository.get_workspace(principal.workspace_id)
        if workspace is None:
            raise LookupError("workspace not found")
        entity = workspace.create_knowledge_space(
            id=uuid4(),
            name=display_name,
            slug=slug,
            data_policy=data_policy,
            retention_days=retention_days,
        )
        return await self._repository.create_space(entity)

    async def list_spaces(self, principal: Principal) -> tuple[KnowledgeSpace, ...]:
        self._authorization.authorize(
            principal, Permission.SPACE_READ, resource_workspace_id=principal.workspace_id
        )
        return await self._repository.list_spaces(principal.workspace_id)

    async def _get_space(self, principal: Principal, space_id: UUID) -> KnowledgeSpace:
        space = next(
            (
                item
                for item in await self._repository.list_spaces(principal.workspace_id)
                if item.id == space_id
            ),
            None,
        )
        if space is None:
            raise LookupError("knowledge space not found")
        return space

    async def activate_space(self, principal: Principal, space_id: UUID) -> KnowledgeSpace:
        self._authorization.authorize(
            principal, Permission.SPACE_MANAGE, resource_workspace_id=principal.workspace_id
        )
        space = await self._get_space(principal, space_id)
        return await self._repository.update_space(self._space_lifecycle.activate(space))

    async def deactivate_space(self, principal: Principal, space_id: UUID) -> KnowledgeSpace:
        self._authorization.authorize(
            principal, Permission.SPACE_MANAGE, resource_workspace_id=principal.workspace_id
        )
        space = await self._get_space(principal, space_id)
        return await self._repository.update_space(self._space_lifecycle.deactivate(space))

    async def authorize_upload_target(self, principal: Principal, space_id: UUID) -> KnowledgeSpace:
        """Authorize source management before exposing a target space to ingestion."""

        self._authorization.authorize(
            principal, Permission.SOURCE_MANAGE, resource_workspace_id=principal.workspace_id
        )
        space = next(
            (
                item
                for item in await self._repository.list_spaces(principal.workspace_id)
                if item.id == space_id and item.active
            ),
            None,
        )
        if space is None:
            raise ResourceNotFound("resource not found")
        return space

    async def create_application_grant(
        self,
        principal: Principal,
        *,
        space_id: UUID,
        application_id: UUID,
        role: Role,
    ) -> Grant:
        self._authorization.authorize(
            principal, Permission.GRANT_MANAGE, resource_workspace_id=principal.workspace_id
        )
        workspace = await self._repository.get_workspace(principal.workspace_id)
        if workspace is None:
            raise LookupError("workspace not found")
        applications = await self._repository.list_applications(principal.workspace_id)
        spaces = await self._repository.list_spaces(principal.workspace_id)
        application = next((item for item in applications if item.id == application_id), None)
        space = next((item for item in spaces if item.id == space_id), None)
        if application is None or space is None:
            raise LookupError("resource not found")
        return await self._repository.create_grant(
            workspace.grant(id=uuid4(), application=application, knowledge_space=space, role=role)
        )

    async def create_user_grant(
        self,
        principal: Principal,
        *,
        space_id: UUID,
        user_id: UUID,
        role: Role,
    ) -> UserGrant:
        self._authorization.authorize(
            principal, Permission.GRANT_MANAGE, resource_workspace_id=principal.workspace_id
        )
        workspace = await self._repository.get_workspace(principal.workspace_id)
        if workspace is None:
            raise LookupError("workspace not found")
        space = next(
            (
                item
                for item in await self._repository.list_spaces(principal.workspace_id)
                if item.id == space_id
            ),
            None,
        )
        if space is None:
            raise LookupError("resource not found")
        return await self._repository.create_user_grant(
            workspace.grant_user(id=uuid4(), user_id=user_id, knowledge_space=space, role=role)
        )

    async def create_policy(
        self,
        principal: Principal,
        *,
        operation: str,
        knowledge_space_id: UUID | None,
        required_scopes: frozenset[Scope],
    ) -> Policy:
        self._authorization.authorize(
            principal, Permission.POLICY_MANAGE, resource_workspace_id=principal.workspace_id
        )
        workspace = await self._repository.get_workspace(principal.workspace_id)
        if workspace is None:
            raise LookupError("workspace not found")
        space = None
        if knowledge_space_id is not None:
            space = next(
                (
                    item
                    for item in await self._repository.list_spaces(principal.workspace_id)
                    if item.id == knowledge_space_id
                ),
                None,
            )
            if space is None:
                raise LookupError("knowledge space not found")
        return await self._repository.create_policy(
            workspace.create_policy(
                id=uuid4(),
                operation=operation,
                knowledge_space=space,
                required_scopes=required_scopes,
            )
        )

    async def list_policies(self, principal: Principal) -> tuple[Policy, ...]:
        self._authorization.authorize(
            principal, Permission.POLICY_MANAGE, resource_workspace_id=principal.workspace_id
        )
        return await self._repository.list_policies(principal.workspace_id)

    async def list_space_grants(
        self, principal: Principal, space_id: UUID
    ) -> tuple[tuple[Grant, Application], ...]:
        """List application grants for one space, paired with the granted application.

        Reuses the same ``SPACE_READ`` authorization the space list/detail
        views already require rather than also requiring
        ``APPLICATION_READ`` -- a space manager who cannot manage
        applications directly can still see which applications are granted
        access to a space they are already authorized to view.
        """

        self._authorization.authorize(
            principal, Permission.SPACE_READ, resource_workspace_id=principal.workspace_id
        )
        grants = await self._repository.list_grants(principal.workspace_id)
        applications = {
            application.id: application
            for application in await self._repository.list_applications(principal.workspace_id)
        }
        return tuple(
            (grant, applications[grant.application_id])
            for grant in grants
            if grant.knowledge_space_id == space_id and grant.application_id in applications
        )

    async def list_space_documents(
        self, principal: Principal, space_id: UUID
    ) -> tuple[DocumentRecord, ...]:
        """List documents ingested into one space.

        Uses ``DOCUMENT_READ`` (not ``SPACE_READ``) because this exposes
        document content, a stricter permission than seeing the space
        itself exists.
        """

        self._authorization.authorize(
            principal, Permission.DOCUMENT_READ, resource_workspace_id=principal.workspace_id
        )
        await self._get_space(principal, space_id)
        if self._documents is None:
            raise RuntimeError("document repository not configured")
        return await self._documents.list_documents_by_space(space_id)

    async def list_space_documents_with_status(
        self, principal: Principal, space_id: UUID
    ) -> tuple[DocumentStatusRecord, ...]:
        """Like ``list_space_documents`` but with each document's real
        latest-version state, so screens can distinguish a searchable
        document from one that is still processing or failed."""

        self._authorization.authorize(
            principal, Permission.DOCUMENT_READ, resource_workspace_id=principal.workspace_id
        )
        await self._get_space(principal, space_id)
        if self._documents is None:
            raise RuntimeError("document repository not configured")
        return await self._documents.list_documents_by_space_with_status(space_id)

    def _require_documents(self) -> DocumentRepository:
        if self._documents is None:
            raise RuntimeError("document repository not configured")
        return self._documents

    async def get_document_by_source(
        self, principal: Principal, *, source_id: UUID, external_id: str
    ) -> tuple[DocumentRecord, DocumentVersionRecord | None]:
        """Look a document up by the sync client's own identity, not ours --
        the primitive a sync client needs to decide skip-vs-update without
        first uploading."""

        self._authorization.authorize(
            principal, Permission.DOCUMENT_READ, resource_workspace_id=principal.workspace_id
        )
        documents = self._require_documents()
        document = await documents.get_document_by_source(
            principal.workspace_id, str(source_id), external_id
        )
        if document is None:
            raise LookupError("document not found")
        active_versions = await documents.list_searchable_versions(document.id)
        return document, (active_versions[0] if active_versions else None)

    async def list_documents_by_source(
        self, principal: Principal, *, source_id: UUID, limit: int = 1000
    ) -> tuple[tuple[DocumentRecord, DocumentVersionRecord | None], ...]:
        """Every document a sync identity owns (active and retired, each with its
        searchable version if any) — the authoritative current set a sync client
        diffs its expected set against, instead of trusting its own memory."""

        self._authorization.authorize(
            principal, Permission.DOCUMENT_READ, resource_workspace_id=principal.workspace_id
        )
        documents = self._require_documents()
        records = await documents.list_documents_by_source(principal.workspace_id, source_id)
        out: list[tuple[DocumentRecord, DocumentVersionRecord | None]] = []
        for document in records[:limit]:
            active = await documents.list_searchable_versions(document.id)
            out.append((document, active[0] if active else None))
        return tuple(out)

    async def get_document(
        self, principal: Principal, document_id: UUID
    ) -> tuple[DocumentRecord, DocumentVersionRecord | None]:
        self._authorization.authorize(
            principal, Permission.DOCUMENT_READ, resource_workspace_id=principal.workspace_id
        )
        documents = self._require_documents()
        document = await documents.get_document(document_id)
        if document is None or document.workspace_id != principal.workspace_id:
            raise LookupError("document not found")
        active_versions = await documents.list_searchable_versions(document.id)
        return document, (active_versions[0] if active_versions else None)

    async def list_document_versions(
        self, principal: Principal, document_id: UUID
    ) -> tuple[DocumentVersionRecord, ...]:
        self._authorization.authorize(
            principal, Permission.DOCUMENT_READ, resource_workspace_id=principal.workspace_id
        )
        documents = self._require_documents()
        document = await documents.get_document(document_id)
        if document is None or document.workspace_id != principal.workspace_id:
            raise LookupError("document not found")
        return await documents.list_versions(document_id)

    async def list_workspace_documents(
        self, principal: Principal, filters: DocumentListFilter
    ) -> DocumentListPage:
        """Workspace-wide document listing for the global Documents screen:
        bounded, filterable (space/source/state/search), with each document's
        real latest-version state."""

        self._authorization.authorize(
            principal, Permission.DOCUMENT_READ, resource_workspace_id=principal.workspace_id
        )
        return await self._require_documents().list_documents(principal.workspace_id, filters)

    async def get_document_detail(
        self, principal: Principal, document_id: UUID, *, version_id: UUID | None = None
    ) -> DocumentDetail:
        """One document with versions, and the chunks/artifacts of the shown
        version -- what really goes to retrieval, with its provenance."""

        self._authorization.authorize(
            principal, Permission.DOCUMENT_READ, resource_workspace_id=principal.workspace_id
        )
        detail = await self._require_documents().get_document_detail(
            document_id, version_id=version_id
        )
        if detail is None or detail.document.workspace_id != principal.workspace_id:
            raise LookupError("document not found")
        return detail

    async def reconcile_space_index(
        self, principal: Principal, space_id: UUID, reconciler: SpaceIndexReconciler
    ) -> SpaceReconciliationReport:
        """Make the searchable index of ONE space match its published, non-retired
        document versions (drop points of superseded versions and retired
        documents). The natural last step of a sync client's run after it has
        uploaded new versions and retired vanished items — scoped to the space
        the principal may manage, never to the whole collection."""

        self._authorization.authorize(
            principal, Permission.SOURCE_MANAGE, resource_workspace_id=principal.workspace_id
        )
        await self._get_space(principal, space_id)
        return await reconciler.reconcile(space_id, self._require_documents())

    async def retire_document(self, principal: Principal, document_id: UUID) -> DocumentRecord:
        """Soft-retire a document (``source_deleted=True``) because the sync
        client's full, successful scan no longer sees it at the source.

        Never a hard delete -- reuses the existing
        ``DocumentRepository.mark_source_deleted``. Idempotent: retiring an
        already-retired document is a no-op, not an error, since a sync
        client may legitimately call this again after a partial failure.
        """

        self._authorization.authorize(
            principal, Permission.SOURCE_MANAGE, resource_workspace_id=principal.workspace_id
        )
        documents = self._require_documents()
        document = await documents.get_document(document_id)
        if document is None or document.workspace_id != principal.workspace_id:
            raise LookupError("document not found")
        if not document.source_deleted:
            await documents.mark_source_deleted(document_id)
        return replace(document, source_deleted=True)


__all__ = ["ControlPlaneApplication", "ControlRepository"]
