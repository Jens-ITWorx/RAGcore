"""Citation materialization and reauthorization use cases."""

from __future__ import annotations

from uuid import UUID

from ragcore.application.authorization import AuthorizationService
from ragcore.application.citations.ports import CitationRepository
from ragcore.application.retrieval.authorization import AuthorizedRetrievalScope
from ragcore.domain.authorization import Permission, Principal, ResourceNotFound
from ragcore.domain.citations import Citation


class CitationService:
    """Create immutable citations and hide unauthorized resources on read."""

    def __init__(
        self,
        repository: CitationRepository,
        *,
        authorization: AuthorizationService | None = None,
    ) -> None:
        self._repository = repository
        self._authorization = authorization or AuthorizationService()

    async def create(
        self,
        principal: Principal,
        scope: AuthorizedRetrievalScope,
        citation: Citation,
    ) -> Citation:
        self._authorize_scope(principal, scope, citation.workspace_id, citation.space_id)
        return await self._repository.create(citation)

    async def resolve(
        self,
        principal: Principal,
        scope: AuthorizedRetrievalScope,
        citation_id: UUID,
    ) -> Citation:
        self._authorization.authorize(
            principal,
            Permission.DOCUMENT_READ,
            resource_workspace_id=principal.workspace_id,
        )
        if scope.workspace_id != principal.workspace_id:
            raise ResourceNotFound("citation not found")
        citation = await self._repository.get_authorized(
            citation_id,
            workspace_id=principal.workspace_id,
            effective_space_ids=scope.effective_space_ids,
        )
        if citation is None:
            raise ResourceNotFound("citation not found")
        return citation

    def _authorize_scope(
        self,
        principal: Principal,
        scope: AuthorizedRetrievalScope,
        workspace_id: UUID,
        space_id: UUID,
    ) -> None:
        self._authorization.authorize(
            principal,
            Permission.DOCUMENT_READ,
            resource_workspace_id=workspace_id,
        )
        if (
            scope.workspace_id != principal.workspace_id
            or workspace_id != principal.workspace_id
            or space_id not in scope.effective_space_ids
        ):
            raise ResourceNotFound("citation not found")


__all__ = ["CitationService"]