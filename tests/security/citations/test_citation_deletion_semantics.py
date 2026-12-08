"""M6-07: document the intentional citation-immutability boundary.

`docs/05_RETRIEVAL/CITATIONS.md` is explicit: a citation is immutable, and
resolving one "re-authorizes and returns only content the caller may
currently read" -- scoped to workspace/space membership. It does not say
document/version lifecycle state revokes a citation, and
`test_citations.py::test_citation_survives_document_supersession_and_creation_is_idempotent`
already proves supersession doesn't either. `CitationService.resolve()`
and `PostgresCitationRepository.get_authorized()` both confirm this by
construction: neither joins against `documents`/`document_versions` at
all, only `citations.workspace_id`/`citations.space_id`.

This test locks that boundary in explicitly for M6-07 (rather than leaving
it merely implied by what other tests happen not to check), and proves the
control that *does* apply -- deactivating the knowledge space the citation
belongs to -- correctly revokes access, since `effective_space_ids` is
recomputed fresh on every request from the space's current active state.
"""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest

from ragcore.application.citations import CitationService
from ragcore.application.retrieval.authorization import AuthorizedRetrievalScope
from ragcore.domain.authorization import Principal, PrincipalType, ResourceNotFound
from ragcore.domain.citations import Citation
from ragcore.domain.control import Role


class InMemoryCitationRepository:
    """Mirrors PostgresCitationRepository.get_authorized exactly: workspace
    and space membership only, no join against document/version state."""

    def __init__(self) -> None:
        self.rows: dict[object, Citation] = {}

    async def create(self, value: Citation) -> Citation:
        self.rows.setdefault(value.id, value)
        return self.rows[value.id]

    async def get_authorized(
        self, citation_id: UUID, *, workspace_id: UUID, effective_space_ids: frozenset[UUID]
    ) -> Citation | None:
        value = self.rows.get(citation_id)
        if (
            value is None
            or value.workspace_id != workspace_id
            or value.space_id not in effective_space_ids
        ):
            return None
        return value


def _citation(*, workspace_id: UUID, space_id: UUID, document_id: UUID) -> Citation:
    return Citation.create(
        workspace_id=workspace_id,
        space_id=space_id,
        document_id=document_id,
        document_version_id=uuid4(),
        chunk_id=uuid4(),
        parent_chunk_id=None,
        location={"page": 1},
        excerpt="A cited excerpt from a document that will later be deleted.",
        source_uri="https://example.test/doc.md",
        acquired_at=datetime(2026, 8, 1, 12, 0, tzinfo=UTC),
        retrieval_run_id=uuid4(),
        index_alias="rag_dense_hybrid_active",
        profile_version="hybrid-v1",
    )


def _principal(workspace_id: UUID) -> Principal:
    return Principal(
        id=uuid4(), workspace_id=workspace_id, principal_type=PrincipalType.HUMAN,
        roles=frozenset({Role.VIEWER}),
    )


@pytest.mark.security
@pytest.mark.asyncio
async def test_citation_to_a_deleted_document_remains_resolvable_by_deliberate_design() -> None:
    """Intentional (see docs/05_RETRIEVAL/CITATIONS.md): a citation is an
    immutable historical record, re-authorized by workspace/space on every
    read -- not revoked because the source document was later deleted."""

    workspace_id, space_id, document_id = uuid4(), uuid4(), uuid4()
    repository = InMemoryCitationRepository()
    service = CitationService(repository)
    scope = AuthorizedRetrievalScope(workspace_id, frozenset({space_id}))
    created = await service.create(
        _principal(workspace_id), scope, _citation(
            workspace_id=workspace_id, space_id=space_id, document_id=document_id
        )
    )

    # The document is now deleted; the repository has no notion of that at
    # all (it never stored a document/version reference to check), which is
    # exactly the point -- the citation's own excerpt is self-contained.
    resolved = await service.resolve(_principal(workspace_id), scope, created.id)

    assert resolved.id == created.id
    assert resolved.excerpt == created.excerpt


@pytest.mark.security
@pytest.mark.asyncio
async def test_citation_becomes_unresolvable_once_its_space_is_no_longer_in_scope() -> None:
    """The control that DOES apply: effective_space_ids is recomputed fresh
    per request from the space's current grant/active state, so deactivating
    or revoking access to a space immediately revokes its citations too."""

    workspace_id, space_id, document_id = uuid4(), uuid4(), uuid4()
    repository = InMemoryCitationRepository()
    service = CitationService(repository)
    scope_with_access = AuthorizedRetrievalScope(workspace_id, frozenset({space_id}))
    created = await service.create(
        _principal(workspace_id), scope_with_access, _citation(
            workspace_id=workspace_id, space_id=space_id, document_id=document_id
        )
    )

    # A later request where the space is no longer in the caller's
    # effective scope (deactivated, or the grant was revoked).
    scope_without_access = AuthorizedRetrievalScope(workspace_id, frozenset())

    with pytest.raises(ResourceNotFound):
        await service.resolve(_principal(workspace_id), scope_without_access, created.id)
