"""The filesystem-source policy, proven at the HTTP boundary.

The unit-level tests next door prove the service refuses. This one proves the
refusal survives the route: the Control Plane form is posted directly, with no
button to click and nothing hidden, against the *real*
``SourceManagementService`` and the real authorization service. Only the
persistence ports are fakes.

That distinction is the point of the test. Hiding "Add source" from a role is
courtesy; the boundary is that posting the form anyway is refused, and that no
source row is written when it is.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from ragcore.api.v1.control.dependencies import get_principal
from ragcore.application.authorization import AuthorizationService
from ragcore.application.documents import DocumentListPage
from ragcore.application.sources import (
    SourceListPage,
    SourceManagementService,
    SourceRecord,
    SourceStatus,
)
from ragcore.domain.authorization import Principal, PrincipalType
from ragcore.domain.control import KnowledgeSpace, Role
from ragcore.domain.sources import ConnectorKind
from ragcore.main import create_app
from ragcore.web.sources import get_source_management

pytestmark = pytest.mark.security

WORKSPACE_ID = uuid4()
SPACE_ID = uuid4()
FOLDER_SOURCE_ID = uuid4()
_ALLOWED = (Path("/mnt/rag-sources"),)
_INSIDE = "/mnt/rag-sources/runbooks"
_OUTSIDE = "/etc"


def _principal(role: Role) -> Principal:
    return Principal(uuid4(), WORKSPACE_ID, PrincipalType.HUMAN, frozenset({role}))


@dataclass
class FakeRegistry:
    sources: dict[UUID, SourceRecord] = field(default_factory=dict)
    writes: list[SourceRecord] = field(default_factory=list)

    async def create_source(self, record: SourceRecord) -> SourceRecord:
        self.writes.append(record)
        self.sources[record.id] = record
        return record

    async def update_source(self, record: SourceRecord) -> SourceRecord:
        self.writes.append(record)
        self.sources[record.id] = record
        return record

    async def get_owned_source(
        self, source_id: UUID, *, workspace_id: UUID, space_id: UUID | None = None
    ) -> SourceRecord | None:
        source = self.sources.get(source_id)
        if source is None or source.workspace_id != workspace_id:
            return None
        return source

    async def list_sources(self, workspace_id: UUID, filters: object) -> SourceListPage:
        items = tuple(
            source for source in self.sources.values() if source.workspace_id == workspace_id
        )
        return SourceListPage(items=items, total=len(items), limit=50, offset=0)

    async def list_sync_runs(self, source_id: UUID, *, limit: int = 20) -> tuple[object, ...]:
        return ()

    async def list_failed_items(self, source_id: UUID, *, limit: int = 20) -> tuple[object, ...]:
        return ()

    async def set_status(
        self, source_id: UUID, status: SourceStatus, *, now: datetime
    ) -> SourceRecord | None:
        source = self.sources.get(source_id)
        if source is None:
            return None
        self.sources[source_id] = replace(source, status=status)
        return self.sources[source_id]


class FakeControl:
    async def list_spaces(self, workspace_id: UUID) -> tuple[KnowledgeSpace, ...]:
        return (
            KnowledgeSpace(
                id=SPACE_ID, workspace_id=WORKSPACE_ID, name="Runbooks", slug="runbooks"
            ),
        )


class FakeDocuments:
    async def count_documents_by_source(self, source_ids: tuple[UUID, ...]) -> dict[UUID, int]:
        return {}

    async def list_documents(self, workspace_id: UUID, filters: object) -> DocumentListPage:
        return DocumentListPage(items=(), total=0, limit=25, offset=0)


def _client(role: Role) -> tuple[TestClient, FakeRegistry]:
    registry = FakeRegistry()
    registry.sources[FOLDER_SOURCE_ID] = SourceRecord(
        id=FOLDER_SOURCE_ID,
        workspace_id=WORKSPACE_ID,
        space_id=SPACE_ID,
        name="Runbooks",
        kind=ConnectorKind.FOLDER,
        config={"root": _INSIDE, "include": [], "exclude": [], "trust_level": "trusted_internal"},
    )
    service = SourceManagementService(
        registry=registry,  # type: ignore[arg-type]
        authorization=AuthorizationService(),
        control=FakeControl(),  # type: ignore[arg-type]
        documents=FakeDocuments(),  # type: ignore[arg-type]
        allowed_roots=_ALLOWED,
    )
    app = create_app()
    app.dependency_overrides[get_principal] = lambda: _principal(role)
    app.dependency_overrides[get_source_management] = lambda: service
    app.state.session_factory = None
    return TestClient(app), registry


def _form(root: str = _INSIDE) -> dict[str, str]:
    return {
        "name": "Runbooks",
        "kind": "folder",
        "space_id": str(SPACE_ID),
        "root": root,
        "include": "",
        "exclude": "",
        "trust_level": "trusted_internal",
    }


# -- creation ---------------------------------------------------------------


@pytest.mark.parametrize("role", [Role.EDITOR, Role.SPACE_MANAGER, Role.WORKSPACE_ADMIN])
def test_posting_the_create_form_is_refused_without_the_filesystem_permission(
    role: Role,
) -> None:
    client, registry = _client(role)

    response = client.post("/admin/sources", data=_form(), follow_redirects=False)

    assert response.status_code == 403
    assert registry.writes == []
    assert _INSIDE not in response.text


@pytest.mark.parametrize("role", [Role.EDITOR, Role.SPACE_MANAGER, Role.WORKSPACE_ADMIN])
def test_the_create_form_itself_is_not_served_without_the_permission(role: Role) -> None:
    client, _ = _client(role)

    assert client.get("/admin/sources/new").status_code == 403


@pytest.mark.parametrize("role", [Role.EDITOR, Role.SPACE_MANAGER, Role.WORKSPACE_ADMIN])
def test_editing_an_existing_folder_source_is_refused_too(role: Role) -> None:
    """Editing is how an approved source gets repointed at a different
    directory, so it is the same capability as creating one."""

    client, registry = _client(role)

    # 403 for a role that may read the source but not repoint it; 404 for one
    # that may not see it at all (an Editor has no SPACE_READ). Both are
    # denials that reveal nothing -- what matters is that neither writes.
    assert client.get(f"/admin/sources/{FOLDER_SOURCE_ID}/edit").status_code in (403, 404)
    posted = client.post(
        f"/admin/sources/{FOLDER_SOURCE_ID}/edit",
        data={
            "name": "Runbooks",
            "root": "/mnt/rag-sources/elsewhere",
            "trust_level": "unverified",
        },
        follow_redirects=False,
    )
    assert posted.status_code in (403, 404)
    assert registry.writes == []
    assert registry.sources[FOLDER_SOURCE_ID].config["root"] == _INSIDE


def test_the_platform_administrator_may_create_a_filesystem_source() -> None:
    client, registry = _client(Role.PLATFORM_ADMIN)

    response = client.post("/admin/sources", data=_form(), follow_redirects=False)

    assert response.status_code == 303
    assert [record.kind for record in registry.writes] == [ConnectorKind.FOLDER]
    assert str(registry.writes[0].config["root"]).replace("\\", "/") == _INSIDE


# -- role permission and path sandbox are both required ---------------------


def test_a_path_outside_the_allowed_roots_is_refused_for_the_platform_administrator() -> None:
    client, registry = _client(Role.PLATFORM_ADMIN)

    response = client.post("/admin/sources", data=_form(root=_OUTSIDE), follow_redirects=False)

    assert response.status_code == 400
    assert "outside every allowed source root" in response.text
    assert registry.writes == []


def test_a_hidden_button_is_never_the_boundary() -> None:
    """The Sources list omits the Add-source affordance for a role that may
    not use it -- and posting the form anyway is still refused. The second
    assertion is the security property; the first is only the UI telling the
    truth about it."""

    client, registry = _client(Role.WORKSPACE_ADMIN)

    listing = client.get("/admin/sources")
    assert listing.status_code == 200
    assert '/admin/sources/new"' not in listing.text

    assert client.post("/admin/sources", data=_form(), follow_redirects=False).status_code == 403
    assert registry.writes == []
