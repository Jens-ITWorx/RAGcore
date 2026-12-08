"""Query Lab selector catalog never names spaces, sources or documents out of scope.

The catalog the form renders is limited to the spaces the principal could
actually search -- the same requested ∩ granted ∩ active ∩ policy-compatible
computation a run uses. Holding ``RETRIEVAL_INSPECT`` (e.g. SPACE_MANAGER) or
even every permission (PLATFORM_ADMIN) does not reveal the names of spaces,
sources or document titles the principal holds no search grant for.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import async_sessionmaker

from ragcore.api.v1.control.dependencies import get_principal
from ragcore.api.v1.search.service import AuthorizationInputs
from ragcore.application.authorization import AuthorizationService
from ragcore.application.retrieval.authorization import RetrievalAuthorizationService
from ragcore.domain.authorization import Principal, PrincipalType
from ragcore.domain.control import DataPolicy, KnowledgeSpace, Role, UserGrant
from ragcore.main import create_app
from ragcore.web.query_lab import routes
from ragcore.web.query_lab.dependencies import get_query_lab_service
from ragcore.web.query_lab.executor import QueryLabExecutionRequest
from ragcore.web.query_lab.models import QueryLabTrace
from ragcore.web.query_lab.service import QueryLabService

pytestmark = pytest.mark.security

WORKSPACE_ID = uuid4()
USER_ID = uuid4()


@dataclass(frozen=True)
class _Fixture:
    space: KnowledgeSpace
    source_name: str
    document_title: str


def _space(name: str, *, active: bool = True) -> KnowledgeSpace:
    return KnowledgeSpace(
        id=uuid4(),
        workspace_id=WORKSPACE_ID,
        name=name,
        slug=name.lower().replace(" ", "-"),
        active=active,
        data_policy=DataPolicy.LOCAL_ONLY,
    )


GRANTED = _Fixture(_space("Granted Handbook"), "Granted wiki export", "Granted onboarding guide")
UNGRANTED = _Fixture(_space("Secret Mergers"), "Secret deal room", "Secret acquisition memo")
INACTIVE = _Fixture(
    _space("Retired Archive", active=False), "Retired share", "Retired payroll ledger"
)
FIXTURES = (GRANTED, UNGRANTED, INACTIVE)


def _grant(space: KnowledgeSpace) -> UserGrant:
    return UserGrant(
        id=uuid4(),
        workspace_id=WORKSPACE_ID,
        user_id=USER_ID,
        knowledge_space_id=space.id,
        role=Role.VIEWER,
    )


class StaticInputs:
    def __init__(self, user_grants: tuple[UserGrant, ...]) -> None:
        self._user_grants = user_grants

    async def load(self, principal: Principal) -> AuthorizationInputs:
        return AuthorizationInputs(
            spaces=tuple(f.space for f in FIXTURES),
            user_grants=self._user_grants,
        )


class NeverExecutes:
    async def execute(self, request: QueryLabExecutionRequest) -> QueryLabTrace:
        raise AssertionError("the catalog must not run retrieval")


class FakeSourceRegistry:
    """Workspace store holding every fixture's source; honours ``space_id``."""

    def __init__(self, factory: object) -> None:
        self.factory = factory

    async def list_sources(self, workspace_id: UUID, filters: object) -> SimpleNamespace:
        space_id = getattr(filters, "space_id", None)
        items = tuple(
            SimpleNamespace(id=uuid4(), name=f.source_name, space_id=f.space.id)
            for f in FIXTURES
            if space_id is None or f.space.id == space_id
        )
        return SimpleNamespace(items=items, total=len(items))


class FakeDocumentRepository:
    """Workspace store holding every fixture's document; honours ``space_id``."""

    def __init__(self, factory: object) -> None:
        self.factory = factory

    async def list_documents(self, workspace_id: UUID, filters: object) -> SimpleNamespace:
        space_id = getattr(filters, "space_id", None)
        items = tuple(
            SimpleNamespace(
                document=SimpleNamespace(id=uuid4(), title=f.document_title, space_id=f.space.id)
            )
            for f in FIXTURES
            if space_id is None or f.space.id == space_id
        )
        return SimpleNamespace(items=items, total=len(items))


class FakeControlPlaneRepository:
    """Stands in for the pre-fix workspace-wide space listing."""

    def __init__(self, session: object) -> None:
        self.session = session

    async def list_spaces(self, workspace_id: UUID) -> tuple[KnowledgeSpace, ...]:
        return tuple(f.space for f in FIXTURES)


@pytest.fixture(autouse=True)
def _fake_stores(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(routes, "PostgresSourceRegistry", FakeSourceRegistry)
    monkeypatch.setattr(routes, "PostgresDocumentRepository", FakeDocumentRepository)
    monkeypatch.setattr(routes, "ControlPlaneRepository", FakeControlPlaneRepository, raising=False)


def _service(user_grants: tuple[UserGrant, ...]) -> QueryLabService:
    authorization = AuthorizationService()
    return QueryLabService(
        authorization=authorization,
        retrieval_authorization=RetrievalAuthorizationService(authorization=authorization),
        inputs=StaticInputs(user_grants),
        executor=NeverExecutes(),
    )


def _form(role: Role, user_grants: tuple[UserGrant, ...]) -> str:
    app = create_app()
    app.state.session_factory = async_sessionmaker()
    principal = Principal(USER_ID, WORKSPACE_ID, PrincipalType.HUMAN, frozenset({role}))
    service = _service(user_grants)
    app.dependency_overrides[get_principal] = lambda: principal
    app.dependency_overrides[get_query_lab_service] = lambda: service
    response = TestClient(app).get("/admin/query-lab")
    assert response.status_code == 200
    return response.text


def _assert_absent(body: str, fixture: _Fixture) -> None:
    assert fixture.space.name not in body
    assert str(fixture.space.id) not in body
    assert fixture.source_name not in body
    assert fixture.document_title not in body


def _assert_present(body: str, fixture: _Fixture) -> None:
    assert fixture.space.name in body
    assert fixture.source_name in body
    assert fixture.document_title in body


def test_space_manager_sees_only_granted_space_sources_and_documents() -> None:
    body = _form(Role.SPACE_MANAGER, (_grant(GRANTED.space), _grant(INACTIVE.space)))
    _assert_present(body, GRANTED)
    _assert_absent(body, UNGRANTED)
    # A grant on an inactive space is not searchable, so it is not listed either.
    _assert_absent(body, INACTIVE)


def test_space_manager_without_any_grant_sees_no_workspace_names() -> None:
    body = _form(Role.SPACE_MANAGER, ())
    for fixture in FIXTURES:
        _assert_absent(body, fixture)


def test_platform_admin_has_no_implicit_catalog_bypass() -> None:
    # PLATFORM_ADMIN holds every permission but, like a run, searches only
    # spaces it has a grant for; the catalog follows the same rule.
    body = _form(Role.PLATFORM_ADMIN, (_grant(GRANTED.space),))
    _assert_present(body, GRANTED)
    _assert_absent(body, UNGRANTED)
    _assert_absent(body, INACTIVE)


def test_grant_held_by_another_user_does_not_leak_names() -> None:
    foreign = UserGrant(
        id=uuid4(),
        workspace_id=WORKSPACE_ID,
        user_id=uuid4(),
        knowledge_space_id=UNGRANTED.space.id,
        role=Role.VIEWER,
    )
    body = _form(Role.SPACE_MANAGER, (_grant(GRANTED.space), foreign))
    _assert_present(body, GRANTED)
    _assert_absent(body, UNGRANTED)


async def test_searchable_spaces_is_empty_without_inspect_permission() -> None:
    service = _service((_grant(GRANTED.space),))
    viewer = Principal(USER_ID, WORKSPACE_ID, PrincipalType.HUMAN, frozenset({Role.VIEWER}))
    assert await service.searchable_spaces(viewer) == ()
