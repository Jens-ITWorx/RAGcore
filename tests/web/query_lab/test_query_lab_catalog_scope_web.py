"""Query Lab form selectors are loaded only for the spaces the operator can search."""

from __future__ import annotations

from types import SimpleNamespace
from typing import ClassVar
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import async_sessionmaker

from ragcore.api.v1.control.dependencies import get_principal
from ragcore.api.v1.search.service import AuthorizationInputs
from ragcore.application.authorization import AuthorizationService
from ragcore.application.retrieval.authorization import RetrievalAuthorizationService
from ragcore.domain.authorization import Principal, PrincipalType
from ragcore.domain.control import KnowledgeSpace, Role, UserGrant
from ragcore.main import create_app
from ragcore.web.query_lab import routes
from ragcore.web.query_lab.dependencies import get_query_lab_service
from ragcore.web.query_lab.executor import QueryLabExecutionRequest
from ragcore.web.query_lab.models import QueryLabTrace
from ragcore.web.query_lab.service import QueryLabService

WORKSPACE_ID = uuid4()
USER_ID = uuid4()
OPS = KnowledgeSpace(uuid4(), WORKSPACE_ID, "Ops Runbooks", "ops-runbooks")
HR = KnowledgeSpace(uuid4(), WORKSPACE_ID, "HR Casefiles", "hr-casefiles")
SOURCES = {OPS.id: "Ops wiki", HR.id: "HR casefile share"}
DOCUMENTS = {OPS.id: "Gateway failover runbook", HR.id: "Disciplinary hearing notes"}


class StaticInputs:
    async def load(self, principal: Principal) -> AuthorizationInputs:
        grant = UserGrant(uuid4(), WORKSPACE_ID, USER_ID, OPS.id, Role.VIEWER)
        return AuthorizationInputs(spaces=(OPS, HR), user_grants=(grant,))


class NeverExecutes:
    async def execute(self, request: QueryLabExecutionRequest) -> QueryLabTrace:
        raise AssertionError("not exercised")


class FakeSourceRegistry:
    calls: ClassVar[list[UUID | None]] = []

    def __init__(self, factory: object) -> None:
        self.factory = factory

    async def list_sources(self, workspace_id: UUID, filters: object) -> SimpleNamespace:
        space_id = getattr(filters, "space_id", None)
        FakeSourceRegistry.calls.append(space_id)
        items = tuple(
            SimpleNamespace(id=uuid4(), name=name, space_id=sid)
            for sid, name in SOURCES.items()
            if space_id in (None, sid)
        )
        return SimpleNamespace(items=items, total=len(items))


class FakeDocumentRepository:
    def __init__(self, factory: object) -> None:
        self.factory = factory

    async def list_documents(self, workspace_id: UUID, filters: object) -> SimpleNamespace:
        space_id = getattr(filters, "space_id", None)
        items = tuple(
            SimpleNamespace(document=SimpleNamespace(id=uuid4(), title=title, space_id=sid))
            for sid, title in DOCUMENTS.items()
            if space_id in (None, sid)
        )
        return SimpleNamespace(items=items, total=len(items))


class FailingDocumentRepository(FakeDocumentRepository):
    async def list_documents(self, workspace_id: UUID, filters: object) -> SimpleNamespace:
        raise OperationalError("select", {}, RuntimeError("database away"))


class FakeControlPlaneRepository:
    def __init__(self, session: object) -> None:
        self.session = session

    async def list_spaces(self, workspace_id: UUID) -> tuple[KnowledgeSpace, ...]:
        return (OPS, HR)


@pytest.fixture(autouse=True)
def _fake_stores(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeSourceRegistry.calls = []
    monkeypatch.setattr(routes, "PostgresSourceRegistry", FakeSourceRegistry)
    monkeypatch.setattr(routes, "PostgresDocumentRepository", FakeDocumentRepository)
    monkeypatch.setattr(routes, "ControlPlaneRepository", FakeControlPlaneRepository, raising=False)


def _client() -> TestClient:
    app = create_app()
    app.state.session_factory = async_sessionmaker()
    principal = Principal(
        USER_ID, WORKSPACE_ID, PrincipalType.HUMAN, frozenset({Role.SPACE_MANAGER})
    )
    authorization = AuthorizationService()
    service = QueryLabService(
        authorization=authorization,
        retrieval_authorization=RetrievalAuthorizationService(authorization=authorization),
        inputs=StaticInputs(),
        executor=NeverExecutes(),
    )
    app.dependency_overrides[get_principal] = lambda: principal
    app.dependency_overrides[get_query_lab_service] = lambda: service
    return TestClient(app)


def test_form_lists_granted_space_with_its_sources_and_documents_only() -> None:
    body = _client().get("/admin/query-lab").text
    assert f'value="{OPS.id}"' in body
    assert "Ops Runbooks" in body
    assert "Ops wiki" in body
    assert "Gateway failover runbook" in body
    assert "HR Casefiles" not in body
    assert str(HR.id) not in body
    assert "HR casefile share" not in body
    assert "Disciplinary hearing notes" not in body
    assert "Selector lists could not be loaded" not in body
    # Stores are queried per searchable space, never workspace-wide.
    assert FakeSourceRegistry.calls == [OPS.id]


def test_store_failure_keeps_the_degraded_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(routes, "PostgresDocumentRepository", FailingDocumentRepository)
    body = _client().get("/admin/query-lab").text
    assert "Selector lists could not be loaded" in body
    assert 'name="requested_space_ids"' in body
    assert "HR Casefiles" not in body
    assert "Disciplinary hearing notes" not in body
