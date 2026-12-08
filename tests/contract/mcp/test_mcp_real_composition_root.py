"""One real MCP smoke flow: ragcore.mcp.main's own composition root, real
Postgres and real Qdrant -- not just the fixture-backed protocol tests in
test_mcp.py (which deliberately stay on fake repositories to prove the MCP
adapter's own auth/mapping/rate-limit layer, not re-prove infrastructure
wiring). This proves the actual production dependency graph
(``build_dependencies``/``build_mcp_server``) authenticates a real bearer
credential against real Postgres and serves a real tool call end to end.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator
from uuid import uuid4

import httpx
import pytest
from mcp_fixtures import mcp_session
from qdrant_client import AsyncQdrantClient
from sqlalchemy.ext.asyncio import AsyncEngine

from ragcore.application.identity.credentials import ServiceAccountCredentialService
from ragcore.config import Settings
from ragcore.domain.control import Scope, ServiceAccount, Workspace
from ragcore.infrastructure.database import create_database_engine, create_session_factory
from ragcore.infrastructure.database.control import ControlPlaneRepository
from ragcore.infrastructure.database.identity.repository import PostgresCredentialRepository
from ragcore.mcp.main import build_dependencies
from ragcore.mcp.server import build_mcp_server
from ragcore.platform.telemetry import configure_telemetry

pytestmark = pytest.mark.integration

_TEST_PEPPER = "test-credential-pepper-that-is-long-enough-for-real"


@pytest.fixture(scope="session")
def event_loop_policy() -> asyncio.AbstractEventLoopPolicy:
    if sys.platform == "win32":
        return asyncio.WindowsSelectorEventLoopPolicy()
    return asyncio.get_event_loop_policy()


@pytest.fixture
async def db_engine() -> AsyncIterator[AsyncEngine]:
    engine = create_database_engine(Settings(env="test"))
    try:
        yield engine
    finally:
        await engine.dispose()


async def test_real_composition_root_authenticates_and_serves_a_real_tool_call(
    db_engine: AsyncEngine,
) -> None:
    session_factory = create_session_factory(db_engine)
    suffix = uuid4().hex[:8]

    async with session_factory() as session, session.begin():
        control = ControlPlaneRepository(session)
        workspace = await control.create_workspace(
            Workspace(uuid4(), "MCP Real Root", f"mcp-real-root-{suffix}")
        )
        application = await control.create_application(
            workspace.create_application(
                id=uuid4(),
                name="MCP Real Root Client",
                slug=f"mcp-real-root-client-{suffix}",
                scopes=frozenset({Scope.SEARCH, Scope.CONTEXT, Scope.ANSWER}),
            )
        )
        service_account = await control.create_service_account(
            ServiceAccount(
                id=uuid4(),
                workspace_id=workspace.id,
                application_id=application.id,
                name="MCP Real Root Service Account",
                scopes=application.scopes,
            )
        )
        credential_service = ServiceAccountCredentialService(
            PostgresCredentialRepository(session),
            _TEST_PEPPER,
            control.get_service_account_by_id,
        )
        issued = await credential_service.issue(service_account, scopes=service_account.scopes)

    # Same pepper the credential above was issued with, so
    # build_dependencies' own session-scoped credential service (which reads
    # settings.api_token_pepper) can verify it for real.
    settings = Settings(env="test", api_token_pepper=_TEST_PEPPER)
    qdrant_client = AsyncQdrantClient(
        url=settings.qdrant_url, api_key=settings.qdrant_api_key.get_secret_value(), timeout=30
    )
    http_client = httpx.AsyncClient(follow_redirects=False)
    telemetry = configure_telemetry(settings, service_name="test-mcp")

    try:
        deps = build_dependencies(
            settings,
            engine=db_engine,
            qdrant_client=qdrant_client,
            http_client=http_client,
            telemetry=telemetry,
        )
        server = build_mcp_server(deps)

        async with mcp_session(server, token=issued.token) as mcp_client_session:
            listed = await mcp_client_session.list_tools()
            result = await mcp_client_session.call_tool("rag_list_spaces", {})
    finally:
        await http_client.aclose()
        await qdrant_client.close()
        telemetry.shutdown()

    assert {tool.name for tool in listed.tools} == {
        "rag_search",
        "rag_get_context",
        "rag_answer",
        "rag_list_spaces",
        "rag_get_document",
        "rag_get_citation",
    }
    assert result.is_error is not True
