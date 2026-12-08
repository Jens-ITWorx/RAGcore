"""M6-07: stored application/knowledge-space names must render as text, not HTML.

`docs/ai` names have no character restriction beyond non-empty/length (see
`ragcore.domain.control.entities._require_name`), so an application or
space could legitimately be named with HTML/script content. Query Lab's
own candidate-text escaping is already tested
(`tests/web/query_lab/test_query_lab_web.py::test_malicious_candidate_text_is_escaped_not_executed`);
this proves the same guarantee for the control-plane admin screens, which
render stored names through a different code path (Jinja2Templates over
`Application`/`KnowledgeSpace` domain entities, not retrieval candidates).
"""

from __future__ import annotations

from uuid import UUID, uuid4

from fastapi.testclient import TestClient

from ragcore.api.v1.control.dependencies import get_control_application, get_principal
from ragcore.application.authorization import AuthorizationService
from ragcore.application.control.api import ControlPlaneApplication
from ragcore.domain.authorization import Principal, PrincipalType
from ragcore.domain.control import Application, DataPolicy, KnowledgeSpace, Role, Workspace
from ragcore.main import create_app

MALICIOUS_NAME = "<script>alert('xss')</script>"


class _NamesOnlyRepository:
    """Implements only what list_applications/list_spaces actually call."""

    def __init__(
        self, workspace: Workspace, application: Application, space: KnowledgeSpace
    ) -> None:
        self._workspace = workspace
        self._application = application
        self._space = space

    async def get_workspace(self, workspace_id: UUID) -> Workspace | None:
        return self._workspace if workspace_id == self._workspace.id else None

    async def list_applications(self, workspace_id: UUID) -> tuple[Application, ...]:
        return (self._application,) if workspace_id == self._workspace.id else ()

    async def list_spaces(self, workspace_id: UUID) -> tuple[KnowledgeSpace, ...]:
        return (self._space,) if workspace_id == self._workspace.id else ()


def _fixture() -> tuple[TestClient, Principal]:
    workspace = Workspace(uuid4(), "Test Workspace", "test-workspace")
    application = Application(uuid4(), workspace.id, MALICIOUS_NAME)
    space = KnowledgeSpace(
        uuid4(), workspace.id, MALICIOUS_NAME, "space-slug", data_policy=DataPolicy.LOCAL_ONLY
    )
    principal = Principal(
        id=uuid4(),
        workspace_id=workspace.id,
        principal_type=PrincipalType.HUMAN,
        roles=frozenset({Role.PLATFORM_ADMIN}),
    )
    repository = _NamesOnlyRepository(workspace, application, space)
    service = ControlPlaneApplication(repository, AuthorizationService())  # type: ignore[arg-type]

    app = create_app()
    app.dependency_overrides[get_principal] = lambda: principal
    app.dependency_overrides[get_control_application] = lambda: service
    return TestClient(app), principal


def test_malicious_application_name_is_escaped_not_executed() -> None:
    client, _ = _fixture()

    response = client.get("/admin/control/applications")

    assert response.status_code == 200
    assert "<script>alert('xss')</script>" not in response.text
    assert "&lt;script&gt;alert(&#39;xss&#39;)&lt;/script&gt;" in response.text


def test_malicious_space_name_is_escaped_not_executed() -> None:
    client, _ = _fixture()

    response = client.get("/admin/control/spaces")

    assert response.status_code == 200
    assert "<script>alert('xss')</script>" not in response.text
    assert "&lt;script&gt;alert(&#39;xss&#39;)&lt;/script&gt;" in response.text
