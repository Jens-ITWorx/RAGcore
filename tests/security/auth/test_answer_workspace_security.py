"""M10-04 negative tests: CSRF and forged / cross-workspace selections.

A real signed session cookie drives the real ``SessionAuthenticationMiddleware``
and the real form-CSRF check; the real ``AnswerWorkspaceService`` and
``AnswerService`` resolve scope. Only the directory data, the context executor
and the generator are fakes.
"""

from __future__ import annotations

import json
import re
import secrets
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from fastapi.testclient import TestClient

from ragcore.api.v1.answers.service import AnswerService
from ragcore.api.v1.context.service import ContextExecutionRequest, ContextExecutionResult
from ragcore.api.v1.search.service import AuthorizationInputs
from ragcore.application.auth import SignedTokenCodec, encode_session
from ragcore.application.authorization import AuthorizationService
from ragcore.application.retrieval.authorization import RetrievalAuthorizationService
from ragcore.domain.auth import Session, principal_id_for_subject
from ragcore.domain.citations import Citation
from ragcore.domain.control import Role, Scope, Workspace
from ragcore.main import create_app
from ragcore.retrieval.context import ContextCandidate
from ragcore.web.answer.dependencies import get_answer_workspace_service
from ragcore.web.answer.workspace import AnswerWorkspaceData, AnswerWorkspaceService
from ragcore.web.auth.dependencies import SESSION_COOKIE_NAME

SECRET = b"1" * 32
WORKSPACE = Workspace(uuid4(), "Answers", "answers")
FOREIGN = Workspace(uuid4(), "Foreign", "foreign")
OWN_SPACE = WORKSPACE.create_knowledge_space(id=uuid4(), name="Operations", slug="operations")
UNGRANTED_SPACE = WORKSPACE.create_knowledge_space(id=uuid4(), name="Payroll", slug="payroll")
FOREIGN_SPACE = FOREIGN.create_knowledge_space(id=uuid4(), name="Foreign ops", slug="foreign-ops")
OWN_APP = WORKSPACE.create_application(
    id=uuid4(),
    name="Support portal",
    scopes=(Scope.ANSWER,),
    default_knowledge_space_ids=frozenset({OWN_SPACE.id, UNGRANTED_SPACE.id}),
)
FOREIGN_APP = FOREIGN.create_application(id=uuid4(), name="Foreign portal", scopes=(Scope.ANSWER,))
EXCERPT = "The payment gateway maintenance window is every second Sunday from midnight to four."
SUBJECT = "operator@example.test"
PRINCIPAL_ID = principal_id_for_subject(SUBJECT)
_CITATION_ID = re.compile(r"citation_ids=([0-9a-fA-F-]{36})")


class Directory:
    async def load(self, workspace_id: UUID) -> AnswerWorkspaceData:
        # Deliberately also returns a foreign-workspace application and grant:
        # the service must refuse them on its own, not rely on the query.
        return AnswerWorkspaceData(
            applications=(OWN_APP, FOREIGN_APP),
            spaces=(OWN_SPACE, UNGRANTED_SPACE),
            grants=(
                WORKSPACE.grant(
                    id=uuid4(), application=OWN_APP, knowledge_space=OWN_SPACE, role=Role.EDITOR
                ),
                WORKSPACE.grant(
                    id=uuid4(),
                    application=OWN_APP,
                    knowledge_space=UNGRANTED_SPACE,
                    role=Role.EDITOR,
                ),
            ),
        )


class Inputs:
    async def load(self, principal) -> AuthorizationInputs:
        return AuthorizationInputs(
            spaces=(OWN_SPACE, UNGRANTED_SPACE),
            user_grants=(
                WORKSPACE.grant_user(
                    id=uuid4(), user_id=principal.id, knowledge_space=OWN_SPACE, role=Role.EDITOR
                ),
            ),
        )


class Executor:
    def __init__(self) -> None:
        self.calls: list[ContextExecutionRequest] = []

    async def execute(self, request: ContextExecutionRequest) -> ContextExecutionResult:
        self.calls.append(request)
        citation = Citation.create(
            workspace_id=WORKSPACE.id,
            space_id=OWN_SPACE.id,
            document_id=uuid4(),
            document_version_id=uuid4(),
            chunk_id=uuid4(),
            parent_chunk_id=None,
            location={"page_start": 1},
            excerpt=EXCERPT,
            source_uri=f"ragcore://source/{uuid4()}",
            acquired_at=datetime(2026, 10, 1, tzinfo=UTC),
            retrieval_run_id=request.retrieval_run_id,
            index_alias="rag_dense_hybrid_active",
            profile_version="hybrid-v1",
        )
        return ContextExecutionResult(candidates=(ContextCandidate(citation, EXCERPT, 1, 1.0),))


class Generator:
    def __init__(self) -> None:
        self.calls = 0

    async def generate(self, *, prompt: str, generation_profile: str, spaces) -> str:
        self.calls += 1
        citation_id = _CITATION_ID.search(prompt).group(1)  # type: ignore[union-attr]
        return json.dumps(
            {
                "status": "answerable",
                "answer": "The payment gateway maintenance window is every second Sunday.",
                "citations": [citation_id],
            }
        )


def _session(*, roles=frozenset({Role.EDITOR}), workspace_id: UUID = WORKSPACE.id) -> Session:
    now = datetime.now(UTC)
    return Session(
        id=uuid4(),
        subject=SUBJECT,
        workspace_id=workspace_id,
        issued_at=now,
        expires_at=now + timedelta(hours=1),
        csrf_token=secrets.token_urlsafe(32),
        roles=roles,
    )


def _client(session: Session) -> tuple[TestClient, Executor, Generator]:
    executor, generator = Executor(), Generator()
    answers = AnswerService(
        authorization=RetrievalAuthorizationService(),
        inputs=Inputs(),
        context_executor=executor,
        generator=generator,
    )
    service = AnswerWorkspaceService(
        authorization=AuthorizationService(),
        directory=Directory(),
        inputs=Inputs(),
        answers=answers,
    )
    app = create_app()
    codec = SignedTokenCodec(secret=SECRET)
    app.state.auth_session_codec = codec
    app.dependency_overrides[get_answer_workspace_service] = lambda: service
    client = TestClient(app, raise_server_exceptions=False)
    client.cookies.set(SESSION_COOKIE_NAME, encode_session(session, codec=codec))
    return client, executor, generator


def _form(session: Session | None, **overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "question": "When is the payment gateway maintenance window?",
        "application_id": str(OWN_APP.id),
        "space_ids": [str(OWN_SPACE.id)],
        "csrf_token": session.csrf_token if session else "",
    }
    data.update(overrides)
    return data


# --- CSRF -------------------------------------------------------------------


def test_valid_session_and_csrf_token_returns_a_grounded_answer() -> None:
    session = _session()
    client, executor, _ = _client(session)
    response = client.post("/admin/answers", data=_form(session))
    assert response.status_code == 200, response.text[:400]
    assert "every second Sunday" in response.text
    assert executor.calls[0].principal.id == PRINCIPAL_ID


def test_missing_csrf_token_is_rejected_before_any_retrieval() -> None:
    session = _session()
    client, executor, generator = _client(session)
    data = _form(session)
    del data["csrf_token"]
    response = client.post("/admin/answers", data=data)
    assert response.status_code == 403
    assert executor.calls == [] and generator.calls == 0


def test_wrong_csrf_token_is_rejected() -> None:
    session = _session()
    client, executor, _ = _client(session)
    response = client.post("/admin/answers", data=_form(session, csrf_token="forged"))
    assert response.status_code == 403
    assert executor.calls == []


def test_csrf_token_of_another_session_is_rejected() -> None:
    session = _session()
    other = _session()
    client, executor, _ = _client(session)
    response = client.post("/admin/answers", data=_form(session, csrf_token=other.csrf_token))
    assert response.status_code == 403
    assert executor.calls == []


def test_submission_without_a_session_is_rejected() -> None:
    session = _session()
    client, executor, _ = _client(session)
    client.cookies.clear()
    response = client.post("/admin/answers", data=_form(session))
    assert response.status_code in {401, 403}
    assert executor.calls == []


def test_get_page_renders_the_sessions_csrf_token() -> None:
    session = _session()
    client, _, _ = _client(session)
    response = client.get("/admin/answers")
    assert response.status_code == 200
    assert f'name="csrf_token" value="{session.csrf_token}"' in response.text


# --- forged and cross-workspace selections -----------------------------------


def test_foreign_workspace_application_is_forbidden() -> None:
    session = _session()
    client, executor, _ = _client(session)
    response = client.post(
        "/admin/answers", data=_form(session, application_id=str(FOREIGN_APP.id))
    )
    assert response.status_code == 403
    assert executor.calls == []
    assert "Foreign portal" not in response.text


def test_forged_application_id_is_forbidden() -> None:
    session = _session()
    client, executor, _ = _client(session)
    response = client.post("/admin/answers", data=_form(session, application_id=str(uuid4())))
    assert response.status_code == 403
    assert executor.calls == []


def test_foreign_workspace_space_is_never_searched() -> None:
    session = _session()
    client, executor, generator = _client(session)
    response = client.post("/admin/answers", data=_form(session, space_ids=[str(FOREIGN_SPACE.id)]))
    assert response.status_code == 200
    assert executor.calls == [] and generator.calls == 0
    assert "Foreign ops" not in response.text
    assert "Not searched" in response.text


def test_application_granted_space_the_human_lacks_is_never_searched() -> None:
    session = _session()
    client, executor, _ = _client(session)
    response = client.post(
        "/admin/answers",
        data=_form(session, space_ids=[str(OWN_SPACE.id), str(UNGRANTED_SPACE.id)]),
    )
    assert response.status_code == 200
    assert executor.calls[0].scope.effective_space_ids == frozenset({OWN_SPACE.id})
    form_and_scope = response.text
    assert "Payroll" not in form_and_scope  # neither offered nor named as searched


def test_session_for_another_workspace_cannot_use_this_workspaces_application() -> None:
    session = _session(workspace_id=FOREIGN.id)
    client, executor, _ = _client(session)
    response = client.post("/admin/answers", data=_form(session))
    assert response.status_code == 403
    assert executor.calls == []


def test_viewer_session_cannot_ask() -> None:
    session = _session(roles=frozenset({Role.VIEWER}))
    client, executor, _ = _client(session)
    response = client.post("/admin/answers", data=_form(session))
    assert response.status_code == 403
    assert executor.calls == []


def test_empty_selection_never_searches_or_reveals_ungranted_default_spaces() -> None:
    session = _session()
    client, executor, _ = _client(session)
    data = _form(session)
    del data["space_ids"]
    response = client.post("/admin/answers", data=data)
    assert response.status_code == 200
    assert executor.calls[0].scope.effective_space_ids == frozenset({OWN_SPACE.id})
    assert "Payroll" not in response.text
    assert str(UNGRANTED_SPACE.id)[:8] not in response.text


def test_non_ascii_csrf_token_is_a_stable_403_not_a_500() -> None:
    session = _session()
    client, executor, _ = _client(session)
    response = client.post("/admin/answers", data=_form(session, csrf_token="tökén"))
    assert response.status_code == 403
    assert executor.calls == []
