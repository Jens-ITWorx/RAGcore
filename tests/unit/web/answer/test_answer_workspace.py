"""M10-04: the human answer workspace adapter around the settled answer contract.

The real ``AnswerService``, ``RetrievalAuthorizationService`` and
``EffectiveSpaceResolver`` run here; only the context executor and the
generator are fakes. The workspace may only ever *narrow* a human's own
answer scope through the application they pick -- never widen it.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest

from ragcore.api.v1.answers.service import AnswerService
from ragcore.api.v1.context.service import ContextExecutionRequest, ContextExecutionResult
from ragcore.api.v1.search.service import AuthorizationInputs
from ragcore.application.authorization import AuthorizationService
from ragcore.application.retrieval.authorization import RetrievalAuthorizationService
from ragcore.domain.authorization import PermissionDenied, Principal, PrincipalType
from ragcore.domain.citations import Citation
from ragcore.domain.control import Role, Scope, Workspace
from ragcore.retrieval.context import ContextCandidate
from ragcore.web.answer.workspace import (
    AnswerOutcomeState,
    AnswerWorkspaceData,
    AnswerWorkspaceForbidden,
    AnswerWorkspaceRequest,
    AnswerWorkspaceService,
)

WORKSPACE = Workspace(uuid4(), "Answers workspace", "answers-workspace")
OTHER_WORKSPACE = Workspace(uuid4(), "Other workspace", "other-workspace")
SPACE_A = WORKSPACE.create_knowledge_space(id=uuid4(), name="Operations", slug="operations")
SPACE_B = WORKSPACE.create_knowledge_space(id=uuid4(), name="Finance", slug="finance")
EXCERPT = (
    "The quarterly maintenance window for the payment gateway runs every second Sunday "
    "from midnight to four in the morning Central European time."
)
_CITATION_ID = re.compile(r"citation_ids=([0-9a-fA-F-]{36})")


def _human(role: Role = Role.EDITOR) -> Principal:
    return Principal(uuid4(), WORKSPACE.id, PrincipalType.HUMAN, frozenset({role}))


def _app(*, scopes=(Scope.ANSWER,), active: bool = True, workspace: Workspace = WORKSPACE):
    return workspace.create_application(
        id=uuid4(), name="Support portal", scopes=scopes, active=active
    )


class Directory:
    def __init__(self, data: AnswerWorkspaceData) -> None:
        self.data = data

    async def load(self, workspace_id: UUID) -> AnswerWorkspaceData:
        return self.data


class HumanInputs:
    """The human's own inputs: spaces and *their* user grants, no application."""

    def __init__(self, user_space_ids: tuple[UUID, ...]) -> None:
        self.user_space_ids = user_space_ids

    async def load(self, principal: Principal) -> AuthorizationInputs:
        spaces = (SPACE_A, SPACE_B)
        grants = tuple(
            WORKSPACE.grant_user(
                id=uuid4(), user_id=principal.id, knowledge_space=space, role=Role.EDITOR
            )
            for space in spaces
            if space.id in self.user_space_ids
        )
        return AuthorizationInputs(spaces=spaces, grants=(), user_grants=grants, application=None)


class Executor:
    def __init__(self, *, evidence: bool = True, fail: bool = False) -> None:
        self.evidence = evidence
        self.fail = fail
        self.calls: list[ContextExecutionRequest] = []

    async def execute(self, request: ContextExecutionRequest) -> ContextExecutionResult:
        self.calls.append(request)
        if self.fail:
            raise RuntimeError("qdrant down")
        if not self.evidence:
            return ContextExecutionResult()
        space_id = sorted(request.scope.effective_space_ids, key=str)[0]
        citation = Citation.create(
            workspace_id=WORKSPACE.id,
            space_id=space_id,
            document_id=uuid4(),
            document_version_id=uuid4(),
            chunk_id=uuid4(),
            parent_chunk_id=None,
            location={"page_start": 3},
            excerpt=EXCERPT,
            source_uri=f"ragcore://source/{uuid4()}",
            acquired_at=datetime(2026, 10, 1, tzinfo=UTC),
            retrieval_run_id=request.retrieval_run_id,
            index_alias="rag_dense_hybrid_active",
            profile_version="hybrid-v1",
        )
        candidate = ContextCandidate(citation, EXCERPT, 1, 1.0)
        return ContextExecutionResult(candidates=(replace(candidate),))


class Generator:
    def __init__(self, mode: str = "grounded") -> None:
        self.mode = mode
        self.calls = 0

    async def generate(self, *, prompt: str, generation_profile: str, spaces) -> str:
        self.calls += 1
        if self.mode == "down":
            raise ConnectionError("ollama unavailable")
        match = _CITATION_ID.search(prompt)
        assert match is not None
        if self.mode == "unsupported":
            return json.dumps(
                {
                    "status": "answerable",
                    "answer": "Unicorns approve every database migration on Fridays at noon.",
                    "citations": [match.group(1)],
                }
            )
        return json.dumps(
            {
                "status": "answerable",
                "answer": (
                    "The quarterly maintenance window for the payment gateway runs every "
                    "second Sunday from midnight to four in the morning."
                ),
                "citations": [match.group(1)],
            }
        )


def _service(
    *,
    application,
    app_space_ids: tuple[UUID, ...] = (SPACE_A.id,),
    user_space_ids: tuple[UUID, ...] = (SPACE_A.id,),
    extra_applications=(),
    executor: Executor | None = None,
    generator: Generator | None = None,
) -> tuple[AnswerWorkspaceService, Executor, Generator]:
    executor = executor or Executor()
    generator = generator or Generator()
    applications = (application, *extra_applications) if application else extra_applications
    grants = tuple(
        WORKSPACE.grant(
            id=uuid4(),
            application=application,
            knowledge_space=space,
            role=Role.EDITOR,
        )
        for space in (SPACE_A, SPACE_B)
        if application is not None
        and application.workspace_id == WORKSPACE.id
        and space.id in app_space_ids
    )
    answers = AnswerService(
        authorization=RetrievalAuthorizationService(),
        inputs=HumanInputs(user_space_ids),
        context_executor=executor,
        generator=generator,
    )
    service = AnswerWorkspaceService(
        authorization=AuthorizationService(),
        directory=Directory(
            AnswerWorkspaceData(
                applications=tuple(applications), spaces=(SPACE_A, SPACE_B), grants=grants
            )
        ),
        inputs=HumanInputs(user_space_ids),
        answers=answers,
    )
    return service, executor, generator


def _request(application_id: UUID, *space_ids: UUID) -> AnswerWorkspaceRequest:
    return AnswerWorkspaceRequest(
        question="When is the payment gateway maintenance window?",
        application_id=application_id,
        space_ids=tuple(space_ids) or (SPACE_A.id,),
    )


# --- grounded path -----------------------------------------------------------


async def test_grounded_answer_returns_claims_and_versioned_citations() -> None:
    app = _app()
    service, executor, _ = _service(application=app)
    outcome = await service.ask(_human(), _request(app.id, SPACE_A.id))
    assert outcome.state is AnswerOutcomeState.ANSWERED
    assert outcome.application_name == "Support portal"
    assert outcome.searched_space_ids == (SPACE_A.id,)
    assert "maintenance window" in outcome.answer
    assert outcome.claims
    cited = {citation.id for citation in outcome.citations}
    assert all(set(claim.citation_ids) <= cited for claim in outcome.claims)
    assert outcome.citations[0].document_version_id is not None
    assert executor.calls[0].scope.effective_space_ids == frozenset({SPACE_A.id})


async def test_application_narrows_the_humans_own_scope() -> None:
    app = _app()
    service, executor, _ = _service(
        application=app, app_space_ids=(SPACE_A.id,), user_space_ids=(SPACE_A.id, SPACE_B.id)
    )
    outcome = await service.ask(_human(), _request(app.id, SPACE_A.id, SPACE_B.id))
    assert outcome.searched_space_ids == (SPACE_A.id,)
    assert set(outcome.requested_space_ids) == {SPACE_A.id, SPACE_B.id}
    assert executor.calls[0].scope.effective_space_ids == frozenset({SPACE_A.id})


async def test_application_grants_never_widen_a_humans_scope() -> None:
    app = _app()
    service, executor, generator = _service(
        application=app, app_space_ids=(SPACE_A.id, SPACE_B.id), user_space_ids=(SPACE_A.id,)
    )
    outcome = await service.ask(_human(), _request(app.id, SPACE_B.id))
    assert outcome.state is AnswerOutcomeState.RESTRICTED
    assert outcome.searched_space_ids == ()
    assert executor.calls == []
    assert generator.calls == 0


# --- forged and cross-workspace selections ---------------------------------


async def test_unknown_application_id_is_forbidden_before_retrieval() -> None:
    app = _app()
    service, executor, _ = _service(application=app)
    with pytest.raises(AnswerWorkspaceForbidden) as raised:
        await service.ask(_human(), _request(uuid4(), SPACE_A.id))
    assert raised.value.code == "application_not_available"
    assert executor.calls == []


async def test_application_from_another_workspace_is_forbidden() -> None:
    foreign = _app(workspace=OTHER_WORKSPACE)
    service, executor, _ = _service(application=None, extra_applications=(foreign,))
    with pytest.raises(AnswerWorkspaceForbidden):
        await service.ask(_human(), _request(foreign.id, SPACE_A.id))
    assert executor.calls == []


@pytest.mark.parametrize("variant", ["inactive", "no_answer_scope"])
async def test_inactive_or_unscoped_application_is_forbidden(variant: str) -> None:
    app = _app(active=False) if variant == "inactive" else _app(scopes=(Scope.SEARCH,))
    service, executor, _ = _service(application=app)
    with pytest.raises(AnswerWorkspaceForbidden):
        await service.ask(_human(), _request(app.id, SPACE_A.id))
    assert executor.calls == []


async def test_forged_space_from_another_workspace_is_never_searched() -> None:
    app = _app()
    service, executor, _ = _service(application=app)
    foreign_space = OTHER_WORKSPACE.create_knowledge_space(id=uuid4(), name="X", slug="x")
    outcome = await service.ask(_human(), _request(app.id, foreign_space.id))
    assert outcome.state is AnswerOutcomeState.RESTRICTED
    assert executor.calls == []


async def test_principal_without_answer_permission_is_denied() -> None:
    app = _app()
    service, executor, _ = _service(application=app)
    with pytest.raises(PermissionDenied):
        await service.ask(_human(Role.VIEWER), _request(app.id, SPACE_A.id))
    assert executor.calls == []


async def test_service_account_cannot_use_the_human_workspace() -> None:
    app = _app()
    service, executor, _ = _service(application=app)
    robot = Principal(
        uuid4(),
        WORKSPACE.id,
        PrincipalType.SERVICE_ACCOUNT,
        frozenset({Role.EDITOR}),
        application_id=app.id,
    )
    with pytest.raises(AnswerWorkspaceForbidden):
        await service.ask(robot, _request(app.id, SPACE_A.id))
    assert executor.calls == []


# --- abstention, withheld and unavailable -------------------------------------


async def test_no_evidence_abstains_without_calling_the_generator() -> None:
    app = _app()
    service, _, generator = _service(application=app, executor=Executor(evidence=False))
    outcome = await service.ask(_human(), _request(app.id, SPACE_A.id))
    assert outcome.state is AnswerOutcomeState.ABSTAINED
    assert outcome.answer == ""
    assert outcome.answerability.value == "not_answerable"
    assert generator.calls == 0


async def test_generation_unavailable_keeps_the_search_evidence() -> None:
    app = _app()
    service, _, _ = _service(application=app, generator=Generator("down"))
    outcome = await service.ask(_human(), _request(app.id, SPACE_A.id))
    assert outcome.state is AnswerOutcomeState.WITHHELD
    assert outcome.withheld_code == "generation_unavailable"
    assert outcome.answer == ""
    assert outcome.claims == ()
    assert outcome.citations and EXCERPT in outcome.citations[0].excerpt


async def test_unsupported_claims_are_withheld_explicitly_with_evidence() -> None:
    app = _app()
    service, _, _ = _service(application=app, generator=Generator("unsupported"))
    outcome = await service.ask(_human(), _request(app.id, SPACE_A.id))
    assert outcome.state is AnswerOutcomeState.WITHHELD
    assert outcome.withheld_code == "unsupported_claim"
    assert "Unicorns" not in outcome.answer
    assert outcome.citations


async def test_retrieval_failure_is_unavailable_without_fabricated_evidence() -> None:
    app = _app()
    service, _, generator = _service(application=app, executor=Executor(fail=True))
    outcome = await service.ask(_human(), _request(app.id, SPACE_A.id))
    assert outcome.state is AnswerOutcomeState.UNAVAILABLE
    assert outcome.withheld_code == "context_unavailable"
    assert outcome.citations == ()
    assert generator.calls == 0


# --- selector options ---------------------------------------------------------


async def test_options_list_only_usable_applications_and_the_humans_answer_spaces() -> None:
    usable = _app()
    unscoped = _app(scopes=(Scope.SEARCH,))
    inactive = _app(active=False)
    service, _, _ = _service(
        application=usable,
        extra_applications=(unscoped, inactive),
        user_space_ids=(SPACE_A.id,),
    )
    options = await service.options(_human())
    assert [app_id for app_id, _ in options.applications] == [usable.id]
    assert options.spaces == ((SPACE_A.id, "Operations"),)


async def test_can_use_requires_a_human_with_answer_permission() -> None:
    service, _, _ = _service(application=_app())
    assert service.can_use(_human(Role.EDITOR)) is True
    assert service.can_use(_human(Role.VIEWER)) is False


async def test_application_without_any_space_the_human_may_use_is_neither_offered_nor_usable() -> (
    None
):
    unrelated = _app()
    service, executor, _ = _service(
        application=unrelated, app_space_ids=(SPACE_B.id,), user_space_ids=(SPACE_A.id,)
    )
    options = await service.options(_human())
    assert options.applications == ()
    with pytest.raises(AnswerWorkspaceForbidden) as raised:
        await service.ask(_human(), _request(unrelated.id, SPACE_A.id))
    assert raised.value.code == "application_not_available"
    assert executor.calls == []


async def test_empty_selection_uses_only_the_defaults_this_human_may_use() -> None:
    app = WORKSPACE.create_application(
        id=uuid4(),
        name="Defaults portal",
        scopes=(Scope.ANSWER,),
        default_knowledge_space_ids=frozenset({SPACE_A.id, SPACE_B.id}),
    )
    service, executor, _ = _service(
        application=app, app_space_ids=(SPACE_A.id, SPACE_B.id), user_space_ids=(SPACE_A.id,)
    )
    outcome = await service.ask(
        _human(), AnswerWorkspaceRequest(question="maintenance window?", application_id=app.id)
    )
    assert outcome.used_application_defaults is True
    assert executor.calls[0].scope.effective_space_ids == frozenset({SPACE_A.id})
    assert outcome.requested_space_ids == (SPACE_A.id,)
    assert SPACE_B.id not in outcome.requested_space_ids
