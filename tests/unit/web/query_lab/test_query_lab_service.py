from __future__ import annotations

from uuid import uuid4

import pytest

from ragcore.api.v1.search.service import AuthorizationInputs
from ragcore.application.authorization import AuthorizationService
from ragcore.application.retrieval.authorization import RetrievalAuthorizationService
from ragcore.domain.authorization import PermissionDenied, Principal, PrincipalType
from ragcore.domain.control import DataPolicy, KnowledgeSpace, Role, UserGrant
from ragcore.web.query_lab.executor import QueryLabExecutionRequest
from ragcore.web.query_lab.models import (
    AnswerabilityTrace,
    ContextTrace,
    EffectiveFilterTrace,
    FusionTrace,
    ParentExpansionTrace,
    QueryLabQuery,
    QueryLabTrace,
    RerankTrace,
    RevisionTrace,
)
from ragcore.web.query_lab.service import QueryLabService

WORKSPACE_ID = uuid4()
SPACE_ID = uuid4()


def _space() -> KnowledgeSpace:
    return KnowledgeSpace(
        id=SPACE_ID,
        workspace_id=WORKSPACE_ID,
        name="Docs",
        slug="docs",
        active=True,
        trust_required=False,
        data_policy=DataPolicy.LOCAL_ONLY,
        retention_days=None,
    )


def _user_grant(user_id, role: Role = Role.VIEWER) -> UserGrant:
    return UserGrant(
        id=uuid4(),
        workspace_id=WORKSPACE_ID,
        user_id=user_id,
        knowledge_space_id=SPACE_ID,
        role=role,
        active=True,
    )


class StaticInputsProvider:
    def __init__(self, spaces=(), user_grants=()) -> None:
        self._spaces = spaces
        self._user_grants = user_grants

    async def load(self, principal: Principal) -> AuthorizationInputs:
        return AuthorizationInputs(
            spaces=self._spaces, grants=(), user_grants=self._user_grants, application=None
        )


class RecordingExecutor:
    def __init__(self) -> None:
        self.requests: list[QueryLabExecutionRequest] = []

    async def execute(self, request: QueryLabExecutionRequest) -> QueryLabTrace:
        self.requests.append(request)
        return _trace(request)


def _trace(request: QueryLabExecutionRequest) -> QueryLabTrace:
    return QueryLabTrace(
        retrieval_run_id=request.retrieval_run_id,
        query=request.query.query,
        profile=request.query.profile,
        effective_filters=EffectiveFilterTrace((), (), (), (), (), (), (), (), ()),
        dense_candidates=(),
        sparse_candidates=(),
        fusion=FusionTrace(candidates=(), suppressed_count=0),
        rerank=RerankTrace(state="skipped", degradation_code=None, candidates=(), elapsed_ms=0.0),
        parent_expansion=ParentExpansionTrace(0, 0, 0),
        context=ContextTrace(token_count=0, max_context_tokens=100, block_count=0, citation_ids=()),
        answerability=AnswerabilityTrace(
            status="not_answerable",
            reasons=("insufficient_evidence",),
            evidence_count=0,
            document_diversity=0,
            source_independence=0,
            facet_coverage_ratio=0.0,
            thresholds_version="v1",
        ),
        citations=(),
        timings_ms={},
        revisions=RevisionTrace(None, None, "technical/v1", None, "v1"),
        degraded=False,
        degradation_codes=(),
    )


def _service(executor: RecordingExecutor, spaces=(), user_grants=()) -> QueryLabService:
    return QueryLabService(
        authorization=AuthorizationService(),
        retrieval_authorization=RetrievalAuthorizationService(),
        inputs=StaticInputsProvider(spaces, user_grants),
        executor=executor,
    )


def _principal(role: Role) -> Principal:
    return Principal(uuid4(), WORKSPACE_ID, PrincipalType.HUMAN, frozenset({role}))


def test_can_use_reflects_the_privilege_gate_without_side_effects() -> None:
    service = _service(RecordingExecutor())
    assert service.can_use(_principal(Role.SPACE_MANAGER)) is True
    assert service.can_use(_principal(Role.PLATFORM_ADMIN)) is True
    assert service.can_use(_principal(Role.VIEWER)) is False
    assert service.can_use(_principal(Role.EDITOR)) is False


@pytest.mark.asyncio
async def test_viewer_is_denied_query_lab_even_with_a_valid_grant() -> None:
    principal = _principal(Role.VIEWER)
    executor = RecordingExecutor()
    service = _service(executor, spaces=(_space(),), user_grants=(_user_grant(principal.id),))
    with pytest.raises(PermissionDenied):
        await service.run(principal, QueryLabQuery(query="test"))
    assert executor.requests == []


@pytest.mark.asyncio
async def test_editor_is_denied_query_lab_even_with_a_valid_grant() -> None:
    principal = _principal(Role.EDITOR)
    executor = RecordingExecutor()
    service = _service(executor, spaces=(_space(),), user_grants=(_user_grant(principal.id),))
    with pytest.raises(PermissionDenied):
        await service.run(principal, QueryLabQuery(query="test"))
    assert executor.requests == []


@pytest.mark.asyncio
async def test_space_manager_with_a_grant_can_run_and_scope_is_resolved_server_side() -> None:
    principal = _principal(Role.SPACE_MANAGER)
    executor = RecordingExecutor()
    service = _service(
        executor,
        spaces=(_space(),),
        user_grants=(_user_grant(principal.id, role=Role.SPACE_MANAGER),),
    )
    trace = await service.run(
        principal, QueryLabQuery(query="test", requested_space_ids=(SPACE_ID,))
    )
    assert trace.query == "test"
    assert executor.requests[0].scope.effective_space_ids == frozenset({SPACE_ID})


@pytest.mark.asyncio
async def test_space_manager_without_any_grant_resolves_to_no_effective_spaces() -> None:
    principal = _principal(Role.SPACE_MANAGER)
    executor = RecordingExecutor()
    service = _service(executor, spaces=(_space(),), user_grants=())
    trace = await service.run(
        principal, QueryLabQuery(query="test", requested_space_ids=(SPACE_ID,))
    )
    assert executor.requests == []
    assert trace.effective_filters.effective_space_ids == ()


@pytest.mark.asyncio
async def test_manual_unauthorized_requested_space_is_never_included() -> None:
    principal = _principal(Role.SPACE_MANAGER)
    executor = RecordingExecutor()
    service = _service(
        executor,
        spaces=(_space(),),
        user_grants=(_user_grant(principal.id, role=Role.SPACE_MANAGER),),
    )
    unauthorized_space = uuid4()
    trace = await service.run(
        principal, QueryLabQuery(query="test", requested_space_ids=(unauthorized_space,))
    )
    # The requested space was never granted, so the resolved scope is empty
    # and the executor is never invoked -- a client cannot widen access by
    # simply asking for a different space id.
    assert executor.requests == []
    assert trace.effective_filters.effective_space_ids == ()


@pytest.mark.asyncio
async def test_platform_admin_with_a_grant_can_run_query_lab() -> None:
    principal = _principal(Role.PLATFORM_ADMIN)
    executor = RecordingExecutor()
    service = _service(
        executor, spaces=(_space(),), user_grants=(_user_grant(principal.id, role=Role.VIEWER),)
    )
    trace = await service.run(
        principal, QueryLabQuery(query="test", requested_space_ids=(SPACE_ID,))
    )
    assert executor.requests[0].scope.effective_space_ids == frozenset({SPACE_ID})
    assert trace.retrieval_run_id == executor.requests[0].retrieval_run_id
