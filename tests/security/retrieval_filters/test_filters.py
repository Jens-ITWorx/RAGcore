from __future__ import annotations

import inspect
from uuid import uuid4

import pytest
from qdrant_client.http import models

from ragcore.application.retrieval.authorization import (
    AuthorizedRetrievalScope,
    RetrievalAuthorizationService,
)
from ragcore.domain.authorization import Principal, PrincipalType
from ragcore.domain.control import DataPolicy, Role, Workspace
from ragcore.infrastructure.qdrant.filters import (
    RetrievalFilterError,
    compile_retrieval_filter,
    search_points,
)
from ragcore.infrastructure.qdrant.models import CollectionKind, CollectionProfile


def _principal(workspace_id):
    return Principal(
        id=uuid4(),
        workspace_id=workspace_id,
        principal_type=PrincipalType.HUMAN,
        roles=frozenset({Role.VIEWER}),
    )


def _workspace_fixture():
    workspace = Workspace(uuid4(), "Platform", "platform")
    application = workspace.create_application(id=uuid4(), name="Client")
    public = workspace.create_knowledge_space(
        id=uuid4(), name="Public", slug="public", data_policy=DataPolicy.LOCAL_PREFERRED
    )
    trusted = workspace.create_knowledge_space(
        id=uuid4(),
        name="Trusted",
        slug="trusted",
        trust_required=True,
        data_policy=DataPolicy.LOCAL_PREFERRED,
    )
    grant_public = workspace.grant(
        id=uuid4(), application=application, knowledge_space=public, role=Role.VIEWER
    )
    grant_trusted = workspace.grant(
        id=uuid4(), application=application, knowledge_space=trusted, role=Role.VIEWER
    )
    return workspace, application, public, trusted, grant_public, grant_trusted


def test_every_nonempty_filter_contains_workspace_space_and_published_status() -> None:
    workspace, application, public, _, grant_public, _ = _workspace_fixture()
    scope = RetrievalAuthorizationService().resolve(
        principal=_principal(workspace.id),
        spaces=(public,),
        grants=(grant_public,),
        application=application,
        requested_space_ids=(public.id,),
    )
    compiled = compile_retrieval_filter(
        scope, content_types=("text/plain",), languages=("nl", "en")
    ).to_qdrant_filter()

    assert compiled is not None
    dumped = compiled.model_dump(mode="json", exclude_none=True)
    required = dumped["must"]
    assert {condition["key"] for condition in required[:2]} == {"workspace_id", "status"}
    assert any(condition.get("key") == "status" for condition in required)
    assert any(condition.get("min_should") for condition in required)
    assert "quarantined" not in str(dumped)


def test_trust_required_spaces_get_trusted_branch_without_widening_other_spaces() -> None:
    workspace, application, public, trusted, grant_public, grant_trusted = _workspace_fixture()
    scope = RetrievalAuthorizationService().resolve(
        principal=_principal(workspace.id),
        spaces=(public, trusted),
        grants=(grant_public, grant_trusted),
        application=application,
        requested_space_ids=(public.id, trusted.id),
    )
    compiled = compile_retrieval_filter(scope).to_qdrant_filter()

    assert compiled is not None
    dumped = compiled.model_dump(mode="json", exclude_none=True)
    space_filter = next(item for item in dumped["must"] if "min_should" in item)
    space_branches = space_filter["min_should"]["conditions"]
    trusted_branches = [
        branch for branch in space_branches if "trust_level" in str(branch)
    ]
    public_branches = [
        branch for branch in space_branches if "trust_level" not in str(branch)
    ]
    assert len(trusted_branches) == 1
    assert len(public_branches) == 1
    # The trusted branch must use the real stored trust_level vocabulary
    # (the API TrustLevel enum) and must not admit untrusted levels.
    assert "trusted_internal" in str(trusted_branches[0])
    assert "trusted_external" in str(trusted_branches[0])
    assert "user_uploaded" not in str(trusted_branches[0])
    assert "unverified" not in str(trusted_branches[0])


def test_raw_filter_injection_is_not_a_compiler_input() -> None:
    signature = inspect.signature(compile_retrieval_filter)
    assert "filter" not in signature.parameters
    assert "collection_name" not in inspect.signature(search_points).parameters
    scope = AuthorizedRetrievalScope(uuid4(), frozenset({uuid4()}))
    with pytest.raises(TypeError):
        compile_retrieval_filter(scope, filter=models.Filter())  # type: ignore[call-arg]


def test_inactive_space_and_forbidden_grant_produce_empty_plan() -> None:
    workspace, application, public, _, _, _ = _workspace_fixture()
    inactive = workspace.create_knowledge_space(
        id=uuid4(), name="Inactive", slug="inactive", active=False
    )
    scope = RetrievalAuthorizationService().resolve(
        principal=_principal(workspace.id),
        spaces=(inactive,),
        grants=(),
        application=application,
        requested_space_ids=(inactive.id, public.id),
    )
    plan = compile_retrieval_filter(scope)

    assert plan.is_empty
    assert plan.to_qdrant_filter() is None


@pytest.mark.asyncio
async def test_empty_effective_scope_never_calls_qdrant() -> None:
    class UnexpectedClient:
        async def query_points(self, **_: object) -> object:
            raise AssertionError("empty authorization must not query Qdrant")

    plan = compile_retrieval_filter(AuthorizedRetrievalScope(uuid4(), frozenset()))

    assert await search_points(
        UnexpectedClient(),
        profile=CollectionProfile(
            kind=CollectionKind.DENSE,
            profile="hybrid",
            version="v1",
            dimensions=2,
            model_digest="0" * 64,
        ),
        query=(0.1, 0.2),
        filter_plan=plan,
    ) == []


def test_content_and_language_filters_are_bounded_and_normalized() -> None:
    scope = AuthorizedRetrievalScope(uuid4(), frozenset({uuid4()}))
    plan = compile_retrieval_filter(
        scope, content_types=(" text/plain ",), languages=("NL",)
    )

    assert plan.content_types == ("text/plain",)
    assert plan.languages == ("nl",)
    with pytest.raises(RetrievalFilterError):
        compile_retrieval_filter(scope, content_types=("\x00",))


def test_source_document_and_trust_filters_compile_into_the_plan() -> None:
    scope = AuthorizedRetrievalScope(uuid4(), frozenset({uuid4()}))
    source_id, document_id = uuid4(), uuid4()
    compiled = compile_retrieval_filter(
        scope,
        source_ids=(source_id,),
        document_ids=(document_id,),
        trust_levels=("user_uploaded",),
    ).to_qdrant_filter()

    assert compiled is not None
    dumped = compiled.model_dump(mode="json", exclude_none=True)
    conditions = {
        condition["key"]: condition
        for condition in dumped["must"]
        if isinstance(condition, dict) and "key" in condition
    }
    assert conditions["source_id"]["match"]["any"] == [str(source_id)]
    assert conditions["document_id"]["match"]["any"] == [str(document_id)]
    assert conditions["trust_level"]["match"]["any"] == ["user_uploaded"]


def test_id_filters_reject_non_uuid_and_nil_values() -> None:
    from uuid import UUID

    scope = AuthorizedRetrievalScope(uuid4(), frozenset({uuid4()}))
    with pytest.raises(RetrievalFilterError):
        compile_retrieval_filter(scope, source_ids=("not-a-uuid",))  # type: ignore[arg-type]
    with pytest.raises(RetrievalFilterError):
        compile_retrieval_filter(scope, document_ids=(UUID(int=0),))

def test_compiled_plan_revalidates_direct_constructor_values() -> None:
    scope = AuthorizedRetrievalScope(uuid4(), frozenset({uuid4()}))

    with pytest.raises(RetrievalFilterError):
        # Direct construction must not bypass the factory's duplicate-input limit.
        from ragcore.infrastructure.qdrant.filters import CompiledRetrievalFilter

        CompiledRetrievalFilter(scope, content_types=["en"] * 257)  # type: ignore[arg-type]

@pytest.mark.asyncio
async def test_nonempty_query_uses_only_the_profile_active_alias() -> None:
    class RecordingClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        async def query_points(self, **kwargs: object) -> object:
            self.calls.append(kwargs)
            return type("Response", (), {"points": ()})()

    client = RecordingClient()
    profile = CollectionProfile(
        kind=CollectionKind.DENSE,
        profile="hybrid",
        version="v1",
        dimensions=2,
        model_digest="0" * 64,
    )
    plan = compile_retrieval_filter(AuthorizedRetrievalScope(uuid4(), frozenset({uuid4()})))

    assert await search_points(
        client, profile=profile, query=(0.1, 0.2), filter_plan=plan
    ) == []
    assert client.calls[0]["collection_name"] == profile.alias_name