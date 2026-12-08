"""Query Lab application service: authorization, then a delegated pipeline run."""

from __future__ import annotations

from uuid import UUID, uuid4

from ragcore.api.v1.search.service import AuthorizationInputsProvider
from ragcore.application.authorization import AuthorizationService
from ragcore.application.retrieval.authorization import (
    RetrievalAuthorizationError,
    RetrievalAuthorizationService,
)
from ragcore.domain.authorization import AuthorizationError, Permission, Principal
from ragcore.domain.control import KnowledgeSpace, ProviderKind, SpaceOperation

from .executor import QueryLabExecutionRequest, QueryLabExecutor
from .models import (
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


class QueryLabService:
    """Enforce Query Lab's own privilege gate, then reuse the real search scope.

    Query Lab is deliberately *more* restricted than plain search, never an
    alternative route around it: a caller must hold both the retrieval
    permission a normal search of this kind would require *and* the
    dedicated ``RETRIEVAL_INSPECT`` permission, and the effective space
    computation is the exact same ``RetrievalAuthorizationService`` normal
    search/context requests use -- requested spaces are only ever narrowed,
    never expanded, by whatever the caller supplies.
    """

    def __init__(
        self,
        *,
        authorization: AuthorizationService,
        retrieval_authorization: RetrievalAuthorizationService,
        inputs: AuthorizationInputsProvider,
        executor: QueryLabExecutor,
    ) -> None:
        self._authorization = authorization
        self._retrieval_authorization = retrieval_authorization
        self._inputs = inputs
        self._executor = executor

    def can_use(self, principal: Principal) -> bool:
        """Cheap, side-effect-free check for gating the page itself, not just a run."""

        return self._authorization.can(
            principal, Permission.RETRIEVAL_INSPECT, resource_workspace_id=principal.workspace_id
        )

    async def searchable_spaces(self, principal: Principal) -> tuple[KnowledgeSpace, ...]:
        """Spaces a run by this principal could search; the form's catalog scope.

        Every workspace space is requested explicitly and narrowed by the same
        ``RetrievalAuthorizationService`` a run uses, so the result is granted
        ∩ active ∩ policy-compatible. No role bypasses it: a PLATFORM_ADMIN
        holds every permission yet, like its runs, sees only spaces it has a
        search grant for. A principal who may not use Query Lab or search at
        all gets nothing, so no space, source or document name is revealed.
        """

        if not self.can_use(principal):
            return ()
        inputs = await self._inputs.load(principal)
        try:
            scope = self._retrieval_authorization.resolve(
                principal=principal,
                spaces=inputs.spaces,
                grants=inputs.grants,
                user_grants=inputs.user_grants,
                application=inputs.application,
                requested_space_ids=tuple(space.id for space in inputs.spaces),
                operation=SpaceOperation.SEARCH,
                provider=ProviderKind.LOCAL,
            )
        except (AuthorizationError, RetrievalAuthorizationError):
            return ()
        return tuple(space for space in inputs.spaces if space.id in scope.effective_space_ids)

    async def run(self, principal: Principal, query: QueryLabQuery) -> QueryLabTrace:
        self._authorization.authorize(
            principal,
            Permission.RETRIEVAL_INSPECT,
            resource_workspace_id=principal.workspace_id,
        )
        inputs = await self._inputs.load(principal)
        scope = self._retrieval_authorization.resolve(
            principal=principal,
            spaces=inputs.spaces,
            grants=inputs.grants,
            user_grants=inputs.user_grants,
            application=inputs.application,
            requested_space_ids=query.requested_space_ids,
            operation=SpaceOperation.SEARCH,
            provider=ProviderKind.LOCAL,
        )
        retrieval_run_id = uuid4()
        if scope.is_empty:
            return _empty_trace(retrieval_run_id, query)
        return await self._executor.execute(
            QueryLabExecutionRequest(
                principal=principal,
                query=query,
                scope=scope,
                retrieval_run_id=retrieval_run_id,
            )
        )


def _empty_trace(retrieval_run_id: UUID, query: QueryLabQuery) -> QueryLabTrace:
    return QueryLabTrace(
        retrieval_run_id=retrieval_run_id,
        query=query.query,
        profile=query.profile,
        effective_filters=EffectiveFilterTrace(
            requested_space_ids=tuple(sorted(query.requested_space_ids, key=str)),
            effective_space_ids=(),
            denied_space_ids=tuple(sorted(query.requested_space_ids, key=str)),
            trust_required_space_ids=(),
            requested_content_types=tuple(sorted(query.filters.content_types)),
            applied_content_types=(),
            requested_languages=tuple(sorted(query.filters.languages)),
            applied_languages=(),
            # Every typed filter field is applied server-side now; nothing a
            # caller requests is silently dropped.
            unsupported_filter_fields=(),
        ),
        dense_candidates=(),
        sparse_candidates=(),
        fusion=FusionTrace(candidates=(), suppressed_count=0),
        rerank=RerankTrace(state="skipped", degradation_code=None, candidates=(), elapsed_ms=0.0),
        parent_expansion=ParentExpansionTrace(0, 0, 0),
        context=ContextTrace(token_count=0, max_context_tokens=1, block_count=0, citation_ids=()),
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
        revisions=RevisionTrace(
            embedding_profile=None,
            reranker_profile=None,
            sparse_profile="n/a",
            collection_alias=None,
            answerability_thresholds_version="v1",
        ),
        degraded=False,
        degradation_codes=(),
    )


__all__ = ["QueryLabService"]
