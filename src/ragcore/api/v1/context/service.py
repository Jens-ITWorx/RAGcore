"""Application orchestration for authorized context packages."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID, uuid4

from ragcore.api.v1.search.service import (
    AuthorizationInputs,
    AuthorizationInputsProvider,
    SearchQuery,
)
from ragcore.application.retrieval.authorization import (
    AuthorizedRetrievalScope,
    RetrievalAuthorizationService,
)
from ragcore.domain.authorization import Principal
from ragcore.domain.control import ProviderKind, Role, SpaceOperation
from ragcore.platform.telemetry import TelemetryMetrics
from ragcore.retrieval.context import (
    ContextAssembler,
    ContextCandidate,
    ContextContractError,
    ContextPackage,
)

logger = logging.getLogger(__name__)


class ContextApplicationError(RuntimeError):
    """Stable context application failure safe for HTTP mapping."""

    def __init__(self, code: str, message: str = "context operation failed") -> None:
        if not code or not code.replace("_", "").isalnum() or len(code) > 64:
            raise ValueError("context error code must be a safe identifier")
        self.code = code
        super().__init__(message)


class ContextDebugNotAllowedError(ContextApplicationError):
    def __init__(self) -> None:
        super().__init__("debug_not_allowed", "debug output is restricted")


@dataclass(frozen=True, slots=True)
class ContextQuery:
    query: SearchQuery
    max_context_tokens: int


@dataclass(frozen=True, slots=True)
class ContextExecutionRequest:
    principal: Principal
    query: ContextQuery
    scope: AuthorizedRetrievalScope
    retrieval_run_id: UUID


@dataclass(frozen=True, slots=True)
class ContextExecutionResult:
    """Candidates plus whether retrieval had to fall back from its normal
    path (e.g. an unreachable reranker or embedding provider) to produce
    them -- mirrors ``SearchExecutionResult``'s ``degraded``/
    ``degradation_codes`` so /v1/context and /v1/answers stop silently
    dropping that signal the way /v1/search already doesn't."""

    candidates: tuple[ContextCandidate, ...] = ()
    degraded: bool = False
    degradation_codes: tuple[str, ...] = ()


class ContextExecutor(Protocol):
    async def execute(self, request: ContextExecutionRequest) -> ContextExecutionResult: ...


class ContextService:
    """Authorize context retrieval and delegate only bounded context assembly."""

    def __init__(
        self,
        *,
        authorization: RetrievalAuthorizationService,
        inputs: AuthorizationInputsProvider,
        executor: ContextExecutor,
        assembler: ContextAssembler | None = None,
        metrics: TelemetryMetrics | None = None,
    ) -> None:
        self._authorization = authorization
        self._inputs = inputs
        self._executor = executor
        self._assembler = assembler or ContextAssembler()
        self._metrics = metrics if metrics is not None else TelemetryMetrics()

    async def build(self, principal: Principal, query: ContextQuery) -> ContextPackage:
        if query.query.include_debug and not principal.roles.intersection(
            {Role.PLATFORM_ADMIN, Role.WORKSPACE_ADMIN}
        ):
            raise ContextDebugNotAllowedError()
        inputs: AuthorizationInputs = await self._inputs.load(principal)
        scope = self._authorization.resolve(
            principal=principal,
            spaces=inputs.spaces,
            grants=inputs.grants,
            user_grants=inputs.user_grants,
            application=inputs.application,
            requested_space_ids=query.query.requested_space_ids,
            operation=SpaceOperation.CONTEXT,
            provider=ProviderKind.LOCAL,
        )
        retrieval_run_id = uuid4()
        if scope.is_empty:
            package = self._assembler.assemble(
                (),
                scope=scope,
                retrieval_run_id=retrieval_run_id,
                max_context_tokens=query.max_context_tokens,
                profile=query.query.profile,
            )
            self._metrics.record_answerability(result=package.answerability.value)
            return package
        try:
            result = await self._executor.execute(
                ContextExecutionRequest(
                    principal=principal,
                    query=query,
                    scope=scope,
                    retrieval_run_id=retrieval_run_id,
                )
            )
            package = self._assembler.assemble(
                result.candidates,
                scope=scope,
                retrieval_run_id=retrieval_run_id,
                max_context_tokens=query.max_context_tokens,
                profile=query.query.profile,
                degraded=result.degraded,
                degradation_reasons=result.degradation_codes,
            )
            self._metrics.record_answerability(result=package.answerability.value)
            return package
        except ContextContractError:
            raise
        except (TimeoutError, ConnectionError) as error:
            logger.error("context_executor_failed")
            raise ContextApplicationError("context_unavailable") from error
        except Exception as error:
            logger.error("context_executor_failed")
            raise ContextApplicationError("context_unavailable") from error


__all__ = [
    "AuthorizationInputs",
    "ContextApplicationError",
    "ContextDebugNotAllowedError",
    "ContextExecutionRequest",
    "ContextExecutionResult",
    "ContextExecutor",
    "ContextQuery",
    "ContextService",
]
