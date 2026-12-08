"""Application orchestration for authorized search results."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID, uuid4

from ragcore.application.retrieval.authorization import (
    AuthorizedRetrievalScope,
    RetrievalAuthorizationService,
)
from ragcore.domain.authorization import Principal
from ragcore.domain.citations import Citation
from ragcore.domain.control import (
    Application,
    Grant,
    KnowledgeSpace,
    ProviderKind,
    Role,
    SpaceOperation,
    UserGrant,
)
from ragcore.retrieval.ranking import FusedCandidate

_SAFE_CODE = re.compile(r"^[a-z0-9][a-z0-9_]{0,63}$")
_SAFE_PROFILE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_MAX_FILTER_VALUES = 50


class SearchApplicationError(RuntimeError):
    """Stable application error safe for mapping at the HTTP boundary."""

    def __init__(self, code: str, message: str = "search operation failed") -> None:
        if not _SAFE_CODE.fullmatch(code):
            raise ValueError("search error code must be a safe identifier")
        self.code = code
        super().__init__(message)


class SearchDebugNotAllowedError(SearchApplicationError):
    """Raised when a caller requests restricted diagnostics."""

    def __init__(self) -> None:
        super().__init__("debug_not_allowed", "debug output is restricted")


class SearchUnavailableError(SearchApplicationError):
    """Raised when the configured retrieval executor is unavailable."""

    def __init__(self) -> None:
        super().__init__("search_unavailable", "search is temporarily unavailable")


class SearchContractError(SearchApplicationError):
    """Raised when a retrieval executor returns unsafe or inconsistent data."""

    def __init__(self, code: str = "search_contract_violation") -> None:
        super().__init__(code, "search executor returned an invalid result")


@dataclass(frozen=True, slots=True)
class SearchFilterData:
    content_types: tuple[str, ...] = ()
    languages: tuple[str, ...] = ()
    source_ids: tuple[UUID, ...] = ()
    document_ids: tuple[UUID, ...] = ()
    trust_levels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name, values in (
            ("content_types", self.content_types),
            ("languages", self.languages),
            ("source_ids", self.source_ids),
            ("document_ids", self.document_ids),
            ("trust_levels", self.trust_levels),
        ):
            if len(values) > _MAX_FILTER_VALUES or len(set(values)) != len(values):
                raise ValueError(f"{name} exceeds its uniqueness or cardinality bound")


@dataclass(frozen=True, slots=True)
class SearchQuery:
    query: str
    requested_space_ids: tuple[UUID, ...] = ()
    profile: str = "hybrid-v1"
    max_results: int = 10
    filters: SearchFilterData = SearchFilterData()
    include_debug: bool = False

    def __post_init__(self) -> None:
        if not self.query.strip() or len(self.query) > 8000:
            raise ValueError("query is outside the bounded range")
        if len(self.requested_space_ids) > _MAX_FILTER_VALUES:
            raise ValueError("requested spaces exceed the value limit")
        if len(set(self.requested_space_ids)) != len(self.requested_space_ids):
            raise ValueError("requested spaces must be unique")
        if not _SAFE_PROFILE.fullmatch(self.profile):
            raise ValueError("profile must be a safe identifier")
        if type(self.max_results) is not int or not 1 <= self.max_results <= 50:
            raise ValueError("max_results is outside the bounded range")


@dataclass(frozen=True, slots=True)
class AuthorizationInputs:
    spaces: tuple[KnowledgeSpace, ...]
    grants: tuple[Grant, ...] = ()
    user_grants: tuple[UserGrant, ...] = ()
    application: Application | None = None


class AuthorizationInputsProvider(Protocol):
    async def load(self, principal: Principal) -> AuthorizationInputs: ...


@dataclass(frozen=True, slots=True)
class SearchHit:
    fused: FusedCandidate
    text: str
    title: str
    citation: Citation
    dense_score: float | None = None
    sparse_score: float | None = None
    rerank_score: float | None = None


@dataclass(frozen=True, slots=True)
class SearchExecutionRequest:
    principal: Principal
    query: SearchQuery
    scope: AuthorizedRetrievalScope
    retrieval_run_id: UUID


@dataclass(frozen=True, slots=True)
class SearchExecutionResult:
    hits: tuple[SearchHit, ...] = ()
    degraded: bool = False
    degradation_codes: tuple[str, ...] = ()
    timings_ms: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        timings = dict(self.timings_ms or {})
        if len(self.hits) > 50:
            raise ValueError("search executor returned too many hits")
        if len(self.degradation_codes) > 16 or len(set(self.degradation_codes)) != len(
            self.degradation_codes
        ):
            raise ValueError("degradation codes exceed their bound")
        if any(not _SAFE_CODE.fullmatch(code) for code in self.degradation_codes):
            raise ValueError("degradation codes must be safe identifiers")
        if any(
            not isinstance(name, str)
            or not name
            or not _SAFE_CODE.fullmatch(name)
            or not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0
            for name, value in timings.items()
        ):
            raise ValueError("timings must be bounded non-negative numbers")
        object.__setattr__(self, "timings_ms", timings)


class SearchExecutor(Protocol):
    async def execute(self, request: SearchExecutionRequest) -> SearchExecutionResult: ...


@dataclass(frozen=True, slots=True)
class SearchResponseData:
    retrieval_run_id: UUID
    effective_space_ids: tuple[UUID, ...]
    hits: tuple[SearchHit, ...]
    degraded: bool
    degradation_codes: tuple[str, ...]
    timings_ms: Mapping[str, float]


class SearchService:
    """Authorize, execute and validate one bounded search request."""

    def __init__(
        self,
        *,
        authorization: RetrievalAuthorizationService,
        inputs: AuthorizationInputsProvider,
        executor: SearchExecutor,
    ) -> None:
        self._authorization = authorization
        self._inputs = inputs
        self._executor = executor

    async def search(self, principal: Principal, query: SearchQuery) -> SearchResponseData:
        if query.include_debug and not principal.roles.intersection(
            {Role.PLATFORM_ADMIN, Role.WORKSPACE_ADMIN}
        ):
            raise SearchDebugNotAllowedError()
        inputs = await self._inputs.load(principal)
        scope = self._authorization.resolve(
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
            return SearchResponseData(
                retrieval_run_id=retrieval_run_id,
                effective_space_ids=(),
                hits=(),
                degraded=False,
                degradation_codes=(),
                timings_ms={},
            )
        execution = await self._executor.execute(
            SearchExecutionRequest(
                principal=principal,
                query=query,
                scope=scope,
                retrieval_run_id=retrieval_run_id,
            )
        )
        if len(execution.hits) > query.max_results:
            raise SearchContractError("result_limit_exceeded")
        for hit in execution.hits:
            self._validate_hit(hit, scope, retrieval_run_id, query.profile)
        return SearchResponseData(
            retrieval_run_id=retrieval_run_id,
            effective_space_ids=tuple(sorted(scope.effective_space_ids, key=str)),
            hits=execution.hits,
            degraded=execution.degraded,
            degradation_codes=execution.degradation_codes,
            timings_ms=execution.timings_ms or {},
        )

    @staticmethod
    def _validate_hit(
        hit: SearchHit,
        scope: AuthorizedRetrievalScope,
        retrieval_run_id: UUID,
        profile: str,
    ) -> None:
        candidate = hit.fused.candidate
        provenance = candidate.provenance
        citation = hit.citation
        if not hit.text or not hit.title:
            raise SearchContractError()
        if (
            provenance.workspace_id != scope.workspace_id
            or provenance.space_id not in scope.effective_space_ids
            or citation.workspace_id != scope.workspace_id
            or citation.space_id != provenance.space_id
            or citation.document_id != provenance.document_id
            or citation.document_version_id != provenance.document_version_id
            or citation.chunk_id != provenance.chunk_id
            or citation.parent_chunk_id != provenance.parent_chunk_id
            or citation.excerpt != hit.text
            or citation.retrieval_run_id != retrieval_run_id
            or citation.profile_version != profile
        ):
            raise SearchContractError("unauthorized_or_mismatched_result")
        for score in (hit.dense_score, hit.sparse_score, hit.rerank_score):
            if score is not None and (not math.isfinite(score) or isinstance(score, bool)):
                raise SearchContractError("invalid_result_score")


__all__ = [
    "AuthorizationInputs",
    "AuthorizationInputsProvider",
    "SearchApplicationError",
    "SearchContractError",
    "SearchDebugNotAllowedError",
    "SearchExecutionRequest",
    "SearchExecutionResult",
    "SearchExecutor",
    "SearchFilterData",
    "SearchHit",
    "SearchQuery",
    "SearchResponseData",
    "SearchService",
    "SearchUnavailableError",
]
