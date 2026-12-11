"""Parallel bounded dense/sparse candidate search orchestration."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Collection
from dataclasses import dataclass, replace
from typing import Protocol
from uuid import UUID

from ragcore.retrieval.search.models import (
    MAX_CANDIDATES,
    AuthorizedFilterPlan,
    BackendResult,
    BackendSearchRequest,
    BackendTiming,
    Candidate,
    CandidateBackendError,
    CandidateBackendKind,
    CandidateBackendState,
    CandidateSearchResult,
    CollectionProfileRef,
    DenseQuery,
)
from ragcore.retrieval.search.ports import CandidateBackend, Clock
from ragcore.retrieval.sparse import SparseVector

logger = logging.getLogger(__name__)

# One indexed lookup of at most 2 x MAX_CANDIDATES ids; generous for a
# healthy database, short enough that an unreachable one cannot hold a
# search for the driver's connect timeout.
SEARCHABLE_VERSIONS_TIMEOUT_SECONDS = 2.0
SEARCHABLE_VERSIONS_UNAVAILABLE = "searchable_versions_unavailable"


class SearchableVersionLookup(Protocol):
    """The authority on which document versions may be cited right now.

    PostgreSQL decides: a version is searchable while it is ``published``
    and its document is not source-deleted. Qdrant payloads are derived and
    keep saying ``published`` for superseded and retired versions until the
    index is pruned, so they cannot answer this.
    """

    async def searchable_version_ids(self, version_ids: Collection[UUID]) -> frozenset[UUID]: ...


@dataclass(frozen=True, slots=True)
class CandidateSearchRequest:
    profile: CollectionProfileRef
    dense_query: DenseQuery
    sparse_query: SparseVector
    filter_plan: AuthorizedFilterPlan
    dense_limit: int = MAX_CANDIDATES
    sparse_limit: int = MAX_CANDIDATES
    timeout_seconds: float = 5.0

    def __post_init__(self) -> None:
        for field_name, value in (
            ("dense_limit", self.dense_limit),
            ("sparse_limit", self.sparse_limit),
        ):
            if not 1 <= value <= MAX_CANDIDATES:
                raise ValueError(f"{field_name} is outside the V1 candidate bound")
        if not math.isfinite(self.timeout_seconds) or not 0.01 <= self.timeout_seconds <= 300:
            raise ValueError("timeout_seconds is outside the bounded range")


class CandidateSearchService:
    """Run both candidate backends concurrently with explicit degradation."""

    def __init__(
        self,
        dense_backend: CandidateBackend,
        sparse_backend: CandidateBackend,
        *,
        clock: Clock = time.monotonic,
        searchable_versions: SearchableVersionLookup | None = None,
        searchable_versions_timeout: float = SEARCHABLE_VERSIONS_TIMEOUT_SECONDS,
    ) -> None:
        self._dense_backend = dense_backend
        self._sparse_backend = sparse_backend
        self._clock = clock
        # Serving paths always pass one (M11-07); evaluation tooling that
        # scores a fixed collection snapshot may run without.
        self._searchable_versions = searchable_versions
        self._searchable_versions_timeout = searchable_versions_timeout

    async def search(self, request: CandidateSearchRequest) -> CandidateSearchResult:
        dense_task = asyncio.create_task(
            self._run_backend(
                self._dense_backend,
                BackendSearchRequest(
                    backend=CandidateBackendKind.DENSE,
                    profile=request.profile,
                    query=request.dense_query,
                    filter_plan=request.filter_plan,
                    limit=request.dense_limit,
                    timeout_seconds=request.timeout_seconds,
                ),
                request.timeout_seconds,
            )
        )
        sparse_task = asyncio.create_task(
            self._run_backend(
                self._sparse_backend,
                BackendSearchRequest(
                    backend=CandidateBackendKind.SPARSE,
                    profile=request.profile,
                    query=request.sparse_query,
                    filter_plan=request.filter_plan,
                    limit=request.sparse_limit,
                    timeout_seconds=request.timeout_seconds,
                ),
                request.timeout_seconds,
            )
        )
        try:
            dense, sparse = await asyncio.gather(dense_task, sparse_task)
        except asyncio.CancelledError:
            for task in (dense_task, sparse_task):
                task.cancel()
            await asyncio.gather(dense_task, sparse_task, return_exceptions=True)
            raise
        except Exception:
            for task in (dense_task, sparse_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(dense_task, sparse_task, return_exceptions=True)
            raise
        if self._searchable_versions is not None:
            dense, sparse = await self._admit_searchable(dense, sparse)
        return CandidateSearchResult(dense=dense, sparse=sparse)

    async def _admit_searchable(
        self, dense: BackendResult, sparse: BackendResult
    ) -> tuple[BackendResult, BackendResult]:
        """Keep only candidates whose document version PostgreSQL says is
        searchable now; fail closed when it cannot say."""

        asked = frozenset(
            candidate.provenance.document_version_id
            for result in (dense, sparse)
            for candidate in result.candidates
        )
        if not asked:
            return dense, sparse
        assert self._searchable_versions is not None
        try:
            answered = await asyncio.wait_for(
                self._searchable_versions.searchable_version_ids(asked),
                timeout=self._searchable_versions_timeout,
            )
        except Exception:
            # Without the authority every candidate might be stale; citing
            # retired content is worse than answering nothing.
            logger.warning("searchable_versions_unavailable", exc_info=True)
            return self._unverified(dense), self._unverified(sparse)
        searchable = asked & frozenset(answered)
        stale = len(asked - searchable)
        if stale:
            logger.info("stale_versions_filtered", extra={"stale_versions": stale})
        return self._keep(dense, searchable), self._keep(sparse, searchable)

    @staticmethod
    def _unverified(result: BackendResult) -> BackendResult:
        """Withhold a backend's candidates; keep its own failure and timing.

        A backend that already failed (e.g. a Qdrant timeout) keeps reporting
        its own cause -- the operator needs that, not only the lookup's.
        """

        if result.timing.error_code is not None:
            return result
        return BackendResult(
            candidates=(),
            timing=replace(
                result.timing,
                state=CandidateBackendState.DEGRADED,
                candidate_count=0,
                error_code=SEARCHABLE_VERSIONS_UNAVAILABLE,
            ),
        )

    @staticmethod
    def _keep(result: BackendResult, searchable: frozenset[UUID]) -> BackendResult:
        kept = tuple(
            replace(candidate, rank=rank)
            for rank, candidate in enumerate(
                (
                    candidate
                    for candidate in result.candidates
                    if candidate.provenance.document_version_id in searchable
                ),
                start=1,
            )
        )
        if len(kept) == len(result.candidates):
            return result
        return BackendResult(
            candidates=kept, timing=replace(result.timing, candidate_count=len(kept))
        )

    async def _run_backend(
        self,
        backend: CandidateBackend,
        backend_request: BackendSearchRequest,
        timeout_seconds: float,
    ) -> BackendResult:
        started = self._clock()
        try:
            candidates = await asyncio.wait_for(
                backend.search(backend_request), timeout=timeout_seconds
            )
            self._validate_candidates(candidates, backend_request)
            if len(candidates) > backend_request.limit:
                return self._degraded(
                    backend_request.backend,
                    started,
                    "candidate_limit_exceeded",
                )
            return BackendResult(
                candidates=tuple(candidates),
                timing=BackendTiming(
                    backend=backend_request.backend,
                    state=CandidateBackendState.AVAILABLE,
                    elapsed_ms=self._elapsed_ms(started),
                    candidate_count=len(candidates),
                ),
            )
        except TimeoutError:
            return self._degraded(backend_request.backend, started, "backend_timeout")
        except CandidateBackendError as error:
            return self._degraded(backend_request.backend, started, error.code)

    def _validate_candidates(
        self,
        candidates: tuple[Candidate, ...],
        request: BackendSearchRequest,
    ) -> None:
        """Reject backend results that violate the server-owned retrieval contract."""

        for candidate in candidates:
            provenance = candidate.provenance
            if (
                candidate.backend is not request.backend
                or provenance.workspace_id != request.filter_plan.scope.workspace_id
                or provenance.space_id not in request.filter_plan.scope.effective_space_ids
                or provenance.status != "published"
            ):
                raise CandidateBackendError("candidate_contract_violation")

    def _degraded(
        self,
        backend: CandidateBackendKind,
        started: float,
        error_code: str,
    ) -> BackendResult:
        state = (
            CandidateBackendState.TIMEOUT
            if error_code == "backend_timeout"
            else CandidateBackendState.DEGRADED
        )
        return BackendResult(
            candidates=(),
            timing=BackendTiming(
                backend=backend,
                state=state,
                elapsed_ms=self._elapsed_ms(started),
                candidate_count=0,
                error_code=error_code,
            ),
        )

    def _elapsed_ms(self, started: float) -> float:
        return max(0.0, (self._clock() - started) * 1000)


__all__ = [
    "SEARCHABLE_VERSIONS_UNAVAILABLE",
    "CandidateSearchRequest",
    "CandidateSearchService",
    "SearchableVersionLookup",
]
