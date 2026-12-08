"""Parallel bounded dense/sparse candidate search orchestration."""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass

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
    ) -> None:
        self._dense_backend = dense_backend
        self._sparse_backend = sparse_backend
        self._clock = clock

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
        return CandidateSearchResult(dense=dense, sparse=sparse)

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


__all__ = ["CandidateSearchRequest", "CandidateSearchService"]
