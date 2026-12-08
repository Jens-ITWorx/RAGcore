"""Concrete Qdrant candidate backend with strict provenance decoding."""

from __future__ import annotations

import asyncio
import math
import re
import time
from collections.abc import Mapping
from enum import StrEnum
from uuid import UUID

import httpx
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models
from qdrant_client.http.exceptions import UnexpectedResponse

from ragcore.infrastructure.qdrant.filters import CompiledRetrievalFilter
from ragcore.infrastructure.qdrant.models import CollectionProfile
from ragcore.retrieval.sparse import SparseVector

from .models import (
    AuthorizedFilterPlan,
    BackendSearchRequest,
    Candidate,
    CandidateBackendError,
    CandidateBackendKind,
    CandidateProvenance,
    DenseQuery,
)


class EvaluationRetrievalTarget(StrEnum):
    """Internal-only target selection; public search remains CURRENT."""

    CURRENT = "current"
    SHADOW = "shadow"


class QdrantCandidateBackend:
    """Query one named Qdrant vector while preserving payload provenance."""

    def __init__(
        self,
        client: AsyncQdrantClient,
        backend: CandidateBackendKind,
        *,
        target: EvaluationRetrievalTarget = EvaluationRetrievalTarget.CURRENT,
        collection_name: str | None = None,
        validate_active_alias: bool = True,
    ) -> None:
        if collection_name is not None and not _COLLECTION_NAME.fullmatch(collection_name):
            raise ValueError("collection_name must be a safe Qdrant collection identifier")
        self._client = client
        self._backend = backend
        self._target = target
        self._collection_name = collection_name
        self._validate_active_alias = validate_active_alias

    async def search(self, request: BackendSearchRequest) -> tuple[Candidate, ...]:
        if request.backend is not self._backend:
            raise CandidateBackendError("backend_request_mismatch")
        if request.filter_plan.is_empty:
            return ()
        if not isinstance(request.profile, CollectionProfile):
            raise CandidateBackendError("invalid_collection_profile")
        if not isinstance(request.filter_plan, CompiledRetrievalFilter):
            raise CandidateBackendError("invalid_filter_plan")
        deadline = time.monotonic() + request.timeout_seconds
        collection_name = await self._validate_active_profile(request.profile, deadline)
        query_filter = request.filter_plan.to_qdrant_filter()
        if query_filter is None:
            return ()

        query: list[float] | models.SparseVector
        if isinstance(request.query, DenseQuery):
            query = list(request.query.values)
        elif isinstance(request.query, SparseVector):
            query = models.SparseVector(
                indices=list(request.query.indices), values=list(request.query.values)
            )
        else:
            raise CandidateBackendError("unsupported_query")
        try:
            response = await self._client.query_points(
                collection_name=collection_name,
                query=query,
                using=self._backend.value,
                query_filter=query_filter,
                limit=request.limit,
                with_payload=True,
                timeout=_remaining_timeout(deadline),
            )
        except httpx.TimeoutException as exc:
            raise CandidateBackendError("backend_timeout") from exc
        except (httpx.RequestError, UnexpectedResponse) as exc:
            raise CandidateBackendError("qdrant_unavailable") from exc
        if len(response.points) > request.limit:
            raise CandidateBackendError("candidate_limit_exceeded")
        candidates: list[Candidate] = []
        for rank, point in enumerate(response.points, start=1):
            candidates.append(
                self._decode_candidate(point, rank, request.filter_plan, request.profile)
            )
        return tuple(candidates)

    async def _validate_active_profile(self, profile: CollectionProfile, deadline: float) -> str:
        """Verify the pinned collection and, for legacy callers, its alias."""

        collection_name = self._collection_name or profile.collection_name
        try:
            if self._validate_active_alias:
                # get_aliases/get_collection take no timeout kwarg in this client
                # version (only query_points does); enforce the deadline ourselves.
                aliases = await asyncio.wait_for(
                    self._client.get_aliases(), timeout=_remaining_timeout(deadline)
                )
                active_collection = next(
                    (
                        alias.collection_name
                        for alias in aliases.aliases
                        if alias.alias_name == profile.alias_name
                    ),
                    None,
                )
                if (
                    self._target is EvaluationRetrievalTarget.CURRENT
                    and active_collection != collection_name
                ):
                    raise CandidateBackendError("inactive_collection_profile")

            info = await asyncio.wait_for(
                self._client.get_collection(collection_name),
                timeout=_remaining_timeout(deadline),
            )
            vectors = info.config.params.vectors
            dense = vectors.get("dense") if isinstance(vectors, dict) else None
            sparse = info.config.params.sparse_vectors
            if (
                dense is None
                or dense.size != profile.dimensions
                or dense.distance != models.Distance.COSINE
                or not isinstance(sparse, dict)
                or "sparse" not in sparse
            ):
                raise CandidateBackendError("collection_profile_mismatch")
            return collection_name
        except CandidateBackendError:
            raise
        except (httpx.TimeoutException, TimeoutError) as exc:
            raise CandidateBackendError("backend_timeout") from exc
        except (httpx.RequestError, UnexpectedResponse, AttributeError, TypeError) as exc:
            raise CandidateBackendError("qdrant_unavailable") from exc

    def _decode_candidate(
        self,
        point: models.ScoredPoint,
        rank: int,
        filter_plan: AuthorizedFilterPlan,
        profile: CollectionProfile,
    ) -> Candidate:
        payload = point.payload or {}
        try:
            if (
                _text(payload, "embedding_model_digest") != profile.model_digest
                or _text(payload, "chunk_profile_version") != profile.version
            ):
                raise CandidateBackendError("candidate_profile_mismatch")
            if profile.embedding_space_id is not None and (
                _text(payload, "embedding_space_id") != str(profile.embedding_space_id)
            ):
                raise CandidateBackendError("candidate_embedding_space_mismatch")
            provenance = CandidateProvenance(
                workspace_id=_uuid(payload, "workspace_id"),
                space_id=_uuid(payload, "space_id"),
                document_id=_uuid(payload, "document_id"),
                document_version_id=_uuid(payload, "document_version_id"),
                chunk_id=_uuid(payload, "chunk_id"),
                source_id=_uuid(payload, "source_id"),
                parent_chunk_id=_optional_uuid(payload, "parent_chunk_id"),
                status=_text(payload, "status"),
                content_type=_text(payload, "content_type"),
                language=_text(payload, "language"),
                trust_level=_text(payload, "trust_level"),
            )
            if (
                provenance.workspace_id != filter_plan.scope.workspace_id
                or provenance.space_id not in filter_plan.scope.effective_space_ids
            ):
                raise CandidateBackendError("candidate_scope_mismatch")
            return Candidate(
                point_id=UUID(str(point.id)),
                score=float(point.score),
                rank=rank,
                backend=self._backend,
                provenance=provenance,
            )
        except CandidateBackendError:
            raise
        except (TypeError, ValueError, KeyError) as exc:
            raise CandidateBackendError("invalid_candidate_provenance") from exc


def _remaining_timeout(deadline: float) -> int:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise CandidateBackendError("backend_timeout")
    # Qdrant's query_points timeout is int-only; round up so a fractional
    # remainder is never truncated away to zero.
    return math.ceil(remaining)


def _text(payload: Mapping[str, object], key: str) -> str:
    value = payload[key]
    if not isinstance(value, str):
        raise TypeError(f"payload {key} is not text")
    return value


def _uuid(payload: Mapping[str, object], key: str) -> UUID:
    return UUID(_text(payload, key))


def _optional_uuid(payload: Mapping[str, object], key: str) -> UUID | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"payload {key} is not text")
    return UUID(value)


_COLLECTION_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,254}$")


__all__ = ["EvaluationRetrievalTarget", "QdrantCandidateBackend"]
