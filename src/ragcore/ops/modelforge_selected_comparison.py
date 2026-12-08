"""Execute a real designated-consumer ModelForge comparison.

This module is intentionally an operator workflow, not a public request path.
It consumes the immutable comparison intent created by ModelForge, invokes the
pinned current (stable or optional LAB experiment) and candidate capability
routes for the exact claimed cases, queries the two explicitly pinned Qdrant
collections, and submits only complete evidence.
There is no Ollama baseline and no cutover operation in this workflow.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import ipaddress
import json
import math
import os
import re
import stat
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Protocol
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import httpx
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse

from ragcore.application.retrieval import CandidateSearchRequest, CandidateSearchService
from ragcore.application.retrieval.authorization import AuthorizedRetrievalScope
from ragcore.config import get_settings
from ragcore.domain.control import DataPolicy
from ragcore.domain.models import EmbeddingProfile, EmbeddingProvider
from ragcore.infrastructure.models import EmbeddingProviderError, ModelForgeEmbeddingAdapter
from ragcore.infrastructure.qdrant.filters import compile_retrieval_filter
from ragcore.infrastructure.qdrant.models import CollectionKind, CollectionProfile
from ragcore.retrieval.ranking import FusionConfig, fuse_candidates
from ragcore.retrieval.search import (
    CandidateBackendError,
    CandidateBackendKind,
    DenseQuery,
    EvaluationRetrievalTarget,
    QdrantCandidateBackend,
)
from ragcore.retrieval.sparse import SparseEncoder, SparseEncoderProfile
from ragcore.retrieval.sparse.models import SparseNormalization

MAX_MANIFEST_BYTES: Final = 1 * 1024 * 1024
MAX_OUTPUT_BYTES: Final = 16 * 1024 * 1024
MAX_COMPARISON_CASES: Final = 100
MAX_QUERY_CHARACTERS: Final = 4_000
MAX_GATEWAY_ROUTE_LENGTH: Final = 128
_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_SAFE_ROUTE = re.compile(r"^[a-z][a-z0-9-]{2,127}$")
_SAFE_ERROR = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
_LOCAL_HOSTS: Final = frozenset({"localhost", "modelforge", "qdrant", "host.docker.internal"})
_RETRIEVAL_CONFIG_KEYS: Final = frozenset(
    {
        "candidate_k",
        "dense_limit",
        "sparse_limit",
        "output_k",
        "timeout_seconds",
        "sparse_profile",
        "fusion",
    }
)
_SPARSE_PROFILE_KEYS: Final = frozenset(
    {
        "name",
        "version",
        "hash_namespace",
        "max_tokens",
        "term_weight",
        "identifier_weight",
        "identifier_component_weight",
        "normalization",
    }
)
_FUSION_KEYS: Final = frozenset({"rrf_k", "max_fused_candidates", "max_per_document"})


class SelectedComparisonError(RuntimeError):
    """A safe, stable failure code for a comparison that cannot be qualified."""

    def __init__(self, code: str, message: str | None = None) -> None:
        if not _SAFE_ERROR.fullmatch(code):
            raise ValueError("comparison error code must be an uppercase identifier")
        self.code = code
        super().__init__(message or code)


@dataclass(frozen=True, slots=True)
class PinnedIndex:
    """The local index contract needed to validate every retrieved point."""

    ref: str
    profile: str
    version: str
    dimensions: int
    model_digest: str
    embedding_space_id: UUID
    embedding_space_digest: str


@dataclass(frozen=True, slots=True)
class ComparisonManifest:
    """Strict, secret-free input for one designated-consumer execution."""

    comparison_id: UUID
    project_id: UUID
    suite_revision_id: UUID
    workspace_id: UUID
    corpus_sha256: str
    consumer_revision_sha256: str
    modelforge_base_url: str
    credential_file: Path
    qdrant_url: str
    current_index: PinnedIndex
    candidate_index: PinnedIndex
    retrieval_config: Mapping[str, object]
    sparse_profile: SparseEncoderProfile
    fusion_config: FusionConfig
    output_k: int
    timeout_seconds: float

    @property
    def retrieval_config_sha256(self) -> str:
        return _canonical_digest(self.retrieval_config)

    @classmethod
    def from_path(cls, path: Path) -> ComparisonManifest:
        payload = _load_json_object(path, MAX_MANIFEST_BYTES, "comparison manifest")
        _require_keys(
            payload,
            {
                "comparison_id",
                "project_id",
                "suite_revision_id",
                "workspace_id",
                "corpus_sha256",
                "consumer_revision_sha256",
                "modelforge_base_url",
                "credential_file",
                "qdrant_url",
                "current_index",
                "candidate_index",
                "retrieval_config",
            },
            "manifest",
        )
        modelforge_base_url = _local_origin(payload["modelforge_base_url"], "modelforge_base_url")
        qdrant_url = _local_origin(payload["qdrant_url"], "qdrant_url")
        credential_value = _require_text(payload["credential_file"], "credential_file", 512)
        credential_file = Path(credential_value)
        if credential_file.name in {"", ".", ".."} or ".." in credential_file.parts:
            raise SelectedComparisonError("MANIFEST_CREDENTIAL_PATH_INVALID")
        current_index = _parse_index(payload["current_index"], "current_index")
        candidate_index = _parse_index(payload["candidate_index"], "candidate_index")
        if current_index.ref == candidate_index.ref:
            raise SelectedComparisonError("MANIFEST_INDEX_REFS_MUST_DIFFER")
        retrieval_config = _parse_retrieval_config(payload["retrieval_config"])
        sparse_profile, fusion_config, output_k, timeout_seconds = _parse_retrieval_runtime(
            retrieval_config
        )
        return cls(
            comparison_id=_require_uuid(payload["comparison_id"], "comparison_id"),
            project_id=_require_uuid(payload["project_id"], "project_id"),
            suite_revision_id=_require_uuid(payload["suite_revision_id"], "suite_revision_id"),
            workspace_id=_require_uuid(payload["workspace_id"], "workspace_id"),
            corpus_sha256=_require_digest(payload["corpus_sha256"], "corpus_sha256"),
            consumer_revision_sha256=_require_digest(
                payload["consumer_revision_sha256"], "consumer_revision_sha256"
            ),
            modelforge_base_url=modelforge_base_url,
            credential_file=credential_file,
            qdrant_url=qdrant_url,
            current_index=current_index,
            candidate_index=candidate_index,
            retrieval_config=retrieval_config,
            sparse_profile=sparse_profile,
            fusion_config=fusion_config,
            output_k=output_k,
            timeout_seconds=timeout_seconds,
        )


@dataclass(frozen=True, slots=True)
class ComparisonTargetPin:
    deployment_id: UUID
    embedding_space_id: UUID
    embedding_space_digest: str
    dimension: int
    artifact_sha256: str
    runtime_fingerprint: str


@dataclass(frozen=True, slots=True)
class ComparisonPins:
    raw: Mapping[str, object]
    project_id: UUID
    corpus_sha256: str
    retrieval_config_sha256: str
    current_index_ref: str
    candidate_index_ref: str
    candidate_route_key: str
    current: ComparisonTargetPin
    candidate: ComparisonTargetPin
    current_route_key: str | None = None


@dataclass(frozen=True, slots=True)
class ComparisonCase:
    id: UUID
    suite_revision_id: UUID
    case_key: str
    query: str
    relevant_chunk_ids: tuple[UUID, ...]
    critical: bool


@dataclass(frozen=True, slots=True)
class ComparisonClaim:
    comparison_id: UUID
    suite_revision_id: UUID
    current_deployment_id: UUID
    candidate_deployment_id: UUID
    expected_cases: int
    claim_token: str
    claim_expires_at: datetime
    deadline_at: datetime
    pins_digest: str
    pins: ComparisonPins
    cases: tuple[ComparisonCase, ...]


@dataclass(frozen=True, slots=True)
class ComparisonStatus:
    status: str
    current_completed_cases: int
    candidate_completed_cases: int
    claim_expires_at: datetime | None = None
    deadline_at: datetime | None = None
    error_code: str | None = None
    baseline_run_id: UUID | None = None
    candidate_run_id: UUID | None = None
    evaluation_comparison_id: UUID | None = None


class ComparisonControl(Protocol):
    async def claim(self, comparison_id: UUID) -> ComparisonClaim: ...

    async def progress(
        self,
        comparison_id: UUID,
        claim_token: str,
        current_completed: int,
        candidate_completed: int,
    ) -> ComparisonStatus: ...

    async def submit_result(
        self,
        comparison_id: UUID,
        claim_token: str,
        pins_digest: str,
        consumer_revision_sha256: str,
        current_results: Sequence[Mapping[str, object]],
        candidate_results: Sequence[Mapping[str, object]],
        current_gateway_requests: Mapping[UUID, UUID],
        candidate_gateway_requests: Mapping[UUID, UUID],
    ) -> ComparisonStatus: ...

    async def finish(
        self, comparison_id: UUID, claim_token: str, outcome: str, error_code: str
    ) -> ComparisonStatus: ...


class ModelForgeComparisonClient:
    """Small authenticated client for the designated-consumer API."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        base_url: str,
        credential_file: Path,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._client = client
        self._base_url = _local_origin(base_url, "base_url")
        if getattr(client, "follow_redirects", False):
            raise ValueError("ModelForge comparison redirects must be disabled")
        if credential_file.name in {"", ".", ".."} or ".." in credential_file.parts:
            raise ValueError("credential_file must name a non-traversing file")
        if not 0.1 <= timeout_seconds <= 300.0:
            raise ValueError("comparison HTTP timeout is outside the bounded range")
        self._credential_file = credential_file
        self._timeout_seconds = timeout_seconds

    async def claim(self, comparison_id: UUID) -> ComparisonClaim:
        raw = await self._request(
            "POST", f"/api/v1/selected-model-comparisons/{comparison_id}/claim"
        )
        return _parse_claim(raw)

    async def progress(
        self,
        comparison_id: UUID,
        claim_token: str,
        current_completed: int,
        candidate_completed: int,
    ) -> ComparisonStatus:
        if not 0 <= current_completed <= 100 or not 0 <= candidate_completed <= 100:
            raise ValueError("comparison progress is outside the bounded range")
        raw = await self._request(
            "POST",
            f"/api/v1/selected-model-comparisons/{comparison_id}/progress",
            {
                "claim_token": claim_token,
                "current_completed_cases": current_completed,
                "candidate_completed_cases": candidate_completed,
            },
        )
        return _parse_status(raw)

    async def submit_result(
        self,
        comparison_id: UUID,
        claim_token: str,
        pins_digest: str,
        consumer_revision_sha256: str,
        current_results: Sequence[Mapping[str, object]],
        candidate_results: Sequence[Mapping[str, object]],
        current_gateway_requests: Mapping[UUID, UUID],
        candidate_gateway_requests: Mapping[UUID, UUID],
    ) -> ComparisonStatus:
        if not _DIGEST.fullmatch(pins_digest) or not _DIGEST.fullmatch(consumer_revision_sha256):
            raise ValueError("comparison result digests must be lowercase SHA-256")
        raw = await self._request(
            "POST",
            f"/api/v1/selected-model-comparisons/{comparison_id}/result",
            {
                "claim_token": claim_token,
                "pins_digest": pins_digest,
                "consumer_revision_sha256": consumer_revision_sha256,
                "current": {"results": _wire_results(current_results)},
                "candidate": {"results": _wire_results(candidate_results)},
                "current_gateway_requests": {
                    str(case_id): str(request_id)
                    for case_id, request_id in current_gateway_requests.items()
                },
                "candidate_gateway_requests": {
                    str(case_id): str(request_id)
                    for case_id, request_id in candidate_gateway_requests.items()
                },
            },
        )
        return _parse_status(raw)

    async def finish(
        self, comparison_id: UUID, claim_token: str, outcome: str, error_code: str
    ) -> ComparisonStatus:
        if outcome not in {"failed", "cancelled"}:
            raise ValueError("comparison finish outcome is invalid")
        if not _SAFE_ERROR.fullmatch(error_code):
            raise ValueError("comparison finish error code is invalid")
        raw = await self._request(
            "POST",
            f"/api/v1/selected-model-comparisons/{comparison_id}/finish",
            {"claim_token": claim_token, "outcome": outcome, "error_code": error_code},
        )
        return _parse_status(raw)

    async def _request(
        self, method: str, path: str, body: Mapping[str, object] | None = None
    ) -> dict[str, object]:
        try:
            credential = _read_credential(self._credential_file)
            response = await self._client.request(
                method,
                f"{self._base_url}{path}",
                json=body,
                headers={
                    "Accept": "application/json",
                    "Authorization": f"Bearer {credential}",
                    "X-Correlation-ID": f"ragcore-comparison-{uuid4()}",
                },
                timeout=self._timeout_seconds,
            )
        except (httpx.TimeoutException, httpx.TransportError) as error:
            raise SelectedComparisonError("MODELFORGE_CONTROL_UNAVAILABLE") from error
        if not 200 <= response.status_code < 300:
            raise SelectedComparisonError(
                _response_error_code(response), "ModelForge comparison request was rejected"
            )
        if len(response.content) > MAX_OUTPUT_BYTES:
            raise SelectedComparisonError("MODELFORGE_CONTROL_RESPONSE_TOO_LARGE")
        try:
            return _as_object(response.json(), "ModelForge comparison response")
        except (TypeError, ValueError) as error:
            raise SelectedComparisonError("MODELFORGE_CONTROL_RESPONSE_INVALID") from error


class _LeaseKeeper:
    """Renew a comparison lease independently from the case execution loop."""

    def __init__(
        self,
        control: ComparisonControl,
        claim: ComparisonClaim,
        *,
        interval_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._control = control
        self._claim = claim
        self._interval_seconds = interval_seconds
        self._clock = clock
        self._current_completed = 0
        self._candidate_completed = 0
        self._stop = asyncio.Event()
        self._progress_lock = asyncio.Lock()
        self._cancel_requested = asyncio.Event()
        self._failure: SelectedComparisonError | None = None
        self._task: asyncio.Task[None] | None = None
        self._deadline: datetime | None = None

    @property
    def cancel_requested(self) -> bool:
        return self._cancel_requested.is_set()

    async def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name="modelforge-comparison-lease")

    async def report(self, current_completed: int, candidate_completed: int) -> None:
        async with self._progress_lock:
            self.raise_if_failed()
            status = await self._control.progress(
                self._claim.comparison_id,
                self._claim.claim_token,
                current_completed,
                candidate_completed,
            )
            if status.status not in {"running", "cancel_requested"}:
                raise SelectedComparisonError("COMPARISON_NOT_RUNNING")
            self._current_completed = current_completed
            self._candidate_completed = candidate_completed
            if status.status == "cancel_requested":
                self._cancel_requested.set()

    def raise_if_failed(self) -> None:
        if self._failure is not None:
            raise self._failure

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            await self._task
            self._task = None
        self.raise_if_failed()

    async def _run(self) -> None:
        try:
            while not self._stop.is_set():
                remaining = max(0.0, (self._claim.deadline_at - datetime.now(UTC)).total_seconds())
                if remaining <= 0:
                    self._failure = SelectedComparisonError("COMPARISON_DEADLINE_EXCEEDED")
                    return
                wait_seconds = min(self._interval_seconds, max(1.0, remaining / 3.0))
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=wait_seconds)
                except TimeoutError:
                    await self.report(self._current_completed, self._candidate_completed)
        except asyncio.CancelledError:
            raise
        except SelectedComparisonError as error:
            self._failure = error


class _ComparisonCancelled(SelectedComparisonError):
    def __init__(self) -> None:
        super().__init__("COMPARISON_CANCEL_REQUESTED")


class SelectedComparisonRunner:
    """Run both exact legs and submit immutable evidence only after completion."""

    def __init__(
        self,
        manifest: ComparisonManifest,
        control: ComparisonControl,
        qdrant: AsyncQdrantClient,
        gateway_http_client: httpx.AsyncClient,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._manifest = manifest
        self._control = control
        self._qdrant = qdrant
        self._gateway_http_client = gateway_http_client
        self._clock = clock

    async def run(self) -> dict[str, object]:
        claim = await self._control.claim(self._manifest.comparison_id)
        try:
            self._validate_claim(claim)
        except SelectedComparisonError as error:
            with contextlib.suppress(SelectedComparisonError):
                await self._control.finish(
                    claim.comparison_id,
                    claim.claim_token,
                    "failed",
                    error.code,
                )
            return {
                "comparison_id": str(claim.comparison_id),
                "status": "failed",
                "error_code": error.code,
                "completed_cases": 0,
            }
        lease = _LeaseKeeper(self._control, claim, clock=self._clock)
        current_results: list[dict[str, object]] = []
        candidate_results: list[dict[str, object]] = []
        current_gateway_requests: dict[UUID, UUID] = {}
        candidate_gateway_requests: dict[UUID, UUID] = {}
        case_evidence: list[dict[str, object]] = []
        try:
            await lease.start()
            for position, case in enumerate(claim.cases, start=1):
                lease.raise_if_failed()
                if lease.cancel_requested:
                    raise _ComparisonCancelled()
                scope = await self._with_deadline(self._scope_for_case(case))
                current_result, current_request_id = await self._with_deadline(
                    self._run_leg(
                        case,
                        scope,
                        self._manifest.current_index,
                        EvaluationRetrievalTarget.CURRENT,
                        claim.pins.current_route_key,
                        claim.pins.current.embedding_space_id,
                    )
                )
                current_results.append(current_result)
                current_gateway_requests[case.id] = current_request_id
                await lease.report(position, position - 1)
                if lease.cancel_requested:
                    raise _ComparisonCancelled()
                candidate_result, candidate_request_id = await self._with_deadline(
                    self._run_leg(
                        case,
                        scope,
                        self._manifest.candidate_index,
                        EvaluationRetrievalTarget.SHADOW,
                        claim.pins.candidate_route_key,
                        claim.pins.candidate.embedding_space_id,
                    )
                )
                if candidate_request_id in current_gateway_requests.values():
                    raise SelectedComparisonError("DUPLICATE_GATEWAY_REQUEST_ID")
                candidate_results.append(candidate_result)
                candidate_gateway_requests[case.id] = candidate_request_id
                await lease.report(position, position)
                if lease.cancel_requested:
                    raise _ComparisonCancelled()
                case_evidence.append(
                    {
                        "case_id": str(case.id),
                        "critical": case.critical,
                        "current_request_id": str(current_request_id),
                        "candidate_request_id": str(candidate_request_id),
                        "current_ranked_chunk_ids": _ranked_chunk_ids(current_result),
                        "candidate_ranked_chunk_ids": _ranked_chunk_ids(candidate_result),
                    }
                )
            await lease.stop()
            result = await self._control.submit_result(
                claim.comparison_id,
                claim.claim_token,
                claim.pins_digest,
                self._manifest.consumer_revision_sha256,
                current_results,
                candidate_results,
                current_gateway_requests,
                candidate_gateway_requests,
            )
            if result.status != "completed":
                raise SelectedComparisonError("COMPARISON_RESULT_NOT_COMPLETED")
            return self._summary(
                claim,
                result,
                current_gateway_requests,
                candidate_gateway_requests,
                case_evidence,
            )
        except _ComparisonCancelled:
            await self._finish(lease, claim, "cancelled", "COMPARISON_CANCEL_REQUESTED")
            return {
                "comparison_id": str(claim.comparison_id),
                "status": "cancelled",
                "error_code": "COMPARISON_CANCEL_REQUESTED",
                "completed_cases": len(candidate_results),
            }
        except (SelectedComparisonError, TimeoutError, EmbeddingProviderError) as error:
            code = (
                error.code
                if isinstance(error, SelectedComparisonError)
                else _safe_runtime_code(error)
            )
            await self._finish(lease, claim, "failed", code)
            return {
                "comparison_id": str(claim.comparison_id),
                "status": "failed",
                "error_code": code,
                "completed_cases": len(candidate_results),
            }
        finally:
            if lease._task is not None:  # stop is idempotent but must not mask the original error
                with contextlib.suppress(SelectedComparisonError):
                    await lease.stop()

    async def _finish(
        self, lease: _LeaseKeeper, claim: ComparisonClaim, outcome: str, error_code: str
    ) -> None:
        with contextlib.suppress(SelectedComparisonError):
            await lease.stop()
        await self._control.finish(claim.comparison_id, claim.claim_token, outcome, error_code)

    async def _run_leg(
        self,
        case: ComparisonCase,
        scope: AuthorizedRetrievalScope,
        index: PinnedIndex,
        target: EvaluationRetrievalTarget,
        experiment_route: str | None,
        embedding_space_id: UUID,
    ) -> tuple[dict[str, object], UUID]:
        profile = EmbeddingProfile(
            id=embedding_space_id,
            profile=index.profile,
            version=index.version,
            provider=EmbeddingProvider.MODELFORGE,
            model_identifier="rag.embedding@1",
            model_digest=index.model_digest,
            dimensions=index.dimensions,
            context_limit=8_192,
            tokenizer="capability-managed",
            data_policy=DataPolicy.LOCAL_ONLY,
            timeout_seconds=min(300.0, self._manifest.timeout_seconds),
            max_batch_size=1,
            max_retries=0,
            max_input_characters=MAX_QUERY_CHARACTERS,
            embedding_space_id=embedding_space_id,
        )
        adapter = ModelForgeEmbeddingAdapter(
            profile,
            self._gateway_http_client,
            base_url=self._manifest.modelforge_base_url,
            credential_file=self._manifest.credential_file,
            capability="rag.embedding@1",
            experiment_route=experiment_route,
        )
        started = self._clock()
        try:
            vectors, evidence = await adapter.embed_with_evidence([case.query], query=True)
            if len(vectors) != 1 or len(evidence.gateway_request_ids) != 1:
                raise SelectedComparisonError("GATEWAY_EVIDENCE_CARDINALITY_INVALID")
            gateway_request_id = evidence.gateway_request_ids[0]
            search = await CandidateSearchService(
                QdrantCandidateBackend(
                    self._qdrant,
                    CandidateBackendKind.DENSE,
                    target=target,
                    collection_name=index.ref,
                ),
                QdrantCandidateBackend(
                    self._qdrant,
                    CandidateBackendKind.SPARSE,
                    target=target,
                    collection_name=index.ref,
                ),
            ).search(
                CandidateSearchRequest(
                    profile=CollectionProfile(
                        kind=CollectionKind.DENSE,
                        profile=index.profile,
                        version=index.version,
                        dimensions=index.dimensions,
                        model_digest=index.model_digest,
                        embedding_space_id=embedding_space_id,
                    ),
                    dense_query=DenseQuery(vectors[0]),
                    sparse_query=SparseEncoder(self._manifest.sparse_profile).encode_query(
                        case.query
                    ),
                    filter_plan=compile_retrieval_filter(scope),
                    dense_limit=40,
                    sparse_limit=40,
                    timeout_seconds=self._manifest.timeout_seconds,
                )
            )
            if search.degraded:
                raise SelectedComparisonError("RETRIEVAL_DEGRADED")
            fused = fuse_candidates(
                search.dense.candidates,
                search.sparse.candidates,
                config=self._manifest.fusion_config,
            )[: self._manifest.output_k]
            ranked_results = [
                {
                    "chunk_id": item.candidate.provenance.chunk_id,
                    "document_id": item.candidate.provenance.document_id,
                    "score": item.rrf_score,
                }
                for item in fused
            ]
            latency_ms = max(0.0, (self._clock() - started) * 1000.0)
            return (
                {
                    "case_id": case.id,
                    "ranked_results": ranked_results,
                    "latency_ms": latency_ms,
                    "error_code": None,
                },
                gateway_request_id,
            )
        except SelectedComparisonError:
            raise
        except (
            CandidateBackendError,
            EmbeddingProviderError,
            UnexpectedResponse,
            httpx.TimeoutException,
            httpx.RequestError,
            TimeoutError,
            TypeError,
            ValueError,
        ) as error:
            raise SelectedComparisonError("CONSUMER_EXECUTION_FAILED") from error

    async def _scope_for_case(self, case: ComparisonCase) -> AuthorizedRetrievalScope:
        expected_ids = [str(value) for value in case.relevant_chunk_ids]
        try:
            records = await asyncio.wait_for(
                self._qdrant.retrieve(
                    collection_name=self._manifest.current_index.ref,
                    ids=expected_ids,
                    with_payload=["workspace_id", "space_id"],
                    with_vectors=False,
                ),
                timeout=self._manifest.timeout_seconds,
            )
        except (
            httpx.TimeoutException,
            httpx.RequestError,
            UnexpectedResponse,
            TimeoutError,
        ) as error:
            raise SelectedComparisonError("CURRENT_INDEX_UNAVAILABLE") from error
        if len(records) != len(expected_ids):
            raise SelectedComparisonError("CURRENT_INDEX_GROUND_TRUTH_MISSING")
        space_ids: set[UUID] = set()
        seen_ids: set[UUID] = set()
        for record in records:
            payload = getattr(record, "payload", None)
            if not isinstance(payload, Mapping):
                raise SelectedComparisonError("CURRENT_INDEX_PROVENANCE_INVALID")
            try:
                record_id = UUID(str(record.id))
                workspace_id = UUID(str(payload["workspace_id"]))
                space_id = UUID(str(payload["space_id"]))
            except (KeyError, TypeError, ValueError) as error:
                raise SelectedComparisonError("CURRENT_INDEX_PROVENANCE_INVALID") from error
            if record_id not in case.relevant_chunk_ids:
                raise SelectedComparisonError("CURRENT_INDEX_GROUND_TRUTH_MISMATCH")
            if workspace_id != self._manifest.workspace_id:
                raise SelectedComparisonError("CURRENT_INDEX_WORKSPACE_MISMATCH")
            seen_ids.add(record_id)
            space_ids.add(space_id)
        if seen_ids != set(case.relevant_chunk_ids) or not space_ids:
            raise SelectedComparisonError("CURRENT_INDEX_GROUND_TRUTH_MISMATCH")
        return AuthorizedRetrievalScope(self._manifest.workspace_id, frozenset(space_ids))

    async def _with_deadline(self, operation: Awaitable[Any]) -> Any:
        remaining = (self._claim_deadline - datetime.now(UTC)).total_seconds()
        if remaining <= 0:
            raise SelectedComparisonError("COMPARISON_DEADLINE_EXCEEDED")
        return await asyncio.wait_for(operation, timeout=remaining)

    @property
    def _claim_deadline(self) -> datetime:
        # The value is installed by _validate_claim before the first operation.
        if self._deadline is None:
            raise SelectedComparisonError("COMPARISON_DEADLINE_NOT_INITIALIZED")
        return self._deadline

    def _validate_claim(self, claim: ComparisonClaim) -> None:
        if claim.comparison_id != self._manifest.comparison_id:
            raise SelectedComparisonError("COMPARISON_ID_MISMATCH")
        if claim.suite_revision_id != self._manifest.suite_revision_id:
            raise SelectedComparisonError("SUITE_REVISION_MISMATCH")
        if (
            claim.expected_cases != len(claim.cases)
            or not 1 <= claim.expected_cases <= MAX_COMPARISON_CASES
        ):
            raise SelectedComparisonError("CLAIM_CASE_COUNT_INVALID")
        pins = claim.pins
        if pins.project_id != self._manifest.project_id:
            raise SelectedComparisonError("PROJECT_PIN_MISMATCH")
        if pins.corpus_sha256 != self._manifest.corpus_sha256:
            raise SelectedComparisonError("CORPUS_PIN_MISMATCH")
        if pins.retrieval_config_sha256 != self._manifest.retrieval_config_sha256:
            raise SelectedComparisonError("RETRIEVAL_CONFIG_PIN_MISMATCH")
        if pins.current_index_ref != self._manifest.current_index.ref:
            raise SelectedComparisonError("CURRENT_INDEX_REF_MISMATCH")
        if pins.candidate_index_ref != self._manifest.candidate_index.ref:
            raise SelectedComparisonError("CANDIDATE_INDEX_REF_MISMATCH")
        if claim.current_deployment_id != pins.current.deployment_id:
            raise SelectedComparisonError("CURRENT_DEPLOYMENT_PIN_MISMATCH")
        if claim.candidate_deployment_id != pins.candidate.deployment_id:
            raise SelectedComparisonError("CANDIDATE_DEPLOYMENT_PIN_MISMATCH")
        self._validate_target(self._manifest.current_index, pins.current, "current")
        self._validate_target(self._manifest.candidate_index, pins.candidate, "candidate")
        if not claim.claim_token or len(claim.claim_token) < 32:
            raise SelectedComparisonError("CLAIM_TOKEN_INVALID")
        if claim.claim_expires_at <= datetime.now(UTC) or claim.deadline_at <= datetime.now(UTC):
            raise SelectedComparisonError("COMPARISON_CLAIM_EXPIRED")
        if claim.claim_expires_at >= claim.deadline_at:
            raise SelectedComparisonError("COMPARISON_DEADLINE_INVALID")
        if any(case.suite_revision_id != claim.suite_revision_id for case in claim.cases):
            raise SelectedComparisonError("CASE_SUITE_REVISION_MISMATCH")
        self._deadline = claim.deadline_at

    def _validate_target(self, index: PinnedIndex, pin: ComparisonTargetPin, name: str) -> None:
        if pin.embedding_space_id != index.embedding_space_id:
            raise SelectedComparisonError(f"{name.upper()}_EMBEDDING_SPACE_MISMATCH")
        if pin.embedding_space_digest != index.embedding_space_digest:
            raise SelectedComparisonError(f"{name.upper()}_EMBEDDING_DIGEST_MISMATCH")
        if pin.dimension != index.dimensions:
            raise SelectedComparisonError(f"{name.upper()}_DIMENSION_MISMATCH")

    def _summary(
        self,
        claim: ComparisonClaim,
        result: ComparisonStatus,
        current_gateway_requests: Mapping[UUID, UUID],
        candidate_gateway_requests: Mapping[UUID, UUID],
        case_evidence: Sequence[Mapping[str, object]],
    ) -> dict[str, object]:
        return {
            "comparison_id": str(claim.comparison_id),
            "status": result.status,
            "pins_digest": claim.pins_digest,
            "consumer_revision_sha256": self._manifest.consumer_revision_sha256,
            "baseline_run_id": str(result.baseline_run_id) if result.baseline_run_id else None,
            "candidate_run_id": str(result.candidate_run_id) if result.candidate_run_id else None,
            "evaluation_comparison_id": (
                str(result.evaluation_comparison_id) if result.evaluation_comparison_id else None
            ),
            "current_gateway_requests": {
                str(case_id): str(request_id)
                for case_id, request_id in current_gateway_requests.items()
            },
            "candidate_gateway_requests": {
                str(case_id): str(request_id)
                for case_id, request_id in candidate_gateway_requests.items()
            },
            "cases": list(case_evidence),
        }


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(
        description="Execute one pinned ModelForge selected-model comparison"
    )
    value.add_argument("--manifest", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    return value


async def execute(arguments: argparse.Namespace) -> dict[str, object]:
    manifest = ComparisonManifest.from_path(arguments.manifest)
    settings = get_settings()
    http_client = httpx.AsyncClient(follow_redirects=False)
    qdrant = AsyncQdrantClient(
        url=manifest.qdrant_url,
        api_key=settings.qdrant_api_key.get_secret_value(),
    )
    try:
        control = ModelForgeComparisonClient(
            http_client,
            base_url=manifest.modelforge_base_url,
            credential_file=manifest.credential_file,
            timeout_seconds=manifest.timeout_seconds,
        )
        result = await SelectedComparisonRunner(
            manifest,
            control,
            qdrant,
            http_client,
        ).run()
        _write_output(arguments.output, result)
        return result
    finally:
        await http_client.aclose()
        await qdrant.close()


def run() -> None:
    result = asyncio.run(execute(parser().parse_args()))
    print(json.dumps(result, sort_keys=True))
    if result.get("status") != "completed":
        raise SystemExit(2)


def _parse_claim(payload: Mapping[str, object]) -> ComparisonClaim:
    comparison = _object(payload.get("comparison"), "comparison")
    pins_raw = _object(comparison.get("pins"), "comparison.pins")
    pins_digest = _require_digest(comparison.get("pins_digest"), "comparison.pins_digest")
    if pins_digest != _canonical_digest(pins_raw):
        raise SelectedComparisonError("CLAIM_PINS_DIGEST_INVALID")
    claims = payload.get("cases")
    if not isinstance(claims, list):
        raise SelectedComparisonError("CLAIM_CASES_INVALID")
    cases = tuple(_parse_case(item) for item in claims)
    ids = [case.id for case in cases]
    if len(set(ids)) != len(ids):
        raise SelectedComparisonError("CLAIM_CASE_IDS_DUPLICATED")
    return ComparisonClaim(
        comparison_id=_require_uuid(comparison.get("id"), "comparison.id"),
        suite_revision_id=_require_uuid(
            comparison.get("suite_revision_id"), "comparison.suite_revision_id"
        ),
        current_deployment_id=_require_uuid(
            comparison.get("current_deployment_id"), "comparison.current_deployment_id"
        ),
        candidate_deployment_id=_require_uuid(
            comparison.get("candidate_deployment_id"), "comparison.candidate_deployment_id"
        ),
        expected_cases=_require_int(
            comparison.get("expected_cases"), "comparison.expected_cases", 1, 100
        ),
        claim_token=_require_text(payload.get("claim_token"), "claim_token", 128),
        claim_expires_at=_parse_datetime(payload.get("claim_expires_at"), "claim_expires_at"),
        deadline_at=_parse_datetime(comparison.get("deadline_at"), "comparison.deadline_at"),
        pins_digest=pins_digest,
        pins=_parse_pins(pins_raw),
        cases=cases,
    )


def _parse_pins(payload: Mapping[str, object]) -> ComparisonPins:
    current = _parse_target_pin(payload.get("current"), "pins.current")
    candidate = _parse_target_pin(payload.get("candidate"), "pins.candidate")
    raw_current_route = payload.get("current_route_key")
    current_route: str | None = None
    if raw_current_route is not None:
        current_route = _require_text(
            raw_current_route, "pins.current_route_key", MAX_GATEWAY_ROUTE_LENGTH
        )
        if not _SAFE_ROUTE.fullmatch(current_route):
            raise SelectedComparisonError("CURRENT_ROUTE_KEY_INVALID")
    route = _require_text(
        payload.get("candidate_route_key"), "pins.candidate_route_key", MAX_GATEWAY_ROUTE_LENGTH
    )
    if not _SAFE_ROUTE.fullmatch(route):
        raise SelectedComparisonError("CANDIDATE_ROUTE_KEY_INVALID")
    return ComparisonPins(
        raw=dict(payload),
        project_id=_require_uuid(payload.get("project_id"), "pins.project_id"),
        corpus_sha256=_require_digest(payload.get("corpus_sha256"), "pins.corpus_sha256"),
        retrieval_config_sha256=_require_digest(
            payload.get("retrieval_config_sha256"), "pins.retrieval_config_sha256"
        ),
        current_index_ref=_require_collection_ref(
            payload.get("current_index_ref"), "pins.current_index_ref"
        ),
        candidate_index_ref=_require_collection_ref(
            payload.get("candidate_index_ref"), "pins.candidate_index_ref"
        ),
        candidate_route_key=route,
        current=current,
        candidate=candidate,
        current_route_key=current_route,
    )


def _parse_target_pin(value: object, name: str) -> ComparisonTargetPin:
    payload = _object(value, name)
    return ComparisonTargetPin(
        deployment_id=_require_uuid(payload.get("deployment_id"), f"{name}.deployment_id"),
        embedding_space_id=_require_uuid(
            payload.get("embedding_space_id"), f"{name}.embedding_space_id"
        ),
        embedding_space_digest=_require_digest(
            payload.get("embedding_space_digest"), f"{name}.embedding_space_digest"
        ),
        dimension=_require_int(payload.get("dimension"), f"{name}.dimension", 1, 16_384),
        artifact_sha256=_require_text(
            payload.get("artifact_sha256"), f"{name}.artifact_sha256", 256
        ),
        runtime_fingerprint=_require_text(
            payload.get("runtime_fingerprint"), f"{name}.runtime_fingerprint", 256
        ),
    )


def _parse_case(value: object) -> ComparisonCase:
    payload = _object(value, "comparison case")
    relevant = payload.get("relevant_chunk_ids")
    if not isinstance(relevant, list) or not 1 <= len(relevant) <= 100:
        raise SelectedComparisonError("CLAIM_RELEVANT_CHUNKS_INVALID")
    relevant_ids = tuple(_require_uuid(item, "relevant_chunk_id") for item in relevant)
    if len(set(relevant_ids)) != len(relevant_ids):
        raise SelectedComparisonError("CLAIM_RELEVANT_CHUNKS_DUPLICATED")
    return ComparisonCase(
        id=_require_uuid(payload.get("id"), "case.id"),
        suite_revision_id=_require_uuid(payload.get("suite_revision_id"), "case.suite_revision_id"),
        case_key=_require_text(payload.get("case_key"), "case.case_key", 128),
        query=_require_text(payload.get("query"), "case.query", MAX_QUERY_CHARACTERS),
        relevant_chunk_ids=relevant_ids,
        critical=_require_bool(payload.get("critical"), "case.critical"),
    )


def _parse_status(payload: Mapping[str, object]) -> ComparisonStatus:
    status = _require_text(payload.get("status"), "comparison.status", 64)
    if status not in {
        "pending",
        "running",
        "cancel_requested",
        "completed",
        "failed",
        "cancelled",
        "interrupted",
    }:
        raise SelectedComparisonError("COMPARISON_STATUS_INVALID")
    return ComparisonStatus(
        status=status,
        current_completed_cases=_require_int(
            payload.get("current_completed_cases"), "current_completed_cases", 0, 100
        ),
        candidate_completed_cases=_require_int(
            payload.get("candidate_completed_cases"), "candidate_completed_cases", 0, 100
        ),
        claim_expires_at=_optional_datetime(payload.get("claim_expires_at")),
        deadline_at=_optional_datetime(payload.get("deadline_at")),
        error_code=_optional_error(payload.get("error_code")),
        baseline_run_id=_optional_uuid(payload.get("baseline_run_id")),
        candidate_run_id=_optional_uuid(payload.get("candidate_run_id")),
        evaluation_comparison_id=_optional_uuid(payload.get("evaluation_comparison_id")),
    )


def _parse_index(value: object, name: str) -> PinnedIndex:
    payload = _object(value, name)
    _require_keys(
        payload,
        {
            "ref",
            "profile",
            "version",
            "dimensions",
            "model_digest",
            "embedding_space_id",
            "embedding_space_digest",
        },
        name,
    )
    return PinnedIndex(
        ref=_require_collection_ref(payload["ref"], f"{name}.ref"),
        profile=_require_identifier(payload["profile"], f"{name}.profile"),
        version=_require_identifier(payload["version"], f"{name}.version"),
        dimensions=_require_int(payload["dimensions"], f"{name}.dimensions", 1, 16_384),
        model_digest=_require_digest(payload["model_digest"], f"{name}.model_digest"),
        embedding_space_id=_require_uuid(
            payload["embedding_space_id"], f"{name}.embedding_space_id"
        ),
        embedding_space_digest=_require_digest(
            payload["embedding_space_digest"], f"{name}.embedding_space_digest"
        ),
    )


def _parse_retrieval_config(value: object) -> dict[str, object]:
    payload = _object(value, "retrieval_config")
    _require_keys(payload, _RETRIEVAL_CONFIG_KEYS, "retrieval_config")
    return dict(payload)


def _parse_retrieval_runtime(
    config: Mapping[str, object],
) -> tuple[SparseEncoderProfile, FusionConfig, int, float]:
    sparse = _object(config["sparse_profile"], "retrieval_config.sparse_profile")
    _require_keys(sparse, _SPARSE_PROFILE_KEYS, "retrieval_config.sparse_profile")
    normalization = sparse["normalization"]
    if normalization not in {"none", "l2"}:
        raise SelectedComparisonError("SPARSE_NORMALIZATION_INVALID")
    sparse_profile = SparseEncoderProfile(
        name=_require_identifier(sparse["name"], "sparse_profile.name"),
        version=_require_identifier(sparse["version"], "sparse_profile.version"),
        hash_namespace=_require_text(
            sparse["hash_namespace"], "sparse_profile.hash_namespace", 128
        ),
        max_tokens=_require_int(sparse["max_tokens"], "sparse_profile.max_tokens", 1, 65_536),
        term_weight=_require_positive_float(sparse["term_weight"], "sparse_profile.term_weight"),
        identifier_weight=_require_positive_float(
            sparse["identifier_weight"], "sparse_profile.identifier_weight"
        ),
        identifier_component_weight=_require_positive_float(
            sparse["identifier_component_weight"], "sparse_profile.identifier_component_weight"
        ),
        normalization=SparseNormalization(str(normalization)),
    )
    fusion = _object(config["fusion"], "retrieval_config.fusion")
    _require_keys(fusion, _FUSION_KEYS, "retrieval_config.fusion")
    fusion_config = FusionConfig(
        rrf_k=_require_int(fusion["rrf_k"], "fusion.rrf_k", 1, 10_000),
        max_fused_candidates=_require_int(
            fusion["max_fused_candidates"], "fusion.max_fused_candidates", 1, 1_000
        ),
        max_per_document=_require_int(
            fusion["max_per_document"], "fusion.max_per_document", 1, 1_000
        ),
    )
    candidate_k = _require_int(config["candidate_k"], "retrieval_config.candidate_k", 1, 50)
    dense_limit = _require_int(config["dense_limit"], "retrieval_config.dense_limit", 1, 50)
    sparse_limit = _require_int(config["sparse_limit"], "retrieval_config.sparse_limit", 1, 50)
    output_k = _require_int(config["output_k"], "retrieval_config.output_k", 1, 10)
    timeout_seconds = _require_positive_float(
        config["timeout_seconds"], "retrieval_config.timeout_seconds", maximum=300.0
    )
    if candidate_k != 40 or dense_limit != 40 or sparse_limit != 40:
        raise SelectedComparisonError("RETRIEVAL_CANDIDATE_LIMIT_NOT_QUALIFIED")
    if fusion_config.max_fused_candidates != candidate_k:
        raise SelectedComparisonError("RETRIEVAL_FUSION_LIMIT_MISMATCH")
    return sparse_profile, fusion_config, output_k, timeout_seconds


def _load_json_object(path: Path, maximum_bytes: int, label: str) -> dict[str, object]:
    if path.is_symlink() or path.parent.is_symlink():
        raise SelectedComparisonError("MANIFEST_PATH_SYMLINK")
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise SelectedComparisonError("MANIFEST_READ_FAILED") from error
    if len(raw) > maximum_bytes:
        raise SelectedComparisonError("MANIFEST_TOO_LARGE")
    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise SelectedComparisonError("MANIFEST_JSON_INVALID") from error
    return _as_object(value, label)


def _write_output(path: Path, payload: Mapping[str, object]) -> None:
    if path.is_symlink() or path.parent.is_symlink():
        raise RuntimeError("comparison output path must not be a symlink")
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if len(encoded.encode("utf-8")) > MAX_OUTPUT_BYTES:
        raise RuntimeError("comparison output exceeds the bounded size limit")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(encoded, encoding="utf-8")


def _read_credential(path: Path) -> str:
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        raise SelectedComparisonError("MODELFORGE_CREDENTIAL_UNAVAILABLE")
    if os.name != "nt":
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & (stat.S_IRWXG | stat.S_IRWXO):
            raise SelectedComparisonError("MODELFORGE_CREDENTIAL_PERMISSIONS_INVALID")
    try:
        value = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as error:
        raise SelectedComparisonError("MODELFORGE_CREDENTIAL_READ_FAILED") from error
    if (
        not value.startswith("mf_")
        or len(value) < 32
        or any(character.isspace() for character in value)
    ):
        raise SelectedComparisonError("MODELFORGE_CREDENTIAL_INVALID")
    return value


def _local_origin(value: object, name: str) -> str:
    raw = _require_text(value, name, 512)
    parsed = urlsplit(raw)
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname is None
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
        or not _is_local_host(parsed.hostname)
    ):
        raise SelectedComparisonError(f"{name.upper()}_MUST_BE_LOCAL_ORIGIN")
    return raw.rstrip("/")


def _is_local_host(hostname: str) -> bool:
    normalized = hostname.lower().rstrip(".")
    if normalized in _LOCAL_HOSTS or normalized.endswith(".local"):
        return True
    try:
        address = ipaddress.ip_address(normalized)
    except ValueError:
        return False
    return address.is_private or address.is_loopback or address.is_link_local


def _response_error_code(response: httpx.Response) -> str:
    try:
        payload = _as_object(response.json(), "error response")
        error = payload.get("error")
        if isinstance(error, Mapping):
            code = error.get("code")
            if isinstance(code, str) and _SAFE_ERROR.fullmatch(code):
                return code
    except (TypeError, ValueError):
        pass
    return f"MODELFORGE_HTTP_{response.status_code}"


def _canonical_digest(value: object) -> str:
    try:
        encoded = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise SelectedComparisonError("CANONICAL_DIGEST_INVALID") from error
    return hashlib.sha256(encoded).hexdigest()


def _safe_runtime_code(error: BaseException) -> str:
    del error
    return "CONSUMER_EXECUTION_FAILED"


def _wire_results(results: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Convert internal UUID-rich results to the API's JSON representation."""

    encoded: list[dict[str, object]] = []
    for result in results:
        case_id = _require_uuid(result.get("case_id"), "result.case_id")
        ranked = result.get("ranked_results")
        if not isinstance(ranked, Sequence) or isinstance(ranked, str | bytes):
            raise SelectedComparisonError("RESULT_RANKING_INVALID")
        ranked_wire: list[dict[str, object]] = []
        for item in ranked:
            if not isinstance(item, Mapping):
                raise SelectedComparisonError("RESULT_RANKING_INVALID")
            chunk_id = _require_uuid(item.get("chunk_id"), "result.chunk_id")
            document_id = item.get("document_id")
            if document_id is not None:
                document_id = str(_require_uuid(document_id, "result.document_id"))
            score = item.get("score")
            if (
                isinstance(score, bool)
                or not isinstance(score, int | float)
                or not math.isfinite(float(score))
            ):
                raise SelectedComparisonError("RESULT_SCORE_INVALID")
            ranked_wire.append(
                {"chunk_id": str(chunk_id), "document_id": document_id, "score": float(score)}
            )
        latency = result.get("latency_ms")
        if (
            isinstance(latency, bool)
            or not isinstance(latency, int | float)
            or not math.isfinite(float(latency))
            or float(latency) < 0
        ):
            raise SelectedComparisonError("RESULT_LATENCY_INVALID")
        error_code = result.get("error_code")
        if error_code is not None:
            error_code = _require_text(error_code, "result.error_code", 64)
        encoded.append(
            {
                "case_id": str(case_id),
                "ranked_results": ranked_wire,
                "latency_ms": float(latency),
                "error_code": error_code,
            }
        )
    return encoded


def _ranked_chunk_ids(result: Mapping[str, object]) -> list[str]:
    ranked = result.get("ranked_results")
    if not isinstance(ranked, Sequence) or isinstance(ranked, str | bytes):
        raise SelectedComparisonError("RESULT_RANKING_INVALID")
    output: list[str] = []
    for item in ranked:
        if not isinstance(item, Mapping):
            raise SelectedComparisonError("RESULT_RANKING_INVALID")
        output.append(str(_require_uuid(item.get("chunk_id"), "result.chunk_id")))
    return output


def _reject_duplicate_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> object:
    raise ValueError(f"JSON constant is not permitted: {value}")


def _as_object(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise SelectedComparisonError(f"{_safe_name(name)}_OBJECT_INVALID")
    return dict(value)


def _object(value: object, name: str) -> dict[str, object]:
    return _as_object(value, name)


def _require_keys(
    payload: Mapping[str, object], expected: set[str] | frozenset[str], name: str
) -> None:
    missing = set(expected) - set(payload)
    unknown = set(payload) - set(expected)
    if missing or unknown:
        raise SelectedComparisonError(f"{_safe_name(name)}_KEYS_INVALID")


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").upper() or "VALUE"


def _require_text(value: object, name: str, maximum: int) -> str:
    if not isinstance(value, str) or not value or len(value) > maximum or "\x00" in value:
        raise SelectedComparisonError(f"{_safe_name(name)}_INVALID")
    return value


def _require_identifier(value: object, name: str) -> str:
    text = _require_text(value, name, 64)
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", text):
        raise SelectedComparisonError(f"{_safe_name(name)}_INVALID")
    return text


def _require_case_key(value: object, name: str) -> str:
    text = _require_text(value, name, 128)
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,127}", text):
        raise SelectedComparisonError(f"{_safe_name(name)}_INVALID")
    return text


def _require_collection_ref(value: object, name: str) -> str:
    text = _require_text(value, name, 255)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,254}", text):
        raise SelectedComparisonError(f"{_safe_name(name)}_INVALID")
    return text


def _require_digest(value: object, name: str) -> str:
    text = _require_text(value, name, 64)
    if not _DIGEST.fullmatch(text):
        raise SelectedComparisonError(f"{_safe_name(name)}_INVALID")
    return text


def _require_uuid(value: object, name: str) -> UUID:
    if not isinstance(value, str | UUID):
        raise SelectedComparisonError(f"{_safe_name(name)}_INVALID")
    try:
        result = value if isinstance(value, UUID) else UUID(value)
    except ValueError as error:
        raise SelectedComparisonError(f"{_safe_name(name)}_INVALID") from error
    if result.int == 0:
        raise SelectedComparisonError(f"{_safe_name(name)}_INVALID")
    return result


def _require_int(value: object, name: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise SelectedComparisonError(f"{_safe_name(name)}_INVALID")
    return value


def _require_positive_float(value: object, name: str, maximum: float = 1_000_000.0) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise SelectedComparisonError(f"{_safe_name(name)}_INVALID")
    converted = float(value)
    if not math.isfinite(converted) or not 0 < converted <= maximum:
        raise SelectedComparisonError(f"{_safe_name(name)}_INVALID")
    return converted


def _require_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise SelectedComparisonError(f"{_safe_name(name)}_INVALID")
    return value


def _parse_datetime(value: object, name: str) -> datetime:
    text = _require_text(value, name, 64)
    try:
        result = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as error:
        raise SelectedComparisonError(f"{_safe_name(name)}_INVALID") from error
    if result.tzinfo is None or result.utcoffset() is None:
        raise SelectedComparisonError(f"{_safe_name(name)}_INVALID")
    return result.astimezone(UTC)


def _optional_datetime(value: object) -> datetime | None:
    return None if value is None else _parse_datetime(value, "optional_datetime")


def _optional_uuid(value: object) -> UUID | None:
    return None if value is None else _require_uuid(value, "optional_uuid")


def _optional_error(value: object) -> str | None:
    if value is None:
        return None
    text = _require_text(value, "error_code", 64)
    if not _SAFE_ERROR.fullmatch(text):
        raise SelectedComparisonError("ERROR_CODE_INVALID")
    return text


__all__ = [
    "ComparisonCase",
    "ComparisonClaim",
    "ComparisonControl",
    "ComparisonManifest",
    "ComparisonStatus",
    "ModelForgeComparisonClient",
    "PinnedIndex",
    "SelectedComparisonError",
    "SelectedComparisonRunner",
    "execute",
    "parser",
    "run",
]


if __name__ == "__main__":
    run()
