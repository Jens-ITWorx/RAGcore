"""Freeze hybrid top-40 pools and evaluate ModelForge reranking without cutover."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any, cast
from uuid import UUID, uuid4

import httpx
from qdrant_client import AsyncQdrantClient

from ragcore.application.retrieval import CandidateSearchRequest, CandidateSearchService
from ragcore.application.retrieval.authorization import AuthorizedRetrievalScope
from ragcore.config import get_settings
from ragcore.domain.control import DataPolicy
from ragcore.domain.models import EmbeddingProfile, EmbeddingProvider
from ragcore.evaluation.loader import load_dataset
from ragcore.evaluation.metrics.calculator import aggregate_metrics
from ragcore.evaluation.models import (
    CaseResult,
    EvaluationCase,
    EvaluationDataset,
    EvaluationRun,
    RetrievalRunProfile,
)
from ragcore.infrastructure.models import (
    JsonEmbeddingProfileStore,
    ModelForgeEmbeddingAdapter,
    ModelForgeRerankingAdapter,
    RerankDocument,
)
from ragcore.infrastructure.models.ollama import OllamaEmbeddingAdapter
from ragcore.infrastructure.qdrant.filters import compile_retrieval_filter
from ragcore.infrastructure.qdrant.models import CollectionKind, CollectionProfile
from ragcore.retrieval.ranking import DEFAULT_RRF_K, FusedCandidate, fuse_candidates
from ragcore.retrieval.search import (
    Candidate,
    CandidateBackendKind,
    DenseQuery,
    EvaluationRetrievalTarget,
    QdrantCandidateBackend,
)
from ragcore.retrieval.sparse import SparseEncoder

_CANDIDATE_K = 40
_BACKEND_LIMIT = 40
_OUTPUT_K = 10
_CORPUS_REVISION = "22372c1ba42f6279561871f82156bc60bb24e1c2c2bc0517171888c0dab077ab"
_RETRIEVAL_CONFIG = {
    "candidate_k": 40,
    "dense_limit": 40,
    "fusion": "rrf",
    "max_per_document": 3,
    "output_k": 10,
    "pool_tail_policy": "production-diversity-prefix-then-rrf-union",
    "reranker": None,
    "rrf_k": 60,
    "sparse_encoder": "sparse-v1",
    "sparse_limit": 40,
}


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description="Evaluate fixed-pool ModelForge reranking")
    value.add_argument("--dataset", type=Path, required=True)
    value.add_argument("--target", choices=("current", "shadow"), required=True)
    value.add_argument("--shadow-profile", default="modelforge-rag")
    value.add_argument("--shadow-version", default="m7")
    value.add_argument("--embedding-space-id", type=UUID)
    value.add_argument("--embedding-space-digest")
    value.add_argument("--dimensions", type=int, default=1024)
    value.add_argument("--experiment-route")
    value.add_argument("--embedding-credential-file", type=Path)
    value.add_argument("--reranking-credential-file", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    return value


async def execute(arguments: argparse.Namespace) -> dict[str, object]:
    settings = get_settings()
    dataset = load_dataset(arguments.dataset)
    current_profile = await JsonEmbeddingProfileStore(settings.embedding_profiles_path).get_active()
    if current_profile is None:
        raise RuntimeError("current embedding profile is unavailable")
    if arguments.target == "shadow":
        if arguments.embedding_space_id is None or not arguments.embedding_space_digest:
            raise ValueError("shadow target requires embedding-space identity and digest")
        embedding_profile = EmbeddingProfile(
            id=arguments.embedding_space_id,
            profile=arguments.shadow_profile,
            version=arguments.shadow_version,
            provider=EmbeddingProvider.MODELFORGE,
            model_identifier=settings.modelforge_embedding_capability,
            model_digest=arguments.embedding_space_digest,
            dimensions=arguments.dimensions,
            context_limit=8192,
            tokenizer="capability-managed",
            data_policy=DataPolicy.LOCAL_ONLY,
            embedding_space_id=arguments.embedding_space_id,
        )
        collection = CollectionProfile(
            kind=CollectionKind.DENSE,
            profile=arguments.shadow_profile,
            version=arguments.shadow_version,
            dimensions=arguments.dimensions,
            model_digest=arguments.embedding_space_digest,
            embedding_space_id=arguments.embedding_space_id,
        )
        target = EvaluationRetrievalTarget.SHADOW
    else:
        embedding_profile = current_profile
        collection = CollectionProfile(
            kind=CollectionKind.DENSE,
            profile=current_profile.profile,
            version=current_profile.version,
            dimensions=current_profile.dimensions,
            model_digest=current_profile.model_digest,
            embedding_space_id=current_profile.embedding_space_id,
        )
        target = EvaluationRetrievalTarget.CURRENT

    qdrant = AsyncQdrantClient(
        url=settings.qdrant_url, api_key=settings.qdrant_api_key.get_secret_value()
    )
    http_client = httpx.AsyncClient(follow_redirects=False)
    try:
        embedder: OllamaEmbeddingAdapter | ModelForgeEmbeddingAdapter
        if target is EvaluationRetrievalTarget.SHADOW:
            embedder = ModelForgeEmbeddingAdapter(
                embedding_profile,
                http_client,
                base_url=settings.modelforge_base_url,
                credential_file=(
                    arguments.embedding_credential_file or settings.modelforge_credential_file
                ),
                capability=settings.modelforge_embedding_capability,
                experiment_route=arguments.experiment_route,
            )
        else:
            embedder = OllamaEmbeddingAdapter(
                embedding_profile, http_client, base_url=settings.ollama_url
            )
        reranker = ModelForgeRerankingAdapter(
            http_client,
            base_url=settings.modelforge_base_url,
            credential_file=arguments.reranking_credential_file,
            timeout_seconds=60.0,
        )
        payload = await _run(dataset, qdrant, collection, embedder, reranker, target)
        _write_output(arguments.output, payload)
        return payload
    finally:
        await http_client.aclose()
        await qdrant.close()


async def _run(
    dataset: EvaluationDataset,
    client: AsyncQdrantClient,
    profile: CollectionProfile,
    embedder: OllamaEmbeddingAdapter | ModelForgeEmbeddingAdapter,
    reranker: ModelForgeRerankingAdapter,
    target: EvaluationRetrievalTarget,
) -> dict[str, object]:
    dense = QdrantCandidateBackend(client, CandidateBackendKind.DENSE, target=target)
    sparse = QdrantCandidateBackend(client, CandidateBackendKind.SPARSE, target=target)
    service = CandidateSearchService(dense, sparse)
    sparse_encoder = SparseEncoder()
    control_results: list[CaseResult] = []
    reranked_results: list[CaseResult] = []
    control_latencies: dict[str, float] = {}
    reranked_latencies: dict[str, float] = {}
    pools: list[dict[str, object]] = []
    cases: list[dict[str, object]] = []
    rerank_latency_values: list[float] = []
    for case in dataset.cases:
        retrieval_started = time.perf_counter()
        workspace_id = await _workspace_for_case(client, profile.collection_name, case)
        if isinstance(embedder, ModelForgeEmbeddingAdapter):
            vector = (await embedder.embed([case.question], query=True))[0]
        else:
            vector = (await embedder.embed([case.question], query=True))[0]
        search = await service.search(
            CandidateSearchRequest(
                profile=profile,
                dense_query=DenseQuery(vector),
                sparse_query=sparse_encoder.encode_query(case.question),
                filter_plan=compile_retrieval_filter(
                    AuthorizedRetrievalScope(workspace_id, frozenset(case.requested_space_ids))
                ),
                dense_limit=_BACKEND_LIMIT,
                sparse_limit=_BACKEND_LIMIT,
            )
        )
        if search.degraded:
            raise RuntimeError(f"candidate retrieval degraded for {case.id}")
        production_fused = fuse_candidates(search.dense.candidates, search.sparse.candidates)
        fused = _complete_pool(production_fused, search.dense.candidates, search.sparse.candidates)
        if not fused or len(fused) > _CANDIDATE_K:
            raise RuntimeError(
                f"candidate pool for {case.id} violates the top-40 ceiling"
            )
        documents = await _hydrate_documents(client, profile.collection_name, fused)
        retrieval_latency = (time.perf_counter() - retrieval_started) * 1000
        control_ids = tuple(item.candidate.provenance.chunk_id for item in fused[:_OUTPUT_K])
        control_results.append(_case_result(case, control_ids))
        control_latencies[case.id] = retrieval_latency

        rerank_started = time.perf_counter()
        ranking, call_evidence = await reranker.rerank(case.question, documents, top_n=_OUTPUT_K)
        rerank_latency = (time.perf_counter() - rerank_started) * 1000
        rerank_latency_values.append(rerank_latency)
        reranked_ids = tuple(UUID(item.id) for item in ranking)
        reranked_results.append(_case_result(case, reranked_ids))
        reranked_latencies[case.id] = retrieval_latency + rerank_latency

        candidate_by_id = {str(item.candidate.provenance.chunk_id): item for item in fused}
        ordered_candidates = [
            {
                "id": str(item.candidate.provenance.chunk_id),
                "document_id": str(item.candidate.provenance.document_id),
                "score": item.rrf_score,
                "content_sha256": hashlib.sha256(documents[index].text.encode("utf-8")).hexdigest(),
            }
            for index, item in enumerate(fused)
        ]
        pool_fingerprint = _digest(ordered_candidates)
        pools.append(
            {
                "case_id": case.id,
                "source_embedding_space": (
                    str(profile.embedding_space_id)
                    if profile.embedding_space_id is not None
                    else "legacy-observed"
                ),
                "source_index_ref": profile.collection_name,
                "corpus_revision": _CORPUS_REVISION,
                "retrieval_config_digest": _digest(_RETRIEVAL_CONFIG),
                "ordered_candidates": ordered_candidates,
                "fingerprint": pool_fingerprint,
                "candidate_count": len(ordered_candidates),
            }
        )
        initial_rank = _first_relevant(case, control_ids)
        reranked_rank = _first_relevant(case, reranked_ids)
        cases.append(
            {
                "case_id": case.id,
                "critical": case.critical,
                "candidate_pool_fingerprint": pool_fingerprint,
                "control_ranked_results": [
                    {
                        "chunk_id": str(item.candidate.provenance.chunk_id),
                        "document_id": str(item.candidate.provenance.document_id),
                        "score": item.rrf_score,
                    }
                    for item in fused[:_OUTPUT_K]
                ],
                "reranked_results": [
                    {
                        "chunk_id": item.id,
                        "document_id": str(
                            candidate_by_id[item.id].candidate.provenance.document_id
                        ),
                        "score": item.score,
                        "rank": item.rank,
                    }
                    for item in ranking
                ],
                "first_relevant_rank_control": initial_rank,
                "first_relevant_rank_reranked": reranked_rank,
                "classification": _classification(initial_rank, reranked_rank),
                "retrieval_latency_ms": retrieval_latency,
                "rerank_latency_ms": rerank_latency,
                "total_latency_ms": retrieval_latency + rerank_latency,
                "gateway_round_trip_ms": call_evidence.gateway_round_trip_ms,
                "request_id": call_evidence.request_id,
            }
        )

    control = _summarize(dataset, profile, control_results, control_latencies)
    reranked = _summarize(dataset, profile, reranked_results, reranked_latencies)
    rerank_values = sorted(rerank_latency_values)
    control_metrics = cast(dict[str, float], control["metrics"])
    reranked_metrics = cast(dict[str, float], reranked["metrics"])
    counts = {
        kind: sum(item["classification"] == kind for item in cases)
        for kind in ("improved", "unchanged", "regressed")
    }
    critical_regressions = sum(
        item["critical"] is True and item["classification"] == "regressed" for item in cases
    )
    return {
        "suite": {"id": dataset.id, "revision": dataset.version, "cases": len(dataset.cases)},
        "target": target.value,
        "collection": profile.collection_name,
        "source_embedding_space": (
            str(profile.embedding_space_id)
            if profile.embedding_space_id is not None
            else "legacy-observed"
        ),
        "corpus_revision": _CORPUS_REVISION,
        "retrieval_config": _RETRIEVAL_CONFIG,
        "retrieval_config_digest": _digest(_RETRIEVAL_CONFIG),
        "candidate_k": _CANDIDATE_K,
        "output_k": _OUTPUT_K,
        "candidate_pools": pools,
        "control": control,
        "reranked": {
            **reranked,
            "rerank_latency_ms": {
                "p50": median(rerank_values),
                "p95": _percentile(rerank_values, 0.95),
            },
        },
        "comparison": {
            **counts,
            "critical_regressions": critical_regressions,
            "metric_deltas": {
                key: reranked_metrics[key] - control_metrics[key]
                for key in ("recall_at_5", "recall_at_10", "mrr", "ndcg_at_10")
            },
        },
        "cases": cases,
        "content_persisted": False,
        "production_cutover_performed": False,
        "created_at": datetime.now(UTC).isoformat(),
    }


async def _hydrate_documents(
    client: AsyncQdrantClient, collection: str, fused: tuple[Any, ...]
) -> tuple[RerankDocument, ...]:
    records = await client.retrieve(
        collection_name=collection,
        ids=[str(item.candidate.point_id) for item in fused],
        with_payload=["chunk_id", "text", "excerpt"],
        with_vectors=False,
    )
    by_chunk: dict[str, str] = {}
    for record in records:
        payload = record.payload or {}
        identifier = str(payload.get("chunk_id", ""))
        text = payload.get("text") or payload.get("excerpt")
        if identifier and isinstance(text, str) and text.strip():
            by_chunk[identifier] = text
    if len(by_chunk) != len(fused):
        raise RuntimeError("candidate text hydration was incomplete")
    return tuple(
        RerankDocument(
            id=str(item.candidate.provenance.chunk_id),
            text=by_chunk[str(item.candidate.provenance.chunk_id)],
        )
        for item in fused
    )


async def _workspace_for_case(
    client: AsyncQdrantClient, collection: str, case: EvaluationCase
) -> UUID:
    records = await client.retrieve(
        collection_name=collection,
        ids=[str(case.expected_chunk_ids[0])],
        with_payload=["workspace_id"],
        with_vectors=False,
    )
    if not records or not records[0].payload:
        raise RuntimeError("ground-truth chunk is not in the pinned corpus")
    return UUID(str(records[0].payload["workspace_id"]))


def _case_result(case: EvaluationCase, ids: tuple[UUID, ...]) -> CaseResult:
    expected = set(case.expected_chunk_ids)
    return CaseResult(
        case_id=case.id,
        retrieved_chunk_ids=ids,
        matched_expected_ids=tuple(sorted(expected & set(ids), key=str)),
        missing_expected_ids=tuple(sorted(expected - set(ids), key=str)),
        unexpected_ids=tuple(sorted(set(ids) - expected, key=str)),
    )


def _complete_pool(
    production_fused: tuple[FusedCandidate, ...],
    dense: tuple[Candidate, ...],
    sparse: tuple[Candidate, ...],
) -> tuple[FusedCandidate, ...]:
    """Preserve the production-diversified prefix and add a deterministic RRF tail."""

    by_chunk: dict[UUID, dict[CandidateBackendKind, tuple[int, Candidate]]] = {}
    for candidates in (dense, sparse):
        for candidate in candidates:
            sides = by_chunk.setdefault(candidate.provenance.chunk_id, {})
            previous = sides.get(candidate.backend)
            if previous is None or candidate.rank < previous[0]:
                sides[candidate.backend] = (candidate.rank, candidate)
    tail: list[FusedCandidate] = []
    for sides in by_chunk.values():
        dense_side = sides.get(CandidateBackendKind.DENSE)
        sparse_side = sides.get(CandidateBackendKind.SPARSE)
        score = sum(
            1.0 / (DEFAULT_RRF_K + side[0])
            for side in (dense_side, sparse_side)
            if side is not None
        )
        representative = min(
            (side[1] for side in sides.values()),
            key=lambda item: (
                item.rank,
                str(item.provenance.chunk_id),
                str(item.point_id),
                item.backend.value,
                -item.score,
            ),
        )
        tail.append(
            FusedCandidate(
                candidate=representative,
                rrf_score=score,
                dense_rank=dense_side[0] if dense_side else None,
                sparse_rank=sparse_side[0] if sparse_side else None,
            )
        )
    tail.sort(
        key=lambda item: (
            -item.rrf_score,
            str(item.candidate.provenance.document_id),
            str(item.candidate.provenance.document_version_id),
            str(item.candidate.provenance.chunk_id),
            str(item.candidate.point_id),
        )
    )
    selected = list(production_fused)
    seen = {item.candidate.provenance.chunk_id for item in selected}
    for item in tail:
        identifier = item.candidate.provenance.chunk_id
        if identifier not in seen:
            selected.append(item)
            seen.add(identifier)
        if len(selected) == _CANDIDATE_K:
            break
    return tuple(selected[:_CANDIDATE_K])


def _summarize(
    dataset: EvaluationDataset,
    profile: CollectionProfile,
    results: list[CaseResult],
    latencies: dict[str, float],
) -> dict[str, object]:
    run = EvaluationRun(
        id=uuid4(),
        dataset_id=dataset.id,
        dataset_version=dataset.version,
        run_profile=RetrievalRunProfile(
            embedding_profile_digest=profile.model_digest,
            sparse_profile_version="sparse-v1",
            index_alias=profile.alias_name,
            index_collection_version=profile.collection_name,
        ),
        started_at=datetime.now(UTC),
        case_results=tuple(results),
    )
    metrics = aggregate_metrics(dataset, run, latencies_ms=latencies).overall
    values = sorted(latencies.values())
    return {
        "run_id": str(run.id),
        "metrics": {
            "recall_at_5": metrics.mean_recall_at_5,
            "recall_at_10": metrics.mean_recall_at_10,
            "mrr": metrics.mean_reciprocal_rank,
            "ndcg_at_10": metrics.mean_ndcg_at_10,
        },
        "latency_ms": {"p50": median(values), "p95": _percentile(values, 0.95)},
        "errors": 0,
    }


def _first_relevant(case: EvaluationCase, ids: tuple[UUID, ...]) -> int | None:
    expected = set(case.expected_chunk_ids)
    return next((rank for rank, identifier in enumerate(ids, 1) if identifier in expected), None)


def _classification(before: int | None, after: int | None) -> str:
    before_value = before if before is not None else _OUTPUT_K + 1
    after_value = after if after is not None else _OUTPUT_K + 1
    return (
        "improved"
        if after_value < before_value
        else "regressed"
        if after_value > before_value
        else "unchanged"
    )


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _percentile(values: list[float], quantile: float) -> float:
    index = max(0, min(len(values) - 1, round((len(values) - 1) * quantile)))
    return values[index]


def _write_output(path: Path, payload: dict[str, object]) -> None:
    if path.is_symlink() or path.parent.is_symlink():
        raise RuntimeError("evaluation output path must not be a symlink")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def run() -> None:
    result = asyncio.run(execute(parser().parse_args()))
    print(
        json.dumps(
            {key: result[key] for key in ("suite", "target", "control", "reranked", "comparison")},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    run()
