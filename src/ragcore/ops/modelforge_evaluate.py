"""Run the same local hybrid retrieval suite against CURRENT and SHADOW."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from statistics import median
from typing import cast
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
from ragcore.evaluation.models import CaseResult, EvaluationRun, RetrievalRunProfile
from ragcore.infrastructure.models import JsonEmbeddingProfileStore, ModelForgeEmbeddingAdapter
from ragcore.infrastructure.models.ollama import OllamaEmbeddingAdapter
from ragcore.infrastructure.qdrant.filters import compile_retrieval_filter
from ragcore.infrastructure.qdrant.models import CollectionKind, CollectionProfile
from ragcore.retrieval.ranking import fuse_candidates
from ragcore.retrieval.search import (
    CandidateBackendKind,
    DenseQuery,
    EvaluationRetrievalTarget,
    QdrantCandidateBackend,
)
from ragcore.retrieval.sparse import SparseEncoder

_TOP_K = 10
_CANDIDATE_LIMIT = 40


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description="Evaluate current and ModelForge shadow retrieval")
    value.add_argument("--dataset", type=Path, required=True)
    value.add_argument("--shadow-profile", default="modelforge-rag")
    value.add_argument("--shadow-version", default="m6")
    value.add_argument("--embedding-space-id", type=UUID, required=True)
    value.add_argument("--embedding-space-digest", required=True)
    value.add_argument("--dimensions", type=int, default=1024)
    value.add_argument("--experiment-route")
    value.add_argument("--credential-file", type=Path)
    value.add_argument("--output", type=Path, required=True)
    return value


async def execute(arguments: argparse.Namespace) -> dict[str, object]:
    settings = get_settings()
    dataset = load_dataset(arguments.dataset)
    current_profile = await JsonEmbeddingProfileStore(settings.embedding_profiles_path).get_active()
    if current_profile is None:
        raise RuntimeError("current embedding profile is unavailable")
    shadow_profile = EmbeddingProfile(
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
    current_collection = CollectionProfile(
        kind=CollectionKind.DENSE,
        profile=current_profile.profile,
        version=current_profile.version,
        dimensions=current_profile.dimensions,
        model_digest=current_profile.model_digest,
    )
    shadow_collection = CollectionProfile(
        kind=CollectionKind.DENSE,
        profile=arguments.shadow_profile,
        version=arguments.shadow_version,
        dimensions=arguments.dimensions,
        model_digest=arguments.embedding_space_digest,
        embedding_space_id=arguments.embedding_space_id,
    )
    qdrant = AsyncQdrantClient(
        url=settings.qdrant_url, api_key=settings.qdrant_api_key.get_secret_value()
    )
    http_client = httpx.AsyncClient(follow_redirects=False)
    try:
        current = await _run_target(
            dataset,
            qdrant,
            current_collection,
            OllamaEmbeddingAdapter(current_profile, http_client, base_url=settings.ollama_url),
            EvaluationRetrievalTarget.CURRENT,
            current_collection.collection_name,
        )
        shadow = await _run_target(
            dataset,
            qdrant,
            shadow_collection,
            ModelForgeEmbeddingAdapter(
                shadow_profile,
                http_client,
                base_url=settings.modelforge_base_url,
                credential_file=arguments.credential_file or settings.modelforge_credential_file,
                capability=settings.modelforge_embedding_capability,
                experiment_route=arguments.experiment_route,
            ),
            EvaluationRetrievalTarget.SHADOW,
            shadow_collection.collection_name,
        )
        comparison = _compare(current, shadow)
        payload = {
            "suite": {"id": dataset.id, "revision": dataset.version, "cases": len(dataset.cases)},
            "current": current,
            "shadow": shadow,
            "comparison": comparison,
            "production_cutover_performed": False,
        }
        _write_output(arguments.output, payload)
        return payload
    finally:
        await http_client.aclose()
        await qdrant.close()


async def _run_target(
    dataset: object,
    client: AsyncQdrantClient,
    profile: CollectionProfile,
    embedder: OllamaEmbeddingAdapter | ModelForgeEmbeddingAdapter,
    target: EvaluationRetrievalTarget,
    collection_name: str,
) -> dict[str, object]:
    from ragcore.evaluation.models import EvaluationDataset

    if not isinstance(dataset, EvaluationDataset):
        raise TypeError("dataset is invalid")
    dense = QdrantCandidateBackend(client, CandidateBackendKind.DENSE, target=target)
    sparse = QdrantCandidateBackend(client, CandidateBackendKind.SPARSE, target=target)
    service = CandidateSearchService(dense, sparse)
    sparse_encoder = SparseEncoder()
    results: list[CaseResult] = []
    case_evidence: list[dict[str, object]] = []
    latencies: dict[str, float] = {}
    span_values: dict[str, list[float]] = {}
    errors = 0
    for case in dataset.cases:
        started = time.perf_counter()
        error_code: str | None = None
        ranked_ids: tuple[UUID, ...] = ()
        ranked_scores: list[dict[str, object]] = []
        spans: dict[str, float] = {}
        try:
            workspace_started = time.perf_counter()
            workspace_id = await _workspace_for_case(
                client,
                collection_name
                if target is EvaluationRetrievalTarget.CURRENT
                else profile.collection_name,
                case.expected_chunk_ids,
            )
            spans["workspace_lookup"] = (time.perf_counter() - workspace_started) * 1000
            embedding_started = time.perf_counter()
            if isinstance(embedder, ModelForgeEmbeddingAdapter):
                vectors, embedding_evidence = await embedder.embed_with_evidence(
                    [case.question], query=True
                )
                vector = vectors[0]
                spans.update(
                    {
                        "embedding_preparation": embedding_evidence.preparation_ms,
                        "gateway_round_trip": embedding_evidence.gateway_round_trip_ms,
                        "embedding_response_validation": (
                            embedding_evidence.response_validation_ms
                        ),
                    }
                )
            else:
                vector = (await embedder.embed([case.question], query=True))[0]
            spans["embedding_total"] = (time.perf_counter() - embedding_started) * 1000
            sparse_started = time.perf_counter()
            sparse_query = sparse_encoder.encode_query(case.question)
            spans["sparse_encoding"] = (time.perf_counter() - sparse_started) * 1000
            search = await service.search(
                CandidateSearchRequest(
                    profile=profile,
                    dense_query=DenseQuery(vector),
                    sparse_query=sparse_query,
                    filter_plan=compile_retrieval_filter(
                        AuthorizedRetrievalScope(workspace_id, frozenset(case.requested_space_ids))
                    ),
                    dense_limit=_CANDIDATE_LIMIT,
                    sparse_limit=_CANDIDATE_LIMIT,
                )
            )
            spans["dense_retrieval"] = search.dense.timing.elapsed_ms
            spans["sparse_retrieval"] = search.sparse.timing.elapsed_ms
            fusion_started = time.perf_counter()
            fused = fuse_candidates(search.dense.candidates, search.sparse.candidates)[:_TOP_K]
            spans["fusion"] = (time.perf_counter() - fusion_started) * 1000
            ranked_ids = tuple(item.candidate.provenance.chunk_id for item in fused)
            ranked_scores = [
                {
                    "chunk_id": str(item.candidate.provenance.chunk_id),
                    "document_id": str(item.candidate.provenance.document_id),
                    "score": item.rrf_score,
                }
                for item in fused
            ]
            if search.degraded:
                error_code = "degraded_retrieval"
                errors += 1
        except Exception as error:
            error_code = type(error).__name__
            errors += 1
        latency = (time.perf_counter() - started) * 1000
        spans["total"] = latency
        latencies[case.id] = latency
        for name, value in spans.items():
            span_values.setdefault(name, []).append(value)
        expected = set(case.expected_chunk_ids)
        results.append(
            CaseResult(
                case_id=case.id,
                retrieved_chunk_ids=ranked_ids,
                matched_expected_ids=tuple(sorted(expected & set(ranked_ids), key=str)),
                missing_expected_ids=tuple(sorted(expected - set(ranked_ids), key=str)),
                unexpected_ids=tuple(sorted(set(ranked_ids) - expected, key=str)),
            )
        )
        first = next((rank for rank, item in enumerate(ranked_ids, 1) if item in expected), None)
        case_evidence.append(
            {
                "case_id": case.id,
                "critical": case.critical,
                "ranked_results": ranked_scores,
                "first_relevant_rank": first,
                "latency_ms": latency,
                "latency_breakdown_ms": spans,
                "error": error_code,
            }
        )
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
        started_at=__import__("datetime").datetime.now(__import__("datetime").UTC),
        case_results=tuple(results),
    )
    aggregate = aggregate_metrics(dataset, run, latencies_ms=latencies).overall
    latency_values = sorted(latencies.values())
    return {
        "run_id": str(run.id),
        "target": target.value,
        "collection": profile.collection_name,
        "embedding_space_id": str(profile.embedding_space_id)
        if profile.embedding_space_id
        else "legacy-observed",
        "metrics": {
            "recall_at_5": aggregate.mean_recall_at_5,
            "recall_at_10": aggregate.mean_recall_at_10,
            "mrr": aggregate.mean_reciprocal_rank,
            "ndcg_at_10": aggregate.mean_ndcg_at_10,
        },
        "latency_ms": {"p50": median(latency_values), "p95": _percentile(latency_values, 0.95)},
        "latency_decomposition_ms": {
            name: {"p50": median(values), "p95": _percentile(sorted(values), 0.95)}
            for name, values in sorted(span_values.items())
            if values
        },
        "errors": errors,
        "cases": case_evidence,
    }


async def _workspace_for_case(
    client: AsyncQdrantClient, collection: str, expected_chunk_ids: tuple[UUID, ...]
) -> UUID:
    if not expected_chunk_ids:
        raise RuntimeError("evaluation case has no ground-truth chunk")
    records = await client.retrieve(
        collection_name=collection,
        ids=[str(expected_chunk_ids[0])],
        with_payload=["workspace_id"],
        with_vectors=False,
    )
    if not records or not records[0].payload:
        raise RuntimeError("ground-truth chunk is not in the pinned corpus")
    return UUID(str(records[0].payload["workspace_id"]))


def _compare(current: dict[str, object], shadow: dict[str, object]) -> dict[str, object]:
    current_metrics = current["metrics"]
    shadow_metrics = shadow["metrics"]
    assert isinstance(current_metrics, dict) and isinstance(shadow_metrics, dict)
    deltas = {
        key: float(shadow_metrics[key]) - float(value) for key, value in current_metrics.items()
    }
    current_cases = {
        item["case_id"]: item
        for item in cast(list[dict[str, object]], current["cases"])
    }
    shadow_cases = {
        item["case_id"]: item
        for item in cast(list[dict[str, object]], shadow["cases"])
    }
    counts = {"improved": 0, "unchanged": 0, "regressed": 0}
    critical_regressions = 0
    cases: list[dict[str, object]] = []
    for case_id, before in current_cases.items():
        after = shadow_cases[case_id]
        before_rank = before["first_relevant_rank"]
        after_rank = after["first_relevant_rank"]
        if before_rank is not None and not isinstance(before_rank, int):
            raise TypeError("baseline rank evidence is invalid")
        if after_rank is not None and not isinstance(after_rank, int):
            raise TypeError("shadow rank evidence is invalid")
        before_value = before_rank if before_rank is not None else _TOP_K + 1
        after_value = after_rank if after_rank is not None else _TOP_K + 1
        classification = (
            "improved"
            if after_value < before_value
            else "regressed"
            if after_value > before_value
            else "unchanged"
        )
        counts[classification] += 1
        if classification == "regressed" and bool(before["critical"]):
            critical_regressions += 1
        cases.append(
            {
                "case_id": case_id,
                "classification": classification,
                "first_relevant_rank_before": before_rank,
                "first_relevant_rank_after": after_rank,
                "critical": before["critical"],
            }
        )
    eligible = shadow["errors"] == 0 and critical_regressions == 0 and deltas["recall_at_10"] >= 0
    return {
        "metric_deltas": deltas,
        **counts,
        "critical_regressions": critical_regressions,
        "promotion_eligibility": "eligible" if eligible else "not_eligible",
        "promotion_performed": False,
        "cases": cases,
    }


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
            {
                "suite": result["suite"],
                "current": result["current"],
                "shadow": result["shadow"],
                "comparison": result["comparison"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    run()
