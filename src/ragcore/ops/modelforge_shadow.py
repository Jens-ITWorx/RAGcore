"""Operator-only ModelForge shadow migration command.

This command can create/write only the explicitly named shadow collection. It
does not expose an alias activation or production cutover operation.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from typing import cast
from uuid import UUID

import httpx
from qdrant_client import AsyncQdrantClient

from ragcore.application.indexes.ports import DerivedIndexStore
from ragcore.application.indexes.shadow_migration import (
    ShadowEmbeddingMigrationService,
    ShadowMigrationCheckpoint,
    ShadowPreflight,
)
from ragcore.config import get_settings
from ragcore.domain.control import DataPolicy
from ragcore.domain.models import EmbeddingProfile, EmbeddingProvider
from ragcore.infrastructure.database import create_database_engine, create_session_factory
from ragcore.infrastructure.database.content import PostgresDocumentRepository
from ragcore.infrastructure.indexes.authoritative_source import ProductionAuthoritativeIndexSource
from ragcore.infrastructure.indexes.shadow_checkpoint import JsonShadowCheckpointStore
from ragcore.infrastructure.models import ModelForgeEmbeddingAdapter
from ragcore.infrastructure.qdrant.models import CollectionKind, CollectionProfile
from ragcore.infrastructure.qdrant.rebuild import QdrantRebuildStore

_CHILD_ROLE = "child"


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description="Build an isolated ModelForge shadow index")
    value.add_argument("operation", choices=("run", "status", "cancel"))
    value.add_argument("--migration-id", type=UUID, required=True)
    value.add_argument("--embedding-space-id", type=UUID)
    value.add_argument("--embedding-space-digest")
    value.add_argument("--source-index")
    value.add_argument("--source-alias")
    value.add_argument("--target-profile", default="modelforge-rag")
    value.add_argument("--target-version", default="m6")
    value.add_argument("--dimensions", type=int, default=1024)
    value.add_argument("--batch-size", type=int, default=32)
    value.add_argument("--storage-preflight-confirmed", action="store_true")
    value.add_argument("--experiment-route")
    value.add_argument("--credential-file", type=Path)
    return value


async def execute(arguments: argparse.Namespace) -> dict[str, object]:
    settings = get_settings()
    checkpoints = JsonShadowCheckpointStore(settings.model_state_root / "shadow_migrations")
    if arguments.operation == "status":
        item = await checkpoints.load(arguments.migration_id)
        return _safe_checkpoint(item)
    if arguments.operation == "cancel":
        # Store-only cancellation is intentionally race-safe: the migration
        # process reloads this checkpoint after every completed Qdrant batch.
        from dataclasses import replace

        item = await checkpoints.load(arguments.migration_id)
        if item is None:
            raise RuntimeError("migration checkpoint does not exist")
        item = replace(item, cancel_requested=True)
        await checkpoints.save(item)
        return _safe_checkpoint(item)
    if not all(
        (
            arguments.embedding_space_id,
            arguments.embedding_space_digest,
            arguments.source_index,
            arguments.source_alias,
        )
    ):
        raise ValueError("run requires embedding space ID/digest, source index and source alias")
    digest = str(arguments.embedding_space_digest)
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError("embedding-space digest must be lowercase SHA-256")
    engine = create_database_engine(settings, pool_size=1)
    qdrant = AsyncQdrantClient(
        url=settings.qdrant_url, api_key=settings.qdrant_api_key.get_secret_value()
    )
    embedding_http = httpx.AsyncClient(follow_redirects=False)
    try:
        documents = PostgresDocumentRepository(create_session_factory(engine))
        total, corpus_revision = await _corpus_identity(documents)
        embedding_profile = EmbeddingProfile(
            id=arguments.embedding_space_id, profile=arguments.target_profile,
            version=arguments.target_version, provider=EmbeddingProvider.MODELFORGE,
            model_identifier=settings.modelforge_embedding_capability, model_digest=digest,
            dimensions=arguments.dimensions, context_limit=8192, tokenizer="capability-managed",
            data_policy=DataPolicy.LOCAL_ONLY, max_batch_size=arguments.batch_size,
            document_prefix="", query_prefix="", embedding_space_id=arguments.embedding_space_id,
        )
        collection = CollectionProfile(
            kind=CollectionKind.DENSE, profile=arguments.target_profile,
            version=arguments.target_version, dimensions=arguments.dimensions,
            model_digest=digest, embedding_space_id=arguments.embedding_space_id,
        )
        embedder = ModelForgeEmbeddingAdapter(
            embedding_profile, embedding_http, base_url=settings.modelforge_base_url,
            credential_file=arguments.credential_file or settings.modelforge_credential_file,
            capability=settings.modelforge_embedding_capability,
            experiment_route=arguments.experiment_route,
        )
        source = ProductionAuthoritativeIndexSource(
            document_repository=documents, embedding_profile=embedding_profile,
            embedding_http_client=embedding_http, embedding_base_url=settings.modelforge_base_url,
            embedding_adapter=embedder, batch_size=arguments.batch_size,
        )
        qdrant_store = QdrantRebuildStore(qdrant)
        checkpoint = ShadowMigrationCheckpoint(
            migration_id=arguments.migration_id, source_index=arguments.source_index,
            target_index=collection.collection_name, source_embedding_space="legacy-observed",
            target_embedding_space_id=arguments.embedding_space_id,
            corpus_revision=corpus_revision, total_chunks=total,
        )

        async def preflight() -> ShadowPreflight:
            alias = await qdrant_store.current_alias_target(arguments.source_alias)
            try:
                await qdrant.get_collection(arguments.source_index)
                qdrant_ok = True
            except Exception:
                qdrant_ok = False
            existing = await checkpoints.load(arguments.migration_id)
            target_conflict_free = existing is not None or not await qdrant.collection_exists(
                collection.collection_name
            )
            gateway_ok = False
            try:
                await embedder.embed(["ModelForge capability preflight"])
                gateway_ok = True
            except Exception:
                gateway_ok = False
            return ShadowPreflight(
                production_healthy=qdrant_ok and alias == arguments.source_index,
                source_available=total > 0, modelforge_healthy=gateway_ok,
                credential_valid=gateway_ok, embedding_space_matches=gateway_ok,
                dimension_matches=gateway_ok, distance_metric_matches=True,
                qdrant_reachable=qdrant_ok,
                storage_sufficient=arguments.storage_preflight_confirmed,
                target_conflict_free=target_conflict_free,
            )

        result = await ShadowEmbeddingMigrationService(
            cast(DerivedIndexStore, qdrant_store), checkpoints, batch_size=arguments.batch_size,
            retryable=lambda error: isinstance(error, (TimeoutError, httpx.TransportError)),
        ).run(checkpoint, collection, source, preflight)
        return _safe_checkpoint(result)
    finally:
        await embedding_http.aclose()
        await qdrant.close()
        await engine.dispose()


async def _corpus_identity(
    documents: PostgresDocumentRepository,
) -> tuple[int, str]:
    digest = hashlib.sha256()
    total = 0
    async for record in documents.iter_published_content():
        if record.metadata.get("role") != _CHILD_ROLE:
            continue
        digest.update(str(record.chunk_id).encode("ascii"))
        digest.update(hashlib.sha256(record.content.encode("utf-8")).digest())
        total += 1
    return total, digest.hexdigest()


def _safe_checkpoint(item: ShadowMigrationCheckpoint | None) -> dict[str, object]:
    if item is None:
        return {"status": "not_found"}
    duration = item.duration_seconds
    return {
        "migration_id": str(item.migration_id), "status": item.status.value,
        "source_index": item.source_index, "target_index": item.target_index,
        "target_embedding_space_id": str(item.target_embedding_space_id),
        "corpus_revision": item.corpus_revision, "total_chunks": item.total_chunks,
        "completed_chunks": item.completed_chunks, "failed_chunks": item.failed_chunks,
        "retried_chunks": item.retried_chunks, "request_batches": item.request_batches,
        "duration_seconds": duration,
        "vectors_per_second": item.completed_chunks / duration if duration > 0 else None,
        "cancel_requested": item.cancel_requested, "validation": dict(item.validation),
    }


def run() -> None:
    # Output is deliberately bounded operational evidence and never includes
    # credentials, queries, chunk text, vectors or document payloads.
    print(json.dumps(asyncio.run(execute(parser().parse_args())), sort_keys=True))


if __name__ == "__main__":
    run()
