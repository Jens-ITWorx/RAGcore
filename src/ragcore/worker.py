"""Worker process entrypoint and PostgreSQL job loop."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import socket
from collections.abc import Mapping
from typing import cast

import httpx
from qdrant_client import AsyncQdrantClient

from ragcore.application.audit import AuditEventService
from ragcore.application.indexes import DerivedIndexStore, IndexBuildService
from ragcore.application.indexes.rebuild_job import (
    INDEX_REBUILD_OPERATION,
    IndexRebuildJobHandler,
)
from ragcore.application.jobs import JobHandler, JobService, run_worker_pool
from ragcore.application.limits import ConcurrencyBudget
from ragcore.application.models.bootstrap import (
    EmbeddingBootstrapError,
    EmbeddingBootstrapRequest,
    ensure_embedding_profile,
)
from ragcore.application.models.registry import EmbeddingProfileRegistry
from ragcore.application.models.selection import EmbeddingSelectionService
from ragcore.application.sources.scheduler import SourceSyncScheduler
from ragcore.config import Settings, get_settings
from ragcore.domain.models import EmbeddingProfile, EmbeddingProvider
from ragcore.infrastructure.blob import FilesystemBlobStorage
from ragcore.infrastructure.database import create_database_engine, create_session_factory
from ragcore.infrastructure.database.audit import SessionScopedAuditEventRepository
from ragcore.infrastructure.database.content import PostgresDocumentRepository
from ragcore.infrastructure.database.indexes import PostgresIndexOperationStore
from ragcore.infrastructure.database.jobs import PostgresJobRepository
from ragcore.infrastructure.database.profiles import PostgresEmbeddingSelectionStore
from ragcore.infrastructure.database.sources import PostgresSourceRegistry
from ragcore.infrastructure.indexes import ProductionAuthoritativeIndexSource
from ragcore.infrastructure.indexes.collections import collection_profile_for
from ragcore.infrastructure.ingestion import SourceSyncHandler, build_ingest_upload_handler
from ragcore.infrastructure.models.embedding_factory import create_embedding_adapter_factory
from ragcore.infrastructure.models.persistence import JsonEmbeddingProfileStore
from ragcore.infrastructure.models.selection_verifier import (
    CompositeEmbeddingSelectionVerifier,
    ModelForgeRouteSelectionVerifier,
)
from ragcore.infrastructure.qdrant.rebuild import QdrantRebuildStore
from ragcore.infrastructure.qdrant.selection_verifier import QdrantEmbeddingSelectionVerifier
from ragcore.infrastructure.qdrant.smoke import QdrantGoldenSmoke
from ragcore.platform.logging import configure_logging
from ragcore.platform.telemetry import configure_telemetry


def _embedding_bootstrap_request(settings: Settings) -> EmbeddingBootstrapRequest | None:
    if settings.bootstrap_embedding_provider is None or settings.bootstrap_embedding_model is None:
        return None
    return EmbeddingBootstrapRequest(
        provider=EmbeddingProvider(settings.bootstrap_embedding_provider),
        model_identifier=settings.bootstrap_embedding_model,
        base_url=settings.ollama_url,
    )


def _configured_secrets(settings: Settings) -> tuple[str, ...]:
    """Return all configured secret material for worker log redaction."""

    return (
        settings.secret_key.get_secret_value(),
        settings.api_token_pepper.get_secret_value(),
        settings.qdrant_api_key.get_secret_value(),
    )


async def serve(handlers: Mapping[str, JobHandler] | None = None) -> None:
    """Run the job loop. ``handlers=None`` (the ``run()`` entrypoint's default)
    wires the real production handlers; pass an explicit mapping (including
    ``{}``) to override that, as tests do.
    """

    settings = get_settings()
    configure_logging(settings.log_level, _configured_secrets(settings))
    settings.ensure_runtime_directories()
    settings.verify_runtime_directories_writable()
    telemetry = configure_telemetry(settings, service_name="ragcore-worker")
    logger = logging.getLogger(__name__)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    # One connection per claim loop, plus headroom for the short sessions
    # running beside them.
    engine = create_database_engine(settings, pool_size=settings.worker_concurrency)
    session_factory = create_session_factory(engine)
    repository = PostgresJobRepository(session_factory)
    # Built unconditionally: the sync scheduler below needs it whether or not
    # this process also builds the default handler set.
    source_registry = PostgresSourceRegistry(session_factory)
    embedding_client: httpx.AsyncClient | None = None
    qdrant_client: AsyncQdrantClient | None = None
    if handlers is None:
        embedding_client = httpx.AsyncClient(follow_redirects=False)
        qdrant_client = AsyncQdrantClient(
            url=settings.qdrant_url, api_key=settings.qdrant_api_key.get_secret_value()
        )
        embedding_profile_store = JsonEmbeddingProfileStore(settings.embedding_profiles_path)
        embedding_concurrency_budget = ConcurrencyBudget(
            name="model_calls",
            max_concurrent=settings.model_max_concurrent_calls,
            max_queued=settings.model_max_queued_calls,
        )
        selection_probe_factory = create_embedding_adapter_factory(
            settings=settings,
            http_client=embedding_client,
            concurrency_budget=embedding_concurrency_budget,
            metrics=telemetry.metrics,
        )
        embedding_selection_service = EmbeddingSelectionService(
            profiles=embedding_profile_store,
            selections=PostgresEmbeddingSelectionStore(session_factory),
            verifier=CompositeEmbeddingSelectionVerifier(
                ModelForgeRouteSelectionVerifier(selection_probe_factory),
                QdrantEmbeddingSelectionVerifier(qdrant_client),
            ),
        )
        if settings.automatic_embedding_bootstrap_enabled:
            try:
                await ensure_embedding_profile(
                    EmbeddingProfileRegistry(embedding_profile_store),
                    _embedding_bootstrap_request(settings),
                    http_client=embedding_client,
                )
            except EmbeddingBootstrapError:
                logger.exception("embedding_profile_bootstrap_failed")
            try:
                await embedding_selection_service.bootstrap(
                    initial_experiment_route_key=settings.modelforge_embedding_experiment_route
                )
            except Exception:
                logger.exception("embedding_selection_bootstrap_failed")
        else:
            logger.info("embedding_operator_initialization_required")
        document_repository = PostgresDocumentRepository(session_factory)
        rebuild_http_client = embedding_client
        rebuild_adapter_factory = selection_probe_factory

        def rebuild_source(profile: EmbeddingProfile) -> ProductionAuthoritativeIndexSource:
            # The candidate's own adapter (Ollama or ModelForge), under the
            # same model-call budget as ingest.
            return ProductionAuthoritativeIndexSource(
                document_repository=document_repository,
                embedding_profile=profile,
                embedding_http_client=rebuild_http_client,
                embedding_base_url=settings.ollama_url,
                embedding_adapter=rebuild_adapter_factory(profile),
            )

        handlers = {
            "ingest_upload": build_ingest_upload_handler(
                settings=settings,
                document_repository=document_repository,
                source_registry=source_registry,
                security_audit=AuditEventService(
                    SessionScopedAuditEventRepository(session_factory)
                ),
                embedding_http_client=embedding_client,
                qdrant_store=QdrantRebuildStore(qdrant_client),
                embedding_concurrency_budget=embedding_concurrency_budget,
                embedding_selection_resolver=embedding_selection_service,
            ),
            # Connector-backed sources (folder/Git) are reconciled here; every
            # new or changed item becomes an ingest_upload job above.
            "sync_source": SourceSyncHandler(
                registry=source_registry,
                documents=document_repository,
                blob_storage=FilesystemBlobStorage(settings.blob_root),
                jobs=JobService(repository),
                # The only place the worker learns which server-side paths an
                # operator ever intended it to read. Empty means no
                # filesystem-backed source syncs at all.
                allowed_roots=settings.source_roots,
            ),
            # Operator-started authoritative shadow rebuild: builds and
            # verifies a new collection, never switches what search reads.
            INDEX_REBUILD_OPERATION: IndexRebuildJobHandler(
                profiles=embedding_profile_store,
                selection=embedding_selection_service,
                builder=IndexBuildService(
                    cast(DerivedIndexStore, QdrantRebuildStore(qdrant_client)),
                    PostgresIndexOperationStore(session_factory),
                ),
                source_for=rebuild_source,
                smoke=QdrantGoldenSmoke(qdrant_client),
                collection_for=collection_profile_for,
            ),
        }
    # Host and pid, not id(stop): the worker id is written into every lease
    # and attempt row, and an operator looking at a stuck job needs to know
    # which process on which machine is holding it. A memory address answers
    # neither, and repeats across restarts.
    prefix = f"{socket.gethostname()}-{os.getpid()}"
    logger.info(
        "worker_started",
        extra={"worker_id_prefix": prefix, "concurrency": settings.worker_concurrency},
    )
    # The scheduler only enqueues; the claim loops beside it do the work. It
    # runs in every replica on purpose -- the job key it derives from a
    # source's own due moment is identical across replicas, so the queue's
    # uniqueness collapses the duplicates and no leader election is needed.
    scheduler = SourceSyncScheduler(source_registry, JobService(repository))
    try:
        await asyncio.gather(
            run_worker_pool(
                repository,
                handlers,
                stop=stop,
                concurrency=settings.worker_concurrency,
                worker_id_prefix=prefix,
                metrics=telemetry.metrics,
            ),
            scheduler.run(stop, interval_seconds=settings.sync_scheduler_interval_seconds),
        )
    finally:
        telemetry.shutdown()
        await engine.dispose()
        if embedding_client is not None:
            await embedding_client.aclose()
        if qdrant_client is not None:
            await qdrant_client.close()
        logger.info("worker_stopped")


def run() -> None:
    asyncio.run(serve())


if __name__ == "__main__":
    run()
