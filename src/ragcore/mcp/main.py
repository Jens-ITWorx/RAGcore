"""MCP server process entrypoint: the composition root for the read-only MCP adapter.

Wires the exact same application-layer services (``SearchService``,
``ContextService``, ``AnswerService``) and authorization inputs REST uses --
no retrieval, ranking or authorization logic is reimplemented here, matching
``build_mcp_server``'s own promise. Runs as its own process/service (same
image, different command; see ``compose.yaml``'s ``mcp`` service), matching
``docs/adr/008-rest-before-mcp.md``'s precedent of keeping this a thin,
independently deployable adapter rather than mounting it inside the FastAPI app.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from uuid import UUID

import httpx
import uvicorn
from mcp.server.mcpserver import MCPServer
from qdrant_client import AsyncQdrantClient
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from ragcore.api.v1.answers.service import AnswerService
from ragcore.api.v1.context.service import ContextService
from ragcore.api.v1.search.service import SearchService
from ragcore.application.audit import AuditEventService
from ragcore.application.identity.credentials import ServiceAccountCredentialService
from ragcore.application.limits import (
    ConcurrencyBudget,
    RateLimiter,
    RateLimitRegistry,
    RateLimitRule,
)
from ragcore.application.models.generation import GenerationProfileRegistry
from ragcore.application.models.selection import EmbeddingSelectionService
from ragcore.application.retrieval.authorization import RetrievalAuthorizationService
from ragcore.config import Settings, get_settings
from ragcore.domain.control import Scope, ServiceAccount
from ragcore.domain.identity import AuthenticatedServiceAccount
from ragcore.infrastructure.database import create_database_engine, create_session_factory
from ragcore.infrastructure.database.audit import SessionScopedAuditEventRepository
from ragcore.infrastructure.database.citations import PostgresCitationRepository
from ragcore.infrastructure.database.content import PostgresDocumentRepository
from ragcore.infrastructure.database.control import ControlPlaneRepository
from ragcore.infrastructure.database.identity.repository import PostgresCredentialRepository
from ragcore.infrastructure.database.models.generation.repository import (
    PostgresGenerationProfileStore,
)
from ragcore.infrastructure.database.profiles import PostgresEmbeddingSelectionStore
from ragcore.infrastructure.models.answer_generator import OllamaAnswerGenerator
from ragcore.infrastructure.models.embedding_factory import create_embedding_adapter_factory
from ragcore.infrastructure.models.persistence import JsonEmbeddingProfileStore
from ragcore.infrastructure.models.selection_verifier import (
    CompositeEmbeddingSelectionVerifier,
    ModelForgeRouteSelectionVerifier,
)
from ragcore.infrastructure.qdrant.selection_verifier import QdrantEmbeddingSelectionVerifier
from ragcore.infrastructure.retrieval.production_executor import (
    PostgresDocumentTitleLookup,
    ProductionContextExecutor,
    ProductionSearchExecutor,
    RetrievalPipeline,
)
from ragcore.mcp.ingress import LISTEN_HOST, create_mcp_asgi_app
from ragcore.mcp.server import MCPDependencies, build_mcp_server
from ragcore.platform.logging import configure_logging
from ragcore.platform.telemetry import TelemetryHandle, configure_telemetry
from ragcore.web.query_lab.dependencies import ControlPlaneAuthorizationInputsProvider

logger = logging.getLogger(__name__)

# V1 baseline defaults, mirroring ragcore.main's own REST rate limits --
# "same limits apply" per MCPDependencies.rate_limiter's own docstring.
_DEFAULT_MCP_RATE_LIMIT_RULES: dict[str, RateLimitRule] = {
    "mcp:rag_search": RateLimitRule(max_requests=60, window_seconds=60.0),
    "mcp:rag_get_context": RateLimitRule(max_requests=60, window_seconds=60.0),
    "mcp:rag_answer": RateLimitRule(max_requests=20, window_seconds=60.0),
    "mcp:rag_list_spaces": RateLimitRule(max_requests=60, window_seconds=60.0),
    "mcp:rag_get_document": RateLimitRule(max_requests=60, window_seconds=60.0),
    "mcp:rag_get_citation": RateLimitRule(max_requests=60, window_seconds=60.0),
}


class _SessionScopedCredentialService:
    """Open-and-verify-per-call wrapper around ``ServiceAccountCredentialService``.

    That class takes an already-open transactional session -- the right shape
    for a REST request that already has one via FastAPI ``Depends``, but this
    is a process-lifetime MCP server with no such request scope. Mirrors
    ``SessionScopedAuditEventRepository``'s own "session_factory in, open a
    session per call" shape.
    """

    def __init__(self, session_factory: async_sessionmaker[AsyncSession], pepper: str) -> None:
        self._session_factory = session_factory
        self._pepper = pepper

    async def authenticate(
        self, token: str, *, required_scopes: Iterable[Scope] = ()
    ) -> AuthenticatedServiceAccount | None:
        async with self._session_factory() as session:
            control_repository = ControlPlaneRepository(session)

            async def load_service_account(service_account_id: UUID) -> ServiceAccount | None:
                return await control_repository.get_service_account_by_id(service_account_id)

            service = ServiceAccountCredentialService(
                PostgresCredentialRepository(session), self._pepper, load_service_account
            )
            return await service.authenticate(token, required_scopes=required_scopes)


def _configured_secrets(settings: Settings) -> tuple[str, ...]:
    return (
        settings.secret_key.get_secret_value(),
        settings.api_token_pepper.get_secret_value(),
        settings.qdrant_api_key.get_secret_value(),
    )


def build_dependencies(
    settings: Settings,
    *,
    engine: AsyncEngine,
    qdrant_client: AsyncQdrantClient,
    http_client: httpx.AsyncClient,
    telemetry: TelemetryHandle,
    embedding_selection_service: EmbeddingSelectionService | None = None,
) -> MCPDependencies:
    """Wire every real dependency the MCP adapter needs -- the same
    application services and authorization inputs REST uses."""

    session_factory = create_session_factory(engine)
    embedding_profile_store = JsonEmbeddingProfileStore(settings.embedding_profiles_path)
    model_concurrency_budget = ConcurrencyBudget(
        name="model_calls",
        max_concurrent=settings.model_max_concurrent_calls,
        max_queued=settings.model_max_queued_calls,
    )
    embedding_adapter_factory = create_embedding_adapter_factory(
        settings=settings,
        http_client=http_client,
        concurrency_budget=model_concurrency_budget,
        metrics=telemetry.metrics,
    )
    selection_service = embedding_selection_service or EmbeddingSelectionService(
        profiles=embedding_profile_store,
        selections=PostgresEmbeddingSelectionStore(session_factory),
        verifier=CompositeEmbeddingSelectionVerifier(
            ModelForgeRouteSelectionVerifier(embedding_adapter_factory),
            QdrantEmbeddingSelectionVerifier(qdrant_client),
        ),
    )
    retrieval_pipeline = RetrievalPipeline(
        qdrant_client=qdrant_client,
        # PostgreSQL decides which document versions may be cited (M11-07).
        searchable_versions=PostgresDocumentRepository(session_factory),
        embedding_profile_store=embedding_profile_store,
        embedding_adapter_factory=embedding_adapter_factory,
        embedding_selection_resolver=selection_service,
        metrics=telemetry.metrics,
    )
    retrieval_authorization = RetrievalAuthorizationService()
    authorization_inputs = ControlPlaneAuthorizationInputsProvider(session_factory)
    generation_profile_registry = GenerationProfileRegistry(
        PostgresGenerationProfileStore(session_factory)
    )

    async def bootstrap_selection() -> object:
        return await selection_service.bootstrap(
            initial_experiment_route_key=settings.modelforge_embedding_experiment_route
        )

    return MCPDependencies(
        search_application=SearchService(
            authorization=retrieval_authorization,
            inputs=authorization_inputs,
            executor=ProductionSearchExecutor(
                retrieval_pipeline, PostgresDocumentTitleLookup(session_factory)
            ),
        ),
        context_application=ContextService(
            authorization=retrieval_authorization,
            inputs=authorization_inputs,
            executor=ProductionContextExecutor(retrieval_pipeline, qdrant_client),
            metrics=telemetry.metrics,
        ),
        answer_application=AnswerService(
            authorization=retrieval_authorization,
            inputs=authorization_inputs,
            context_executor=ProductionContextExecutor(retrieval_pipeline, qdrant_client),
            generator=OllamaAnswerGenerator(
                generation_profile_registry,
                http_client,
                base_url=settings.ollama_url,
                concurrency_budget=model_concurrency_budget,
                metrics=telemetry.metrics,
            ),
        ),
        authorization_inputs=authorization_inputs,
        credential_service=_SessionScopedCredentialService(
            session_factory, settings.api_token_pepper.get_secret_value()
        ),
        citation_repository=PostgresCitationRepository(session_factory),
        document_repository=PostgresDocumentRepository(session_factory),
        rate_limiter=RateLimiter(
            registry=RateLimitRegistry(
                default_rules=_DEFAULT_MCP_RATE_LIMIT_RULES,
                audit=AuditEventService(SessionScopedAuditEventRepository(session_factory)),
            )
        ),
        bootstrap_embedding_selection=bootstrap_selection,
    )


def build_server(settings: Settings) -> MCPServer:
    telemetry = configure_telemetry(settings, service_name="ragcore-mcp")
    engine = create_database_engine(settings)
    qdrant_client = AsyncQdrantClient(
        url=settings.qdrant_url, api_key=settings.qdrant_api_key.get_secret_value()
    )
    http_client = httpx.AsyncClient(follow_redirects=False)
    deps = build_dependencies(
        settings,
        engine=engine,
        qdrant_client=qdrant_client,
        http_client=http_client,
        telemetry=telemetry,
    )

    @asynccontextmanager
    async def lifespan(server: MCPServer) -> AsyncIterator[None]:
        if deps.bootstrap_embedding_selection is not None:
            await deps.bootstrap_embedding_selection()
        logger.info("mcp_started")
        try:
            yield
        finally:
            telemetry.shutdown()
            await http_client.aclose()
            await qdrant_client.close()
            await engine.dispose()
            logger.info("mcp_stopped")

    return build_mcp_server(deps, lifespan=lifespan)


def run() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, _configured_secrets(settings))
    server = build_server(settings)
    # Not ``server.run``: that starts uvicorn with its default proxy-header
    # trust. Forwarding headers are interpreted only inside the explicit
    # ingress boundary, for the configured proxy (see ragcore.mcp.ingress).
    app = create_mcp_asgi_app(server, trusted_proxy_ips=settings.trusted_proxy_ips)
    uvicorn.run(
        app,
        host=LISTEN_HOST,
        port=settings.mcp_port,
        proxy_headers=False,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    run()
