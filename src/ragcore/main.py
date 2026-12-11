"""RAGCore ASGI application."""

import contextlib
import hashlib
import logging
import mimetypes
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import cast
from uuid import NAMESPACE_URL, uuid5

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from qdrant_client import AsyncQdrantClient
from starlette.types import Scope

from ragcore import __version__
from ragcore.api.health import create_health_router
from ragcore.api.middleware import RateLimitMiddleware, TelemetryMiddleware
from ragcore.api.v1.answers import router as answers_router
from ragcore.api.v1.answers.service import AnswerService
from ragcore.api.v1.context import router as context_router
from ragcore.api.v1.context.service import ContextService
from ragcore.api.v1.control import router as control_router
from ragcore.api.v1.control.dependencies import ControlAPIProblem
from ragcore.api.v1.control.routes import _problem
from ragcore.api.v1.documents import router as documents_router
from ragcore.api.v1.jobs import router as jobs_router
from ragcore.api.v1.search import router as search_router
from ragcore.api.v1.search.presentation import CitationPresenter
from ragcore.api.v1.search.service import SearchService
from ragcore.api.v1.uploads import router as uploads_router
from ragcore.application.audit import AuditEventService
from ragcore.application.auth import SessionService, SignedTokenCodec
from ragcore.application.authorization import AuthorizationService
from ragcore.application.indexes import DerivedIndexStore, IndexBuildService
from ragcore.application.indexes.rebuild_job import CollectionInspector, IndexRebuildService
from ragcore.application.jobs import JobService
from ragcore.application.limits import (
    ConcurrencyBudget,
    RateLimiter,
    RateLimitRegistry,
    RateLimitRule,
)
from ragcore.application.models.bootstrap import (
    EmbeddingBootstrapError,
    EmbeddingBootstrapRequest,
    ensure_embedding_profile,
)
from ragcore.application.models.generation import (
    DuplicateGenerationProfileError,
    GenerationProfileNotFoundError,
    GenerationProfileRegistry,
)
from ragcore.application.models.registry import EmbeddingProfileRegistry
from ragcore.application.models.selection import EmbeddingSelectionService
from ragcore.application.profiles import ProfileActivationService
from ragcore.application.retrieval.authorization import RetrievalAuthorizationService
from ragcore.config import Settings, get_settings
from ragcore.domain.control import DataPolicy, Role
from ragcore.domain.models import EmbeddingProvider, GenerationProfile, GenerationProvider
from ragcore.infrastructure.auth import AuthentikOidcProvider, OidcClientConfig
from ragcore.infrastructure.database import create_database_engine, create_session_factory
from ragcore.infrastructure.database.audit import SessionScopedAuditEventRepository
from ragcore.infrastructure.database.content import PostgresDocumentRepository
from ragcore.infrastructure.database.indexes import PostgresIndexOperationStore
from ragcore.infrastructure.database.jobs import PostgresJobRepository
from ragcore.infrastructure.database.models.generation.repository import (
    PostgresGenerationProfileStore,
)
from ragcore.infrastructure.database.profiles import (
    PostgresActivationDecisionStore,
    PostgresEmbeddingSelectionStore,
)
from ragcore.infrastructure.health import ReadinessChecker, create_readiness_checker
from ragcore.infrastructure.indexes.collections import collection_profile_for
from ragcore.infrastructure.models.answer_generator import OllamaAnswerGenerator
from ragcore.infrastructure.models.embedding_factory import create_embedding_adapter_factory
from ragcore.infrastructure.models.persistence import JsonEmbeddingProfileStore
from ragcore.infrastructure.models.selection_verifier import (
    CompositeEmbeddingSelectionVerifier,
    ModelForgeRouteSelectionVerifier,
)
from ragcore.infrastructure.qdrant.rebuild import QdrantRebuildStore
from ragcore.infrastructure.qdrant.selection_verifier import QdrantEmbeddingSelectionVerifier
from ragcore.infrastructure.retrieval.citations import (
    PostgresCitationDetailLookup,
    TimeBoundedCitationDetailLookup,
)
from ragcore.infrastructure.retrieval.production_executor import (
    PostgresDocumentTitleLookup,
    ProductionContextExecutor,
    ProductionSearchExecutor,
    RetrievalPipeline,
)
from ragcore.platform.logging import RequestCorrelationMiddleware, configure_logging
from ragcore.platform.telemetry import configure_telemetry
from ragcore.web import router as admin_router
from ragcore.web.answer.dependencies import ControlPlaneAnswerDirectory
from ragcore.web.answer.workspace import AnswerWorkspaceService
from ragcore.web.auth import SessionAuthenticationMiddleware
from ragcore.web.auth import router as auth_router
from ragcore.web.auth.navigation import sign_in_redirect
from ragcore.web.query_lab.dependencies import ControlPlaneAuthorizationInputsProvider
from ragcore.web.query_lab.executor import PipelineQueryLabExecutor
from ragcore.web.query_lab.service import QueryLabService

mimetypes.add_type("font/woff2", ".woff2")


class NoCacheStaticFiles(StaticFiles):
    """Static files without implicit browser caching.

    Starlette's ``StaticFiles`` sends ``Last-Modified``/``ETag`` but no
    ``Cache-Control``, which lets browsers apply RFC 7234 heuristic caching
    (commonly ~10% of a file's age) -- a redeploy can then stay invisible in
    an already-open browser for a while. ``no-cache`` forces revalidation on
    every request; the ETag still makes an unchanged file a cheap 304.
    """

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


# No generation-profile registry entry exists anywhere yet -- pin one
# explicit, versioned profile against a model already pulled in the
# deployed Ollama instance rather than requiring a separate manual
# registration step before /v1/answers can ever produce a real answer.
DEFAULT_ANSWER_GENERATION_PROFILE = GenerationProfile(
    id=uuid5(NAMESPACE_URL, "ragcore:answers:generation-profile:answer-local-balanced/v1"),
    profile="answer-local-balanced",
    version="v1",
    provider=GenerationProvider.OLLAMA,
    model_identifier="qwen3.5:4b",
    model_digest="2a654d98e6fba55d452b7043684e9b57a947e393bbffa62485a7aac05ee4eefd",
    context_limit=8_192,
    max_output_tokens=1_024,
    temperature=0.2,
    data_policy=DataPolicy.LOCAL_ONLY,
)


async def _ensure_generation_profile(registry: GenerationProfileRegistry) -> None:
    """Idempotently register+activate the default profile if none is active yet.

    Safe to call on every startup: if a profile is already active (this one,
    or one an operator registered and activated by hand), this is a no-op.
    """

    try:
        await registry.active()
        return
    except GenerationProfileNotFoundError:
        pass
    with contextlib.suppress(DuplicateGenerationProfileError):
        await registry.register(DEFAULT_ANSWER_GENERATION_PROFILE)
    await registry.activate(DEFAULT_ANSWER_GENERATION_PROFILE.id)


# V1 baseline defaults: generous enough not to interfere with normal use, but
# real bounds instead of the previously-unconnected unlimited default. An
# operator can tighten or loosen any of these per-subject via
# ``RateLimitRegistry.set_override`` without a code change.
_DEFAULT_RATE_LIMIT_RULES: dict[str, RateLimitRule] = {
    "auth_login": RateLimitRule(max_requests=10, window_seconds=60.0),
    "auth_callback": RateLimitRule(max_requests=10, window_seconds=60.0),
    "issue_credential": RateLimitRule(max_requests=5, window_seconds=60.0),
    "upload": RateLimitRule(max_requests=20, window_seconds=60.0),
    "search": RateLimitRule(max_requests=60, window_seconds=60.0),
    "context": RateLimitRule(max_requests=60, window_seconds=60.0),
    "answers": RateLimitRule(max_requests=20, window_seconds=60.0),
    "query_lab": RateLimitRule(max_requests=30, window_seconds=60.0),
}

# Route (Starlette route ``name``, which FastAPI defaults to the endpoint
# function's own name) -> canonical rate-limited operation. Two routes never
# share an operation here, but the mapping (not the route) is what the
# limiter keys on, so that stays possible without weakening any existing rule.
_ROUTE_OPERATIONS: dict[str, str] = {
    "login": "auth_login",
    "auth_callback": "auth_callback",
    "issue_application_credential": "issue_credential",
    "create_upload": "upload",
    "search": "search",
    "context": "context",
    "answers": "answers",
    "run_query": "query_lab",
}


def _embedding_bootstrap_request(settings: Settings) -> EmbeddingBootstrapRequest | None:
    if settings.bootstrap_embedding_provider is None or settings.bootstrap_embedding_model is None:
        return None
    return EmbeddingBootstrapRequest(
        provider=EmbeddingProvider(settings.bootstrap_embedding_provider),
        model_identifier=settings.bootstrap_embedding_model,
        base_url=settings.ollama_url,
    )


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    try:
        settings.ensure_runtime_directories()
        settings.verify_runtime_directories_writable()
    except OSError:
        if settings.env in {"rc", "production"}:
            logging.getLogger(__name__).exception("runtime_storage_unavailable")
            raise
        logging.getLogger(__name__).warning(
            "runtime_storage_unavailable",
            extra={"event": "runtime_storage_unavailable"},
        )
    await _ensure_generation_profile(application.state.generation_profile_registry)
    if settings.automatic_embedding_bootstrap_enabled:
        try:
            await ensure_embedding_profile(
                application.state.embedding_profile_registry,
                _embedding_bootstrap_request(settings),
                http_client=application.state.query_lab_http_client,
            )
        except EmbeddingBootstrapError:
            logging.getLogger(__name__).exception("embedding_profile_bootstrap_failed")
        try:
            await application.state.embedding_selection_service.bootstrap(
                initial_experiment_route_key=settings.modelforge_embedding_experiment_route
            )
        except Exception:
            # Queries fail closed on an unavailable/uninitialized durable selection.
            # Keep health and operator diagnostics reachable while dependencies recover.
            logging.getLogger(__name__).exception("embedding_selection_bootstrap_failed")
    else:
        logging.getLogger(__name__).info("embedding_operator_initialization_required")
    logging.getLogger(__name__).info("ragcore_started environment=%s", settings.env)
    yield
    application.state.telemetry.shutdown()
    await application.state.database_engine.dispose()
    await application.state.qdrant_client.close()
    await application.state.query_lab_http_client.aclose()
    auth_http_client = getattr(application.state, "auth_http_client", None)
    if auth_http_client is not None:
        await auth_http_client.aclose()
    logging.getLogger(__name__).info("ragcore_stopped")


def create_app(
    readiness_checker: ReadinessChecker | None = None,
    *,
    model_http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Build the application.

    ``model_http_client`` is the one HTTP client every model call (query
    embedding, generation) goes through; production leaves it ``None`` (a real
    client to the configured Ollama endpoint). System tests pass a client with a
    deterministic transport so the full HTTP -> job -> worker -> index -> HTTP
    search path can be proven without an external model runtime.
    """

    settings = get_settings()
    configure_logging(
        settings.log_level,
        secrets=(
            settings.secret_key.get_secret_value(),
            settings.api_token_pepper.get_secret_value(),
            settings.qdrant_api_key.get_secret_value(),
        ),
    )
    application = FastAPI(
        title="RAGCore API",
        version=__version__,
        description="Central, secure and local-first retrieval platform.",
        lifespan=lifespan,
    )

    @application.exception_handler(RequestValidationError)
    async def request_validation_handler(
        request: Request, error: RequestValidationError
    ) -> JSONResponse:
        errors = [
            {"field": ".".join(str(part) for part in item["loc"]), "message": item["msg"]}
            for item in error.errors()
        ]
        return _problem(
            request,
            status=422,
            code="VALIDATION_ERROR",
            title="Request validation failed",
            detail="The request did not satisfy the API contract.",
            errors=errors,
        )

    @application.exception_handler(ControlAPIProblem)
    async def control_problem_handler(
        request: Request, error: ControlAPIProblem
    ) -> JSONResponse | RedirectResponse:
        redirect = sign_in_redirect(request, error.status)
        if redirect is not None:
            return redirect
        return _problem(
            request,
            status=error.status,
            code=error.code,
            title=error.title,
            detail=error.detail,
        )

    application.state.database_engine = create_database_engine(settings)
    application.state.session_factory = create_session_factory(application.state.database_engine)
    application.state.idempotency = {}
    application.state.qdrant_client = AsyncQdrantClient(
        url=settings.qdrant_url, api_key=settings.qdrant_api_key.get_secret_value()
    )
    application.state.query_lab_http_client = model_http_client or httpx.AsyncClient(
        follow_redirects=False
    )
    # One shared store instance (rather than one per consumer): app and worker
    # already share the underlying file via settings.embedding_profiles_path,
    # and a single in-process instance also means its asyncio.Lock actually
    # serializes every read/write this process makes against that file.
    _embedding_profile_store = JsonEmbeddingProfileStore(settings.embedding_profiles_path)
    application.state.embedding_profile_registry = EmbeddingProfileRegistry(
        _embedding_profile_store
    )
    application.state.telemetry = configure_telemetry(settings, service_name="ragcore-app")
    application.state.rate_limiter = RateLimiter(
        registry=RateLimitRegistry(
            default_rules=_DEFAULT_RATE_LIMIT_RULES,
            audit=AuditEventService(
                SessionScopedAuditEventRepository(application.state.session_factory)
            ),
        )
    )
    # add_middleware wraps outward: whichever call happens *last* ends up
    # outermost. Final order (outer -> inner): SessionAuthentication ->
    # RequestCorrelation -> Telemetry -> RateLimit -> router.
    # RateLimitMiddleware is innermost so it always runs after
    # SessionAuthenticationMiddleware -- which must already have set
    # request.state.principal for cookie-authenticated requests by the time
    # the limiter's default subject resolver looks for it. Bearer/service
    # -account requests never get a principal from that middleware, so they
    # fall back to the resolved server-side client IP -- never a client
    # -supplied header. TelemetryMiddleware sits just outside RateLimit (so a
    # 429 is still recorded as this request's real status) and just inside
    # RequestCorrelation (so it can read the request_id that middleware
    # already attached to scope["state"]).
    application.add_middleware(
        RateLimitMiddleware,
        limiter=application.state.rate_limiter,
        route_operations=_ROUTE_OPERATIONS,
        metrics=application.state.telemetry.metrics,
    )
    application.add_middleware(
        TelemetryMiddleware,
        metrics=application.state.telemetry.metrics,
        tracer_provider=application.state.telemetry.tracer_provider,
    )
    application.add_middleware(RequestCorrelationMiddleware)
    application.add_middleware(SessionAuthenticationMiddleware)
    # Embeddings, reranking and generation share one model-call budget. This
    # keeps provider concurrency bounded across REST and Query Lab requests.
    _model_concurrency_budget = ConcurrencyBudget(
        name="model_calls",
        max_concurrent=settings.model_max_concurrent_calls,
        max_queued=settings.model_max_queued_calls,
    )
    _embedding_adapter_factory = create_embedding_adapter_factory(
        settings=settings,
        http_client=application.state.query_lab_http_client,
        concurrency_budget=_model_concurrency_budget,
        metrics=application.state.telemetry.metrics,
    )
    application.state.embedding_selection_service = EmbeddingSelectionService(
        profiles=_embedding_profile_store,
        selections=PostgresEmbeddingSelectionStore(application.state.session_factory),
        verifier=CompositeEmbeddingSelectionVerifier(
            ModelForgeRouteSelectionVerifier(_embedding_adapter_factory),
            QdrantEmbeddingSelectionVerifier(application.state.qdrant_client),
        ),
    )
    # PostgreSQL decides which document versions retrieval may cite (M11-07).
    _searchable_versions = PostgresDocumentRepository(application.state.session_factory)
    application.state.query_lab_service = QueryLabService(
        authorization=AuthorizationService(),
        retrieval_authorization=RetrievalAuthorizationService(),
        inputs=ControlPlaneAuthorizationInputsProvider(application.state.session_factory),
        executor=PipelineQueryLabExecutor(
            qdrant_client=application.state.qdrant_client,
            searchable_versions=_searchable_versions,
            embedding_profile_store=_embedding_profile_store,
            embedding_adapter_factory=_embedding_adapter_factory,
            embedding_selection_resolver=application.state.embedding_selection_service,
            metrics=application.state.telemetry.metrics,
            detail_lookup=TimeBoundedCitationDetailLookup(
                PostgresCitationDetailLookup(application.state.session_factory)
            ),
        ),
    )
    _retrieval_pipeline = RetrievalPipeline(
        qdrant_client=application.state.qdrant_client,
        searchable_versions=_searchable_versions,
        embedding_profile_store=_embedding_profile_store,
        embedding_adapter_factory=_embedding_adapter_factory,
        embedding_selection_resolver=application.state.embedding_selection_service,
        metrics=application.state.telemetry.metrics,
    )
    _retrieval_authorization = RetrievalAuthorizationService()
    _authorization_inputs = ControlPlaneAuthorizationInputsProvider(
        application.state.session_factory
    )
    application.state.search_application = SearchService(
        authorization=_retrieval_authorization,
        inputs=_authorization_inputs,
        executor=ProductionSearchExecutor(
            _retrieval_pipeline, PostgresDocumentTitleLookup(application.state.session_factory)
        ),
    )
    application.state.citation_presenter = CitationPresenter(
        TimeBoundedCitationDetailLookup(
            PostgresCitationDetailLookup(application.state.session_factory)
        )
    )
    application.state.context_application = ContextService(
        authorization=_retrieval_authorization,
        inputs=_authorization_inputs,
        executor=ProductionContextExecutor(_retrieval_pipeline, application.state.qdrant_client),
    )
    application.state.generation_profile_registry = GenerationProfileRegistry(
        PostgresGenerationProfileStore(application.state.session_factory)
    )
    application.state.answer_application = AnswerService(
        authorization=_retrieval_authorization,
        inputs=_authorization_inputs,
        context_executor=ProductionContextExecutor(
            _retrieval_pipeline, application.state.qdrant_client
        ),
        generator=OllamaAnswerGenerator(
            application.state.generation_profile_registry,
            application.state.query_lab_http_client,
            base_url=settings.ollama_url,
            concurrency_budget=_model_concurrency_budget,
            metrics=application.state.telemetry.metrics,
        ),
    )
    application.state.answer_workspace_service = AnswerWorkspaceService(
        authorization=AuthorizationService(),
        directory=ControlPlaneAnswerDirectory(application.state.session_factory),
        inputs=_authorization_inputs,
        answers=application.state.answer_application,
    )
    application.state.profile_activation_service = ProfileActivationService(
        index_builder=IndexBuildService(
            # QdrantRebuildStore's methods take the concrete CollectionProfile
            # (it needs .dimensions, which CollectionProfileLike does not
            # declare); every caller of this IndexBuildService instance only
            # ever passes a real CollectionProfile, so this is sound in
            # practice even though the Protocol's structural typing can't
            # express it.
            cast(DerivedIndexStore, QdrantRebuildStore(application.state.qdrant_client)),
            PostgresIndexOperationStore(application.state.session_factory),
        ),
        decisions=PostgresActivationDecisionStore(application.state.session_factory),
    )
    # The operator side of an authoritative shadow rebuild: it only checks
    # and queues; the worker runs the build (M11-02).
    _index_operations = PostgresIndexOperationStore(application.state.session_factory)
    application.state.index_rebuild_service = IndexRebuildService(
        profiles=_embedding_profile_store,
        selection=application.state.embedding_selection_service,
        # Same concrete-CollectionProfile caveat as the store above.
        collections=cast(CollectionInspector, QdrantRebuildStore(application.state.qdrant_client)),
        history=_index_operations,
        jobs=JobService(PostgresJobRepository(application.state.session_factory)),
        collection_for=collection_profile_for,
    )
    if settings.oidc_workspace_id is not None:
        application.state.auth_http_client = httpx.AsyncClient(follow_redirects=False)
        application.state.auth_session_codec = SignedTokenCodec(
            secret=hashlib.sha256(settings.secret_key.get_secret_value().encode()).digest()
        )
        application.state.session_service = SessionService(
            provider=AuthentikOidcProvider(
                config=OidcClientConfig(
                    issuer=settings.oidc_issuer,
                    client_id=settings.oidc_client_id,
                    client_secret=settings.oidc_client_secret.get_secret_value(),
                ),
                client=application.state.auth_http_client,
            ),
            group_roles={group: Role(role) for group, role in settings.oidc_group_roles.items()},
            workspace_id=settings.oidc_workspace_id,
        )
    application.include_router(control_router)
    application.include_router(uploads_router)
    application.include_router(documents_router)
    application.include_router(jobs_router)
    application.include_router(search_router)
    application.include_router(context_router)
    application.include_router(answers_router)
    application.include_router(auth_router)
    application.include_router(admin_router)
    application.mount(
        "/static",
        NoCacheStaticFiles(directory=str(Path(__file__).resolve().parent / "static")),
        name="static",
    )
    application.state.job_repository = PostgresJobRepository(application.state.session_factory)
    checker = readiness_checker or create_readiness_checker(settings)
    application.state.readiness_checker = checker
    application.include_router(create_health_router(checker))
    return application


app = create_app()


def run() -> None:
    settings = get_settings()
    trusted_proxy_ips = list(settings.trusted_proxy_ips)
    uvicorn.run(
        "ragcore.main:app",
        host="0.0.0.0",  # noqa: S104 - app listens behind the reverse proxy in its container
        port=8080,
        reload=False,
        proxy_headers=bool(trusted_proxy_ips),
        forwarded_allow_ips=trusted_proxy_ips,
    )


if __name__ == "__main__":
    run()
