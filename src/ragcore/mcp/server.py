"""The read-only MCP adapter (`docs/11_MCP/MCP_SPECIFICATION.md`).

A thin adapter, per `docs/adr/008-rest-before-mcp.md`: every tool calls the
exact same `SearchService`/`ContextService`/`AnswerService` application use
cases and `RetrievalAuthorizationService`/`EffectiveSpaceResolver`
authorization REST already uses. No retrieval, ranking, or authorization
logic is reimplemented here.

Authentication mirrors `ragcore.api.v1.control.bearer_auth.bearer_principal`
exactly (a scoped `Authorization: Bearer <token>` verified via
`ServiceAccountCredentialService`), but implemented directly against the
MCP `Context`'s raw request headers rather than the `mcp` package's
built-in `token_verifier`/`AuthSettings` mechanism -- that mechanism models
OAuth 2.1 resource-server metadata (`issuer_url`, discovery endpoints,
dynamic client registration) that has no counterpart anywhere in RAGCore,
which issues its own simple opaque bearer tokens exactly like the REST
Bearer path already does. Forcing this server's real tokens through
fictional OAuth metadata would advertise capabilities (a real
authorization server, dynamic client registration) RAGCore doesn't have.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Any, Protocol
from uuid import UUID

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ResourceNotFoundError, ToolError
from mcp.types import ToolAnnotations
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from ragcore import __version__
from ragcore.api.v1.answers.service import (
    AnswerDebugNotAllowedError,
    AnswerQuery,
    AnswerService,
)
from ragcore.api.v1.context.service import ContextQuery, ContextService
from ragcore.api.v1.search.service import (
    AuthorizationInputs,
    AuthorizationInputsProvider,
    SearchFilterData,
    SearchQuery,
    SearchService,
)
from ragcore.application.citations.ports import CitationRepository
from ragcore.application.documents.models import DocumentVersionState
from ragcore.application.documents.ports import DocumentRepository
from ragcore.application.limits.models import RateLimitExceededError
from ragcore.application.limits.rate_limiter import RateLimiter
from ragcore.domain.authorization import AuthorizationError, Principal, PrincipalType
from ragcore.domain.citations import Citation
from ragcore.domain.control import Role, Scope
from ragcore.domain.identity import AuthenticatedServiceAccount


class CredentialAuthenticator(Protocol):
    """The one method the MCP adapter needs from a credential service.

    A Protocol (not the concrete ``ServiceAccountCredentialService``) so a
    composition root can supply a session-scoped wrapper around it -- that
    class takes an already-open transactional session (right for a REST
    request that already has one via FastAPI ``Depends``), which a
    process-lifetime MCP server does not have.
    """

    async def authenticate(
        self, token: str, *, required_scopes: Iterable[Scope] = ()
    ) -> AuthenticatedServiceAccount | None: ...


@dataclass(frozen=True, slots=True)
class MCPDependencies:
    """Every application use case and port the MCP adapter is allowed to call.

    Deliberately excludes anything that creates, deletes, or mutates
    control-plane state -- there is no write path on this surface at all.
    """

    search_application: SearchService
    context_application: ContextService
    answer_application: AnswerService
    authorization_inputs: AuthorizationInputsProvider
    credential_service: CredentialAuthenticator
    citation_repository: CitationRepository
    document_repository: DocumentRepository
    rate_limiter: RateLimiter | None = None
    """Reuses M6-02's own `RateLimiter`/`RateLimitRegistry` primitive, keyed
    `(service_account_id, "mcp:<tool_name>")` -- the same "same rate limits
    apply" requirement REST has, using the same mechanism. `None` (the
    default) means unlimited, matching REST's own current unconfigured
    posture: neither surface has default per-operation limits invented for
    it yet (M6-02's own evidence: "a future task should decide those for
    the live deployment").
    """
    bootstrap_embedding_selection: Callable[[], Awaitable[object]] | None = None
    """Process-start initialization of the shared durable embedding selection."""


def _citation_dict(citation: Citation) -> dict[str, Any]:
    return {
        "id": str(citation.id),
        "document_id": str(citation.document_id),
        "document_version_id": str(citation.document_version_id),
        "title": citation.source_uri,
        "location": dict(citation.location),
        "excerpt": citation.excerpt,
        "excerpt_sha256": citation.excerpt_checksum,
        "source_uri": citation.source_uri,
    }


async def _authenticate(
    ctx: Context, deps: MCPDependencies, required_scope: Scope, *, operation: str
) -> Principal:
    headers = ctx.headers or {}
    authorization = headers.get("authorization", "")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise ToolError("authentication required: missing or malformed Bearer token")
    authenticated = await deps.credential_service.authenticate(
        token, required_scopes=[required_scope]
    )
    if authenticated is None:
        raise ToolError("authentication failed: invalid, expired, or insufficiently scoped token")
    if deps.rate_limiter is not None:
        try:
            deps.rate_limiter.check(
                subject=str(authenticated.service_account_id), operation=f"mcp:{operation}"
            )
        except RateLimitExceededError as error:
            raise ToolError(
                f"rate limit exceeded: retry after {error.retry_after_seconds:.1f}s"
            ) from error
    return Principal(
        id=authenticated.service_account_id,
        workspace_id=authenticated.workspace_id,
        principal_type=PrincipalType.SERVICE_ACCOUNT,
        roles=frozenset({Role.EDITOR}),
        application_id=authenticated.application_id,
    )


def _granted_space_ids(inputs: AuthorizationInputs) -> frozenset[UUID]:
    """Every space this principal's own inputs say it may see at all.

    Not an ``EffectiveSpaceResolver`` call: that resolver only ever
    *narrows* an explicit request, it has no "list everything I could
    request" mode by design (`EffectiveSpaceResolver` docstring:
    "intersection only, never by grant expansion"). `rag_list_spaces` and
    `rag_get_citation` need the caller's whole grantable set instead, so
    this reads the same already-loaded grants/spaces directly.
    """

    active_space_ids = {space.id for space in inputs.spaces if space.active}
    granted: set[UUID] = set()
    if inputs.application is not None:
        granted |= set(inputs.application.default_knowledge_space_ids)
        granted |= {
            grant.knowledge_space_id
            for grant in inputs.grants
            if grant.active and grant.application_id == inputs.application.id
        }
    granted |= {grant.knowledge_space_id for grant in inputs.user_grants if grant.active}
    return frozenset(granted & active_space_ids)


def _parse_filters(filters: dict[str, Any] | None) -> SearchFilterData:
    if not filters:
        return SearchFilterData()
    return SearchFilterData(
        content_types=tuple(filters.get("content_types") or ()),
        languages=tuple(filters.get("languages") or ()),
        source_ids=tuple(UUID(v) for v in filters.get("source_ids") or ()),
        document_ids=tuple(UUID(v) for v in filters.get("document_ids") or ()),
        trust_levels=tuple(filters.get("trust_levels") or ()),
    )


_READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True)


def build_mcp_server(
    deps: MCPDependencies,
    *,
    lifespan: Callable[[MCPServer], AbstractAsyncContextManager[None]] | None = None,
) -> MCPServer:
    server = MCPServer(
        name="ragcore",
        title="RAGCore",
        instructions=(
            "Read-only search, context, and answer tools over RAGCore's authorized "
            "knowledge spaces. No admin, ingestion, or write operations are exposed here."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    @server.custom_route("/health", methods=["GET"])  # type: ignore[untyped-decorator]
    async def health(request: Request) -> Response:
        return JSONResponse({"status": "ok", "service": "ragcore-mcp"})

    @server.tool(annotations=_READ_ONLY)
    async def rag_search(
        query: str,
        ctx: Context,
        spaces: list[str] | None = None,
        profile: str | None = None,
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Hybrid dense+sparse search over authorized knowledge spaces."""

        principal = await _authenticate(ctx, deps, Scope.SEARCH, operation="rag_search")
        search_query = SearchQuery(
            query=query,
            requested_space_ids=tuple(UUID(s) for s in spaces or ()),
            profile=profile or "hybrid-v1",
            filters=_parse_filters(filters),
        )
        try:
            result = await deps.search_application.search(principal, search_query)
        except AuthorizationError as error:
            raise ToolError(f"forbidden: {error}") from error
        except Exception as error:
            raise ToolError(f"search unavailable: {error}") from error

        return {
            "retrieval_run_id": str(result.retrieval_run_id),
            "effective_space_ids": [str(space_id) for space_id in result.effective_space_ids],
            "degraded": result.degraded,
            "degradation_codes": list(result.degradation_codes),
            "results": [
                {
                    "chunk_id": str(hit.fused.candidate.provenance.chunk_id),
                    "parent_chunk_id": (
                        str(hit.fused.candidate.provenance.parent_chunk_id)
                        if hit.fused.candidate.provenance.parent_chunk_id
                        else None
                    ),
                    "rank": rank,
                    "text": hit.text,
                    "scores": {
                        "dense": hit.dense_score,
                        "sparse": hit.sparse_score,
                        "fused": hit.fused.rrf_score,
                        "rerank": hit.rerank_score,
                    },
                    "citation": _citation_dict(hit.citation),
                }
                for rank, hit in enumerate(result.hits, start=1)
            ],
        }

    @server.tool(annotations=_READ_ONLY)
    async def rag_get_context(
        query: str,
        ctx: Context,
        spaces: list[str] | None = None,
        profile: str | None = None,
        budget: int | None = None,
    ) -> dict[str, Any]:
        """Token-bounded, parent-aware assembled context for a query."""

        principal = await _authenticate(ctx, deps, Scope.CONTEXT, operation="rag_get_context")
        context_query = ContextQuery(
            query=SearchQuery(
                query=query,
                requested_space_ids=tuple(UUID(s) for s in spaces or ()),
                profile=profile or "hybrid-v1",
            ),
            max_context_tokens=budget or 8000,
        )
        try:
            package = await deps.context_application.build(principal, context_query)
        except AuthorizationError as error:
            raise ToolError(f"forbidden: {error}") from error
        except Exception as error:
            raise ToolError(f"context unavailable: {error}") from error

        return {
            "retrieval_run_id": str(package.retrieval_run_id),
            "answerability": package.answerability.value,
            "answerability_reasons": list(package.answerability_reasons),
            "token_count": package.token_count,
            "blocks": [
                {
                    "text": block.text,
                    "citation_ids": [str(cid) for cid in block.citation_ids],
                    "token_count": block.token_count,
                }
                for block in package.blocks
            ],
            "citations": [_citation_dict(citation) for citation in package.citations],
        }

    @server.tool(annotations=_READ_ONLY)
    async def rag_answer(
        query: str,
        ctx: Context,
        spaces: list[str] | None = None,
        profile: str | None = None,
    ) -> dict[str, Any]:
        """A grounded, citation-validated answer for a query (non-streaming)."""

        principal = await _authenticate(ctx, deps, Scope.ANSWER, operation="rag_answer")
        answer_query = AnswerQuery(
            query=SearchQuery(
                query=query,
                requested_space_ids=tuple(UUID(s) for s in spaces or ()),
                profile=profile or "hybrid-v1",
            )
        )
        try:
            authorized = await deps.answer_application.authorize(principal, answer_query)
            result = await deps.answer_application.answer(principal, answer_query, authorized)
        except (AuthorizationError, AnswerDebugNotAllowedError) as error:
            raise ToolError(f"forbidden: {error}") from error
        except Exception as error:
            raise ToolError(f"answers unavailable: {error}") from error

        return {
            "answer_id": str(result.answer_id),
            "retrieval_run_id": str(result.retrieval_run_id),
            "answerability": result.answerability.value,
            "answer": result.answer,
            "degraded": result.degraded,
            "citations": [_citation_dict(citation) for citation in result.citations],
            "claims": [
                {"text": claim.text, "citation_ids": [str(cid) for cid in claim.citation_ids]}
                for claim in result.claims
            ],
        }

    @server.tool(annotations=_READ_ONLY)
    async def rag_list_spaces(ctx: Context) -> list[dict[str, Any]]:
        """Knowledge spaces this caller is granted access to."""

        principal = await _authenticate(ctx, deps, Scope.SEARCH, operation="rag_list_spaces")
        inputs = await deps.authorization_inputs.load(principal)
        granted = _granted_space_ids(inputs)
        return [
            {
                "id": str(space.id),
                "name": space.name,
                "slug": space.slug,
                "trust_required": space.trust_required,
                "data_policy": space.data_policy.value,
            }
            for space in inputs.spaces
            if space.id in granted
        ]

    @server.tool(annotations=_READ_ONLY)
    async def rag_get_document(
        ctx: Context, document_id: str, version_id: str | None = None
    ) -> dict[str, Any]:
        """One document's metadata and its published (or a specific) version."""

        principal = await _authenticate(
            ctx, deps, Scope.DOCUMENTS_READ, operation="rag_get_document"
        )
        inputs = await deps.authorization_inputs.load(principal)
        granted = _granted_space_ids(inputs)

        document = await deps.document_repository.get_document(UUID(document_id))
        if document is None or document.space_id not in granted or document.source_deleted:
            raise ResourceNotFoundError(f"document {document_id} not found")

        if version_id is not None:
            version = await deps.document_repository.get_version(UUID(version_id))
            if version is None or version.document_id != document.id:
                raise ResourceNotFoundError(f"version {version_id} not found")
        else:
            published = await deps.document_repository.list_searchable_versions(document.id)
            if not published:
                raise ResourceNotFoundError(f"document {document_id} has no published version")
            version = published[0]

        return {
            "id": str(document.id),
            "title": document.title,
            "space_id": str(document.space_id),
            "version": {
                "id": str(version.id),
                "state": DocumentVersionState(version.state).value,
                "content_hash": version.content_hash,
                "parser_version": version.parser_version,
            },
        }

    @server.tool(annotations=_READ_ONLY)
    async def rag_get_citation(ctx: Context, citation_id: str) -> dict[str, Any]:
        """One immutable citation, if the caller's granted spaces still include it."""

        principal = await _authenticate(
            ctx, deps, Scope.CITATIONS_READ, operation="rag_get_citation"
        )
        inputs = await deps.authorization_inputs.load(principal)
        granted = _granted_space_ids(inputs)

        citation = await deps.citation_repository.get_authorized(
            UUID(citation_id), workspace_id=principal.workspace_id, effective_space_ids=granted
        )
        if citation is None:
            raise ResourceNotFoundError(f"citation {citation_id} not found")
        return _citation_dict(citation)

    @server.resource("rag://spaces/{space}")
    async def space_resource(space: str, ctx: Context) -> dict[str, Any]:
        for entry in await rag_list_spaces(ctx):
            if entry["id"] == space or entry["slug"] == space:
                return entry
        raise ResourceNotFoundError(f"space {space} not found")

    @server.resource("rag://documents/{id}/versions/{version}")
    async def document_version_resource(id: str, version: str, ctx: Context) -> dict[str, Any]:
        return await rag_get_document(ctx, document_id=id, version_id=version)

    @server.resource("rag://citations/{id}")
    async def citation_resource(id: str, ctx: Context) -> dict[str, Any]:
        return await rag_get_citation(ctx, citation_id=id)

    return server


__all__ = ["CredentialAuthenticator", "MCPDependencies", "build_mcp_server"]
