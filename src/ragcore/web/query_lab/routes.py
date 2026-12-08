"""Query Lab web routes: the one admin screen for inspecting retrieval.

The form is selector-first: knowledge spaces, sources, documents, languages,
content types and trust levels are chosen from what the operator could
actually search (the catalog is scoped to the same effective spaces a run
resolves, then loaded from the source registry and the document store), and
an *Advanced* section still accepts raw, comma-separated UUIDs for
scripted/debug use. Every filter the form sends is
applied server-side by the same filter compiler ``/v1/search`` uses; the
page never claims otherwise.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated, cast
from uuid import UUID

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.api.v1.search.schemas import TrustLevel
from ragcore.application.documents import DocumentListFilter
from ragcore.application.sources import SourceListFilter
from ragcore.domain.authorization import AuthorizationError, Principal
from ragcore.infrastructure.connectors.upload.policy import allowed_upload_types
from ragcore.infrastructure.database.content import PostgresDocumentRepository
from ragcore.infrastructure.database.sources import PostgresSourceRegistry
from ragcore.ingestion.language import SUPPORTED_LANGUAGES
from ragcore.retrieval.ranking import DEFAULT_RRF_K
from ragcore.web.shell import shell_context

from .dependencies import get_principal, get_query_lab_service
from .models import (
    MAX_FILTER_VALUES,
    MAX_QUERY_CHARS,
    QueryLabApplicationError,
    QueryLabFilterRequest,
    QueryLabQuery,
    QueryLabTrace,
)
from .presentation import (
    RunGuidance,
    citation_anchors,
    guidance_for,
    pipeline_failure_guidance,
    scope_rows,
    stage_timings,
)
from .service import QueryLabService

logger = logging.getLogger(__name__)

_TEMPLATE_DIR = Path(__file__).resolve().parents[2] / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATE_DIR))
router = APIRouter(prefix="/admin/query-lab", tags=["query-lab"])

_PRINCIPAL_DEPENDENCY = Depends(get_principal)
_SERVICE_DEPENDENCY = Depends(get_query_lab_service)
# The retrieval profiles that really exist: one hybrid dense+sparse RRF
# pipeline. Presented as a select so the field is not a free-text UUID-ish
# box; a second real profile would be added here, never invented.
RETRIEVAL_PROFILES: tuple[tuple[str, str], ...] = (
    ("hybrid-v1", "Hybrid dense + sparse (RRF) — the production pipeline"),
)
_MAX_CATALOG_DOCUMENTS = 300
_MAX_CATALOG_SOURCES = 200


@dataclass(frozen=True, slots=True)
class QueryLabCatalog:
    """Selectable values the form offers; all from real workspace data."""

    spaces: tuple[tuple[UUID, str], ...] = ()
    sources: tuple[tuple[UUID, str, str], ...] = ()
    documents: tuple[tuple[UUID, str, str], ...] = ()
    languages: tuple[str, ...] = ()
    content_types: tuple[str, ...] = ()
    trust_levels: tuple[str, ...] = ()
    profiles: tuple[tuple[str, str], ...] = RETRIEVAL_PROFILES
    available: bool = True
    truncated_documents: bool = False
    errors: tuple[str, ...] = field(default_factory=tuple)


async def get_query_lab_catalog(
    request: Request,
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    service: QueryLabService = _SERVICE_DEPENDENCY,
) -> QueryLabCatalog:
    """Load selector values for the spaces this principal could search.

    Spaces, sources and recent documents are limited to
    ``QueryLabService.searchable_spaces`` -- the same requested ∩ granted ∩
    active ∩ policy-compatible scope a run resolves -- so the form never
    names a space, source or document title outside the principal's grants
    (PLATFORM_ADMIN included). Sources and documents are queried per
    searchable space, never workspace-wide. When a store is unavailable the
    form degrades to static lists and the Advanced fields, naming nothing.
    """

    static_languages = tuple(sorted(SUPPORTED_LANGUAGES))
    static_types = tuple(sorted({m for mimes in allowed_upload_types().values() for m in mimes}))
    static_trust = tuple(level.value for level in TrustLevel)
    unavailable = QueryLabCatalog(
        languages=static_languages,
        content_types=static_types,
        trust_levels=static_trust,
        available=False,
    )
    factory = getattr(request.app.state, "session_factory", None)
    if not isinstance(factory, async_sessionmaker):
        return unavailable
    typed_factory = cast(async_sessionmaker[AsyncSession], factory)
    sources: list[tuple[UUID, str, str]] = []
    documents: list[tuple[UUID, str, str]] = []
    truncated = False
    try:
        searchable = await service.searchable_spaces(principal)
        spaces = tuple(sorted(((s.id, s.name) for s in searchable), key=lambda i: i[1].lower()))
        registry = PostgresSourceRegistry(typed_factory)
        repository = PostgresDocumentRepository(typed_factory)
        for space_id, space_name in spaces:
            source_budget = _MAX_CATALOG_SOURCES - len(sources)
            if source_budget > 0:
                page = await registry.list_sources(
                    principal.workspace_id,
                    SourceListFilter(space_id=space_id, limit=source_budget),
                )
                sources.extend(
                    (source.id, source.name, space_name)
                    for source in page.items
                    if source.space_id == space_id
                )
            document_budget = _MAX_CATALOG_DOCUMENTS - len(documents)
            if document_budget <= 0:
                truncated = True
                continue
            documents_page = await repository.list_documents(
                principal.workspace_id,
                DocumentListFilter(space_id=space_id, limit=document_budget),
            )
            documents.extend(
                (item.document.id, item.document.title, space_name)
                for item in documents_page.items
                if item.document.space_id == space_id
            )
            truncated = truncated or documents_page.total > len(documents_page.items)
    except (SQLAlchemyError, OSError, RuntimeError):
        return replace(unavailable, errors=("catalog_unavailable",))
    return QueryLabCatalog(
        spaces=spaces,
        sources=tuple(sources),
        documents=tuple(documents),
        languages=static_languages,
        content_types=static_types,
        trust_levels=static_trust,
        truncated_documents=truncated,
    )


_CATALOG_DEPENDENCY = Depends(get_query_lab_catalog)


def _context(
    request: Request,
    *,
    principal: Principal,
    trace: QueryLabTrace | None,
    form_error: str | None,
    catalog: QueryLabCatalog | None = None,
    selected: dict[str, list[str]] | None = None,
    guidance: RunGuidance | None = None,
    query_text: str = "",
) -> dict[str, object]:
    resolved_catalog = catalog or QueryLabCatalog(available=False)
    rerank_active = trace is not None and trace.rerank.state != "skipped"
    return {
        "request": request,
        "title": "Query Lab",
        **shell_context(request, principal, active_nav="query-lab"),
        "trace": trace,
        "form_error": form_error,
        "catalog": resolved_catalog,
        "selected": selected or {},
        "rerank_active": rerank_active,
        "profiles": RETRIEVAL_PROFILES,
        "query_text": trace.query if trace is not None else query_text,
        "guidance": guidance or (guidance_for(trace) if trace is not None else None),
        "scope_rows": scope_rows(trace, dict(resolved_catalog.spaces)) if trace else (),
        "stages": stage_timings(trace) if trace is not None else (),
        "citation_for_chunk": citation_anchors(trace) if trace is not None else {},
        "rrf_k": DEFAULT_RRF_K,
    }


def _forbidden(request: Request, principal: Principal) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="error.html",
        context={
            "request": request,
            "title": "Query Lab",
            **shell_context(request, principal, active_nav="query-lab"),
            "state": "forbidden",
            "message": "You are not authorized to use Query Lab.",
            "return_url": "/admin/dashboard",
            "return_label": "Return to dashboard",
        },
        status_code=403,
    )


def _pipeline_failed(
    request: Request,
    principal: Principal,
    *,
    catalog: QueryLabCatalog,
    selected: dict[str, list[str]],
    query_text: str,
) -> HTMLResponse:
    """Stay in the workbench: keep the operator's query, show no evidence."""

    return templates.TemplateResponse(
        request=request,
        name="query_lab/lab.html",
        context=_context(
            request,
            principal=principal,
            trace=None,
            form_error=None,
            catalog=catalog,
            selected=selected,
            guidance=pipeline_failure_guidance(),
            query_text=query_text,
        ),
        status_code=503,
    )


def _bad_request(request: Request, principal: Principal, detail: str) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="query_lab/lab.html",
        context=_context(request, principal=principal, trace=None, form_error=detail),
        status_code=400,
    )


def _parse_uuid_values(values: list[str], raw: str, field_name: str) -> tuple[UUID, ...]:
    """Selector values plus the Advanced comma-separated box, de-duplicated."""

    parts = [item.strip() for item in values] + [item.strip() for item in raw.split(",")]
    parsed: list[UUID] = []
    for part in parts:
        if not part:
            continue
        try:
            value = UUID(part)
        except ValueError as error:
            raise ValueError(f"{field_name} must contain valid UUIDs") from error
        if value not in parsed:
            parsed.append(value)
    if len(parsed) > MAX_FILTER_VALUES:
        raise ValueError(f"{field_name} exceeds the value limit")
    return tuple(parsed)


def _parse_string_values(values: list[str], raw: str = "") -> tuple[str, ...]:
    parts = [item.strip() for item in values] + [item.strip() for item in raw.split(",")]
    seen: list[str] = []
    for part in parts:
        if part and part not in seen:
            seen.append(part)
    if len(seen) > MAX_FILTER_VALUES:
        raise ValueError("filter values exceed the value limit")
    return tuple(seen)


@router.get("", response_class=HTMLResponse)
async def query_lab_page(
    request: Request,
    principal: Annotated[Principal, _PRINCIPAL_DEPENDENCY],
    service: Annotated[QueryLabService, _SERVICE_DEPENDENCY],
    catalog: Annotated[QueryLabCatalog, _CATALOG_DEPENDENCY],
) -> HTMLResponse:
    if not service.can_use(principal):
        return _forbidden(request, principal)
    return templates.TemplateResponse(
        request=request,
        name="query_lab/lab.html",
        context=_context(
            request, principal=principal, trace=None, form_error=None, catalog=catalog
        ),
    )


@router.post("/run", response_class=HTMLResponse)
async def run_query(
    request: Request,
    principal: Annotated[Principal, _PRINCIPAL_DEPENDENCY],
    service: Annotated[QueryLabService, _SERVICE_DEPENDENCY],
    catalog: Annotated[QueryLabCatalog, _CATALOG_DEPENDENCY],
    query: Annotated[str, Form(min_length=1, max_length=MAX_QUERY_CHARS)],
    profile: Annotated[str, Form(min_length=1, max_length=64)] = "hybrid-v1",
    max_results: Annotated[int, Form(ge=1, le=50)] = 10,
    space_ids: Annotated[list[str], Form()] = [],  # noqa: B006 - FastAPI multi-value form
    source_ids: Annotated[list[str], Form()] = [],  # noqa: B006
    document_ids: Annotated[list[str], Form()] = [],  # noqa: B006
    languages: Annotated[list[str], Form()] = [],  # noqa: B006
    content_types: Annotated[list[str], Form()] = [],  # noqa: B006
    trust_levels: Annotated[list[str], Form()] = [],  # noqa: B006
    requested_space_ids: Annotated[str, Form()] = "",
    raw_source_ids: Annotated[str, Form()] = "",
    raw_document_ids: Annotated[str, Form()] = "",
) -> HTMLResponse:
    selected = {
        "space_ids": list(space_ids),
        "source_ids": list(source_ids),
        "document_ids": list(document_ids),
        "languages": list(languages),
        "content_types": list(content_types),
        "trust_levels": list(trust_levels),
        "requested_space_ids": [requested_space_ids],
        "raw_source_ids": [raw_source_ids],
        "raw_document_ids": [raw_document_ids],
    }
    try:
        lab_query = QueryLabQuery(
            query=query,
            requested_space_ids=_parse_uuid_values(
                space_ids, requested_space_ids, "requested_space_ids"
            ),
            profile=profile,
            max_results=max_results,
            filters=QueryLabFilterRequest(
                content_types=_parse_string_values(content_types),
                languages=_parse_string_values(languages),
                source_ids=_parse_uuid_values(source_ids, raw_source_ids, "source_ids"),
                document_ids=_parse_uuid_values(document_ids, raw_document_ids, "document_ids"),
                trust_levels=_parse_string_values(trust_levels),
            ),
        )
    except ValueError:
        return templates.TemplateResponse(
            request=request,
            name="query_lab/lab.html",
            context=_context(
                request,
                principal=principal,
                trace=None,
                form_error="The query request was invalid.",
                catalog=catalog,
                selected=selected,
                query_text=query,
            ),
            status_code=400,
        )

    try:
        trace: QueryLabTrace = await service.run(principal, lab_query)
    except AuthorizationError:
        return _forbidden(request, principal)
    except QueryLabApplicationError as error:
        logger.warning(
            "query_lab_run_failed",
            extra={
                "event": "query_lab_run_failed",
                "principal_id": str(principal.id),
                "workspace_id": str(principal.workspace_id),
                "error_code": error.code,
            },
        )
        return _pipeline_failed(
            request, principal, catalog=catalog, selected=selected, query_text=query
        )

    logger.info(
        "query_lab_run",
        extra={
            "event": "query_lab_run",
            "principal_id": str(principal.id),
            "workspace_id": str(principal.workspace_id),
            "retrieval_run_id": str(trace.retrieval_run_id),
            "effective_space_count": len(trace.effective_filters.effective_space_ids),
            "degraded": trace.degraded,
            "answerability_status": trace.answerability.status,
        },
    )
    return templates.TemplateResponse(
        request=request,
        name="query_lab/lab.html",
        context=_context(
            request,
            principal=principal,
            trace=trace,
            form_error=None,
            catalog=catalog,
            selected=selected,
        ),
    )


__all__ = ["QueryLabCatalog", "get_query_lab_catalog", "router"]
