"""Query Lab web routes: the one admin screen for inspecting retrieval.

The form is selector-first: knowledge spaces, sources, documents, languages,
content types and trust levels are chosen from what the workspace actually
has (the catalog is loaded from the control plane, the source registry and
the document store), and an *Advanced* section still accepts raw,
comma-separated UUIDs for scripted/debug use. Every filter the form sends is
applied server-side by the same filter compiler ``/v1/search`` uses; the
page never claims otherwise.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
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
from ragcore.infrastructure.database.control import ControlPlaneRepository
from ragcore.infrastructure.database.sources import PostgresSourceRegistry
from ragcore.ingestion.language import SUPPORTED_LANGUAGES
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
    request: Request, principal: Principal = _PRINCIPAL_DEPENDENCY
) -> QueryLabCatalog:
    """Load selector values; degrade to static lists when the stores are away."""

    static_languages = tuple(sorted(SUPPORTED_LANGUAGES))
    static_types = tuple(sorted({m for mimes in allowed_upload_types().values() for m in mimes}))
    static_trust = tuple(level.value for level in TrustLevel)
    factory = getattr(request.app.state, "session_factory", None)
    if not isinstance(factory, async_sessionmaker):
        return QueryLabCatalog(
            languages=static_languages,
            content_types=static_types,
            trust_levels=static_trust,
            available=False,
        )
    typed_factory = cast(async_sessionmaker[AsyncSession], factory)
    spaces: tuple[tuple[UUID, str], ...] = ()
    sources: tuple[tuple[UUID, str, str], ...] = ()
    documents: tuple[tuple[UUID, str, str], ...] = ()
    truncated = False
    errors: list[str] = []
    try:
        async with typed_factory() as session:
            space_records = await ControlPlaneRepository(session).list_spaces(
                principal.workspace_id
            )
        spaces = tuple(sorted(((s.id, s.name) for s in space_records), key=lambda i: i[1].lower()))
        space_names = dict(spaces)
        page = await PostgresSourceRegistry(typed_factory).list_sources(
            principal.workspace_id, SourceListFilter(limit=200)
        )
        sources = tuple(
            (source.id, source.name, space_names.get(source.space_id, "")) for source in page.items
        )
        documents_page = await PostgresDocumentRepository(typed_factory).list_documents(
            principal.workspace_id, DocumentListFilter(limit=_MAX_CATALOG_DOCUMENTS)
        )
        documents = tuple(
            (item.document.id, item.document.title, space_names.get(item.document.space_id, ""))
            for item in documents_page.items
        )
        truncated = documents_page.total > len(documents_page.items)
    except (SQLAlchemyError, OSError, RuntimeError):
        errors.append("catalog_unavailable")
    return QueryLabCatalog(
        spaces=spaces,
        sources=sources,
        documents=documents,
        languages=static_languages,
        content_types=static_types,
        trust_levels=static_trust,
        available=not errors,
        truncated_documents=truncated,
        errors=tuple(errors),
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
) -> dict[str, object]:
    rerank_active = trace is not None and trace.rerank.state != "skipped"
    return {
        "request": request,
        "title": "Query Lab",
        **shell_context(request, principal, active_nav="query-lab"),
        "trace": trace,
        "form_error": form_error,
        "catalog": catalog or QueryLabCatalog(available=False),
        "selected": selected or {},
        "rerank_active": rerank_active,
        "profiles": RETRIEVAL_PROFILES,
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


def _error(request: Request, principal: Principal) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="error.html",
        context={
            "request": request,
            "title": "Query Lab",
            **shell_context(request, principal, active_nav="query-lab"),
            "state": "error",
            "message": "The retrieval pipeline could not complete the query. Try again later.",
            "return_url": "/admin/query-lab",
            "return_label": "Return to Query Lab",
        },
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
            ),
            status_code=400,
        )

    try:
        trace: QueryLabTrace = await service.run(principal, lab_query)
    except AuthorizationError:
        return _forbidden(request, principal)
    except QueryLabApplicationError:
        return _error(request, principal)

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
