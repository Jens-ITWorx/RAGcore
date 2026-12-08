"""Server-rendered global Documents screens: every document in the workspace
with its real state, and a detail view showing exactly what retrieval sees
(chunks with provenance), the version history and the job that produced each
version.

Reads go through ``ControlPlaneApplication`` (``DOCUMENT_READ`` + workspace
check); source names come from the registry, job details from the job store.
Nothing here is hardcoded: a state badge always reflects the persisted
latest-version state, failure codes are the content-free codes the worker
recorded, and the chunk text is the stored chunk content.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, cast
from urllib.parse import urlencode
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.api.v1.control.dependencies import get_control_application, get_principal
from ragcore.application.authorization import AuthorizationService
from ragcore.application.control.api import ControlPlaneApplication
from ragcore.application.documents import (
    DocumentFailureCode,
    DocumentListFilter,
    DocumentVersionState,
)
from ragcore.application.jobs.models import Job
from ragcore.application.sources import SourceRegistry
from ragcore.domain.authorization import AuthorizationError, Permission, Principal
from ragcore.domain.control import Role
from ragcore.infrastructure.database.sources import PostgresSourceRegistry
from ragcore.web.shell import shell_context

_TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATE_DIR))
router = APIRouter(prefix="/admin/documents", tags=["documents-admin"])

STATE_FILTERS: tuple[tuple[str, str], ...] = (
    ("", "Any state"),
    ("published", "Searchable"),
    ("processing", "Processing"),
    ("failed", "Failed"),
    ("retired", "Retired"),
)
FAILURE_LABELS: dict[str, str] = {
    DocumentFailureCode.MALFORMED_REQUEST.value: "The ingest request was malformed.",
    DocumentFailureCode.BLOB_MISSING.value: "The uploaded content was no longer in blob storage.",
    DocumentFailureCode.SECURITY_QUARANTINED.value: (
        "The content security gate quarantined this file (type mismatch, unsafe container or "
        "disallowed type)."
    ),
    DocumentFailureCode.UNSUPPORTED_MEDIA_TYPE.value: "No parser supports this media type.",
    DocumentFailureCode.PARSE_FAILED.value: "The document could not be parsed.",
    DocumentFailureCode.PARSE_TIMEOUT.value: "Parsing exceeded its time budget on every attempt.",
    DocumentFailureCode.NO_INDEXABLE_CONTENT.value: "Parsing produced no indexable text.",
    DocumentFailureCode.EMBEDDING_FAILED.value: "The embedding model could not be reached.",
    DocumentFailureCode.INDEX_FAILED.value: "Writing to the search index failed.",
    DocumentFailureCode.INDEX_PROFILE_MISMATCH.value: (
        "The active index did not match the active embedding profile."
    ),
    DocumentFailureCode.NO_EMBEDDING_PROFILE.value: "No embedding profile was active.",
    DocumentFailureCode.UNEXPECTED.value: "An unexpected error occurred in the worker.",
}
STATE_LABELS: dict[str, str] = {
    DocumentVersionState.VALIDATED.value: "Processing (indexing)",
    DocumentVersionState.PUBLISHED.value: "Searchable",
    DocumentVersionState.SUPERSEDED.value: "Superseded",
    DocumentVersionState.RETIRED.value: "Retired",
    DocumentVersionState.FAILED.value: "Failed",
}


def get_source_registry(request: Request) -> SourceRegistry:
    factory = cast(async_sessionmaker[AsyncSession], request.app.state.session_factory)
    return PostgresSourceRegistry(factory)


_PRINCIPAL = Depends(get_principal)
_CONTROL = Depends(get_control_application)
_REGISTRY = Depends(get_source_registry)


def _context(
    request: Request,
    *,
    title: str,
    principal: Principal,
    breadcrumbs: tuple[tuple[str, str | None], ...] = (),
    **values: object,
) -> dict[str, object]:
    return {
        "request": request,
        "title": title,
        **shell_context(request, principal, active_nav="documents", breadcrumbs=breadcrumbs),
        "state_labels": STATE_LABELS,
        "failure_labels": FAILURE_LABELS,
        **values,
    }


def _error_page(
    request: Request, principal: Principal, *, state: str, message: str, status_code: int
) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="error.html",
        context=_context(
            request,
            title="Documents",
            principal=principal,
            state=state,
            message=message,
            return_url="/admin/documents",
            return_label="Return to documents",
        ),
        status_code=status_code,
    )


@router.get("", response_class=HTMLResponse)
async def documents_page(
    request: Request,
    principal: Principal = _PRINCIPAL,
    control: ControlPlaneApplication = _CONTROL,
    registry: SourceRegistry = _REGISTRY,
    q: Annotated[str | None, Query(max_length=200)] = None,
    space_id: Annotated[UUID | None, Query()] = None,
    source_id: Annotated[UUID | None, Query()] = None,
    state: Annotated[str | None, Query(max_length=16)] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> HTMLResponse:
    state_value = state if state in {value for value, _ in STATE_FILTERS if value} else None
    can_open_sources = AuthorizationService().can(
        principal,
        Permission.SPACE_READ,
        resource_workspace_id=principal.workspace_id,
    )
    can_open_jobs = bool(
        principal.roles.intersection({Role.PLATFORM_ADMIN, Role.WORKSPACE_ADMIN, Role.AUDITOR})
    )
    try:
        filters = DocumentListFilter(
            space_id=space_id,
            source_id=source_id,
            state=state_value,
            search=q or None,
            include_retired=state_value == "retired",
            limit=limit,
            offset=offset,
        )
    except ValueError:
        filters = DocumentListFilter(limit=limit, offset=offset)
    try:
        spaces = {space.id: space.name for space in await control.list_spaces(principal)}
        page = await control.list_workspace_documents(principal, filters)
        sources = (
            await registry.get_sources(
                tuple({item.document.source_id for item in page.items}),
                workspace_id=principal.workspace_id,
            )
            if can_open_sources
            else {}
        )
        selected_source = (
            await registry.get_owned_source(source_id, workspace_id=principal.workspace_id)
            if source_id is not None and can_open_sources
            else None
        )
    except AuthorizationError:
        return _error_page(
            request,
            principal,
            state="forbidden",
            message="You are not authorized to view documents in this workspace.",
            status_code=403,
        )
    except SQLAlchemyError:
        return _error_page(
            request,
            principal,
            state="error",
            message="Documents could not be loaded. Try again later.",
            status_code=503,
        )
    query = urlencode(
        [
            (key, value)
            for key, value in (
                ("q", q or ""),
                ("space_id", str(space_id) if space_id else ""),
                ("source_id", str(source_id) if source_id else ""),
                ("state", state_value or ""),
            )
            if value
        ]
    )
    return templates.TemplateResponse(
        request=request,
        name="documents/list.html",
        context=_context(
            request,
            title="Documents",
            principal=principal,
            page=page,
            spaces=spaces,
            sources=sources,
            selected_source=selected_source,
            can_open_sources=can_open_sources,
            can_open_jobs=can_open_jobs,
            filters={
                "q": q or "",
                "space_id": str(space_id) if space_id else "",
                "source_id": str(source_id) if source_id else "",
                "state": state_value or "",
            },
            state_filters=STATE_FILTERS,
            query=query,
        ),
    )


@router.get("/{document_id}", response_class=HTMLResponse)
async def document_detail(
    request: Request,
    document_id: UUID,
    principal: Principal = _PRINCIPAL,
    control: ControlPlaneApplication = _CONTROL,
    registry: SourceRegistry = _REGISTRY,
    version_id: Annotated[UUID | None, Query()] = None,
) -> HTMLResponse:
    try:
        detail = await control.get_document_detail(principal, document_id, version_id=version_id)
        spaces = {space.id: space.name for space in await control.list_spaces(principal)}
        source = (
            await registry.get_owned_source(
                detail.document.source_id, workspace_id=detail.document.workspace_id
            )
            if AuthorizationService().can(
                principal,
                Permission.SPACE_READ,
                resource_workspace_id=detail.document.workspace_id,
            )
            else None
        )
    except LookupError:
        return _error_page(
            request, principal, state="empty", message="Document not found.", status_code=404
        )
    except AuthorizationError:
        return _error_page(
            request,
            principal,
            state="forbidden",
            message="You are not authorized to view this document.",
            status_code=403,
        )
    except SQLAlchemyError:
        return _error_page(
            request,
            principal,
            state="error",
            message="The document could not be loaded. Try again later.",
            status_code=503,
        )
    jobs: dict[UUID, Job] = {}
    job_repository = getattr(request.app.state, "job_repository", None)
    if job_repository is not None and principal.roles.intersection(
        {Role.PLATFORM_ADMIN, Role.WORKSPACE_ADMIN, Role.AUDITOR}
    ):
        # Defence in depth. The document is already workspace-scoped, so in a
        # healthy database every job id below belongs to this tenant --- but
        # the ids come from stored version rows, and resolving them unscoped
        # would print a foreign job's state if one ever slipped in. Same scope
        # rule the target route uses for links from a workspace-bound document:
        # only jobs in the principal's current workspace are reachable here.
        scope = principal.workspace_id
        for version in detail.versions:
            if version.job_id is not None and version.job_id not in jobs:
                try:
                    job = await job_repository.get_owned(version.job_id, workspace_id=scope)
                except SQLAlchemyError:
                    job = None
                if job is not None:
                    jobs[version.job_id] = job
    shown = detail.shown_version
    child_chunks = [chunk for chunk in detail.chunks if chunk.metadata.get("role") == "child"]
    metadata = dict(child_chunks[0].metadata) if child_chunks else {}
    return templates.TemplateResponse(
        request=request,
        name="documents/detail.html",
        context=_context(
            request,
            title=detail.document.title,
            principal=principal,
            breadcrumbs=(("Documents", "/admin/documents"), (detail.document.title, None)),
            document=detail.document,
            versions=detail.versions,
            shown=shown,
            chunks=child_chunks,
            parent_count=len(detail.chunks) - len(child_chunks),
            artifacts=detail.artifacts,
            space_name=spaces.get(detail.document.space_id),
            source=source,
            jobs=jobs,
            content_type=metadata.get("content_type"),
            language=metadata.get("language"),
            trust_level=metadata.get("trust_level"),
            ocr_used=metadata.get("ocr_used"),
        ),
    )


__all__ = ["router"]
