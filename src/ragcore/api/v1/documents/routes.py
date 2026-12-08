"""Versioned document read/retire routes.

A sync client (e.g. a wiki connector) uses ``GET /v1/documents`` to decide,
by comparing ``content_sha256``, whether it needs to upload a new version at
all -- the primitive that makes repeated syncs idempotent instead of
duplicating documents. ``POST /v1/documents/{document_id}/retire`` is the
matching half: after a *complete, successful* scan, the caller marks
whatever external_ids it no longer saw as retired. Nothing here enforces
that reconcile rule -- there is no concept of "a scan" on this side of the
API -- the caller owns deciding when a scan was complete enough to retire on.
``POST /v1/spaces/{space_id}/index/reconcile`` is the third primitive: after
uploading new versions and retiring vanished items, the sync client asks the
space's searchable index to be brought in line with its published, non-retired
versions (superseded and retired points are dropped). Scoped to one space.
"""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse

from ragcore.api.v1.control.dependencies import get_control_application
from ragcore.api.v1.control.routes import _problem
from ragcore.application.control.api import ControlPlaneApplication
from ragcore.application.indexes.space_reconcile import SpaceIndexReconciler
from ragcore.domain.authorization import AuthorizationError, Principal

from .dependencies import (
    get_documents_read_principal,
    get_documents_sync_principal,
    get_space_index_reconciler,
)
from .schemas import (
    DocumentOut,
    DocumentPage,
    DocumentVersionPage,
    SpaceIndexReconciliationOut,
    document_out,
    reconciliation_out,
    version_out,
)

router = APIRouter(prefix="/v1", tags=["ingestion"])
_READ_PRINCIPAL = Depends(get_documents_read_principal)
_SYNC_PRINCIPAL = Depends(get_documents_sync_principal)
_CONTROL_DEPENDENCY = Depends(get_control_application)
_RECONCILER_DEPENDENCY = Depends(get_space_index_reconciler)


@router.get(
    "/documents",
    response_model=DocumentPage,
    responses={
        400: {"description": "Missing filter"},
        401: {"description": "Authentication required"},
    },
)
async def list_documents(
    request: Request,
    source_id: Annotated[UUID | None, Query()] = None,
    external_id: Annotated[str | None, Query(max_length=512)] = None,
    principal: Principal = _READ_PRINCIPAL,
    control: ControlPlaneApplication = _CONTROL_DEPENDENCY,
) -> DocumentPage | JSONResponse:
    if source_id is None:
        return _problem(
            request,
            status=400,
            code="MISSING_FILTER",
            title="Missing filter",
            detail="source_id is required: with external_id to look up one document, alone to list "
            "every document (active and retired) that sync identity owns.",
        )
    if external_id is None:
        # Authoritative current set for a sync client: every document of this source identity,
        # each with its searchable version (None for retired documents). Bounded, not paginated:
        # a sync source is a bounded set by construction (see openapi.yaml).
        try:
            listed = await control.list_documents_by_source(principal, source_id=source_id)
        except AuthorizationError as error:
            return _problem(
                request, status=403, code=error.code, title="Forbidden", detail=str(error)
            )
        return DocumentPage(items=[document_out(doc, active) for doc, active in listed])
    try:
        document, active_version = await control.get_document_by_source(
            principal, source_id=source_id, external_id=external_id
        )
    except AuthorizationError as error:
        return _problem(request, status=403, code=error.code, title="Forbidden", detail=str(error))
    except LookupError:
        return DocumentPage(items=[])
    return DocumentPage(items=[document_out(document, active_version)])


@router.get(
    "/documents/{document_id}",
    response_model=DocumentOut,
    responses={401: {"description": "Authentication required"}, 404: {"description": "Not found"}},
)
async def get_document(
    request: Request,
    document_id: UUID,
    principal: Principal = _READ_PRINCIPAL,
    control: ControlPlaneApplication = _CONTROL_DEPENDENCY,
) -> DocumentOut | JSONResponse:
    try:
        document, active_version = await control.get_document(principal, document_id)
    except AuthorizationError as error:
        return _problem(request, status=403, code=error.code, title="Forbidden", detail=str(error))
    except LookupError:
        return _problem(
            request,
            status=404,
            code="DOCUMENT_NOT_FOUND",
            title="Document not found",
            detail="The requested document was not found.",
        )
    return document_out(document, active_version)


@router.get(
    "/documents/{document_id}/versions",
    response_model=DocumentVersionPage,
    responses={401: {"description": "Authentication required"}, 404: {"description": "Not found"}},
)
async def list_document_versions(
    request: Request,
    document_id: UUID,
    principal: Principal = _READ_PRINCIPAL,
    control: ControlPlaneApplication = _CONTROL_DEPENDENCY,
) -> DocumentVersionPage | JSONResponse:
    try:
        versions = await control.list_document_versions(principal, document_id)
    except AuthorizationError as error:
        return _problem(request, status=403, code=error.code, title="Forbidden", detail=str(error))
    except LookupError:
        return _problem(
            request,
            status=404,
            code="DOCUMENT_NOT_FOUND",
            title="Document not found",
            detail="The requested document was not found.",
        )
    return DocumentVersionPage(items=[version_out(version) for version in versions])


@router.post(
    "/documents/{document_id}/retire",
    response_model=DocumentOut,
    responses={401: {"description": "Authentication required"}, 404: {"description": "Not found"}},
)
async def retire_document(
    request: Request,
    document_id: UUID,
    principal: Principal = _SYNC_PRINCIPAL,
    control: ControlPlaneApplication = _CONTROL_DEPENDENCY,
) -> DocumentOut | JSONResponse:
    try:
        document = await control.retire_document(principal, document_id)
    except AuthorizationError as error:
        return _problem(request, status=403, code=error.code, title="Forbidden", detail=str(error))
    except LookupError:
        return _problem(
            request,
            status=404,
            code="DOCUMENT_NOT_FOUND",
            title="Document not found",
            detail="The requested document was not found.",
        )
    return document_out(document, None)


@router.post(
    "/spaces/{space_id}/index/reconcile",
    response_model=SpaceIndexReconciliationOut,
    responses={
        401: {"description": "Authentication required"},
        403: {"description": "Forbidden"},
        404: {"description": "Space not found"},
        503: {"description": "Index backend unavailable"},
    },
)
async def reconcile_space_index(
    request: Request,
    space_id: UUID,
    principal: Principal = _SYNC_PRINCIPAL,
    control: ControlPlaneApplication = _CONTROL_DEPENDENCY,
    reconciler: SpaceIndexReconciler | None = _RECONCILER_DEPENDENCY,
) -> SpaceIndexReconciliationOut | JSONResponse:
    """Drop searchable points of superseded versions / retired documents in ONE space."""

    if reconciler is None:
        return _problem(
            request,
            status=503,
            code="INDEX_UNAVAILABLE",
            title="Index unavailable",
            detail="The derived index backend or the active embedding profile is not available.",
        )
    try:
        report = await control.reconcile_space_index(principal, space_id, reconciler)
    except AuthorizationError as error:
        return _problem(request, status=403, code=error.code, title="Forbidden", detail=str(error))
    except LookupError:
        return _problem(
            request,
            status=404,
            code="SPACE_NOT_FOUND",
            title="Space not found",
            detail="The requested knowledge space was not found.",
        )
    return reconciliation_out(report)


__all__ = [
    "get_document",
    "list_document_versions",
    "list_documents",
    "reconcile_space_index",
    "retire_document",
    "router",
]
