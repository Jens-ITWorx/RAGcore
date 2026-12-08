"""Start and observe an authoritative shadow rebuild (M11-02).

A platform administrator queues a rebuild of a registered embedding profile
into its own new collection; the worker runs it. The page shows the durable
operation log (status, every saga step, the failure code) so progress and
failure survive restarts and are visible from any app replica. Cutover is not
offered here: search keeps reading the selected collection.
"""

from __future__ import annotations

from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from sqlalchemy.exc import SQLAlchemyError

from ragcore.application.indexes.rebuild_job import IndexRebuildRefused, IndexRebuildService
from ragcore.domain.authorization import Principal
from ragcore.web.shell import shell_context

from .dependencies import get_index_rebuild_service, get_principal, require_profiles_csrf
from .routes import templates

router = APIRouter(prefix="/admin/profiles/rebuilds", tags=["profiles-admin"])
_PRINCIPAL = Depends(get_principal)
_SERVICE = Depends(get_index_rebuild_service)
_CSRF = Depends(require_profiles_csrf)
_PAGE = "/admin/profiles/rebuilds"
_REFUSAL_STATUS = {"forbidden": 403, "profile_not_found": 404}


def _context(request: Request, principal: Principal, **values: object) -> dict[str, object]:
    return {
        "request": request,
        "title": "Index Rebuilds",
        "eyebrow": "Profile Activation",
        **shell_context(
            request,
            principal,
            active_nav="profiles",
            breadcrumbs=(("Profile Activation", "/admin/profiles"), ("Index Rebuilds", None)),
        ),
        **values,
    }


def _message(
    request: Request, principal: Principal, *, status: int, state: str, message: str
) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="error.html",
        context=_context(
            request,
            principal,
            state=state,
            message=message,
            return_url=_PAGE,
            return_label="Return to Index Rebuilds",
        ),
        status_code=status,
    )


def _refused(request: Request, principal: Principal, refusal: IndexRebuildRefused) -> HTMLResponse:
    status = _REFUSAL_STATUS.get(refusal.code, 409)
    state = "forbidden" if status == 403 else "empty" if status == 404 else "error"
    return _message(request, principal, status=status, state=state, message=refusal.message)


def _unavailable(request: Request, principal: Principal) -> HTMLResponse:
    return _message(
        request,
        principal,
        status=503,
        state="error",
        message="Index rebuilds could not be loaded. Try again later.",
    )


@router.get("", response_class=HTMLResponse)
async def rebuilds_page(
    request: Request,
    principal: Annotated[Principal, _PRINCIPAL],
    service: Annotated[IndexRebuildService, _SERVICE],
    queued: UUID | None = None,
) -> HTMLResponse:
    try:
        overview = await service.overview(principal)
    except IndexRebuildRefused as refusal:
        return _refused(request, principal, refusal)
    except SQLAlchemyError:
        return _unavailable(request, principal)
    return templates.TemplateResponse(
        request=request,
        name="profiles/rebuilds.html",
        context=_context(
            request,
            principal,
            overview=overview,
            queued=queued,
            request_id=uuid4(),
        ),
    )


@router.post("", response_class=HTMLResponse)
async def request_rebuild(
    request: Request,
    principal: Annotated[Principal, _PRINCIPAL],
    service: Annotated[IndexRebuildService, _SERVICE],
    _csrf: Annotated[None, _CSRF],
    embedding_profile_id: Annotated[UUID, Form()],
    request_id: Annotated[UUID, Form()],
) -> Response:
    try:
        job = await service.request(
            principal, embedding_profile_id=embedding_profile_id, request_id=request_id
        )
    except IndexRebuildRefused as refusal:
        return _refused(request, principal, refusal)
    except SQLAlchemyError:
        return _unavailable(request, principal)
    return RedirectResponse(f"{_PAGE}?queued={job.id}", status_code=303)


__all__ = ["router"]
