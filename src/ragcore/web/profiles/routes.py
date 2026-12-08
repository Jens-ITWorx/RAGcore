"""Server-rendered profile-activation admin screen (ADR-006: Jinja2, one auth).

Read-only visibility plus a safe reversal action only: listing decisions and
rolling one back never needs a content source or a smoke runner, so both are
sound to expose directly over HTTP. Building a candidate collection from the
authoritative content is an operator-started worker job on its own page
(``rebuilds.py``, M11-02); promoting one is a separate cutover (M11-06).
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.exc import SQLAlchemyError

from ragcore.application.profiles import (
    ActivationDecisionNotFoundError,
    AlreadyRolledBackError,
    NotActivatedError,
    ProfileActivationService,
)
from ragcore.domain.authorization import Principal
from ragcore.domain.control import Role
from ragcore.web.shell import shell_context

from .dependencies import get_principal, get_profile_activation_service

_TEMPLATE_DIR = Path(__file__).resolve().parents[2] / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATE_DIR))

router = APIRouter(prefix="/admin/profiles", tags=["profiles-admin"])
_PRINCIPAL_DEPENDENCY = Depends(get_principal)
_SERVICE_DEPENDENCY = Depends(get_profile_activation_service)


def _context(
    request: Request, *, principal: Principal | None = None, **values: object
) -> dict[str, object]:
    return {
        "request": request,
        "title": "Profile Activation",
        "eyebrow": "Profile Activation",
        **shell_context(request, principal, active_nav="profiles"),
        **values,
    }


def _is_platform_admin(principal: Principal) -> bool:
    return Role.PLATFORM_ADMIN in principal.roles


def _forbidden(request: Request, principal: Principal) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="error.html",
        context=_context(
            request,
            principal=principal,
            state="forbidden",
            message="Only platform administrators may view or manage profile activations.",
            return_url="/admin/profiles",
            return_label="Return to Profile Activation",
        ),
        status_code=403,
    )


def _not_found(request: Request, principal: Principal) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="error.html",
        context=_context(
            request,
            principal=principal,
            state="empty",
            message="That activation decision was not found.",
            return_url="/admin/profiles",
            return_label="Return to Profile Activation",
        ),
        status_code=404,
    )


def _unavailable(request: Request, principal: Principal) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="error.html",
        context=_context(
            request,
            principal=principal,
            state="error",
            message="Profile activation decisions could not be loaded. Try again later.",
            return_url="/admin/profiles",
            return_label="Return to Profile Activation",
        ),
        status_code=503,
    )


def _conflict(request: Request, principal: Principal, message: str) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="error.html",
        context=_context(
            request,
            principal=principal,
            state="error",
            message=message,
            return_url="/admin/profiles",
        ),
        status_code=409,
    )


@router.get("", response_class=HTMLResponse)
async def profiles_page(
    request: Request,
    principal: Annotated[Principal, _PRINCIPAL_DEPENDENCY],
    service: Annotated[ProfileActivationService, _SERVICE_DEPENDENCY],
) -> HTMLResponse:
    if not _is_platform_admin(principal):
        return _forbidden(request, principal)
    try:
        decisions = await service.list_recent(limit=25)
    except SQLAlchemyError:
        return _unavailable(request, principal)
    return templates.TemplateResponse(
        request=request,
        name="profiles/list.html",
        context=_context(request, principal=principal, decisions=decisions),
    )


@router.post("/{decision_id}/rollback", response_class=HTMLResponse)
async def rollback_decision(
    request: Request,
    decision_id: UUID,
    principal: Annotated[Principal, _PRINCIPAL_DEPENDENCY],
    service: Annotated[ProfileActivationService, _SERVICE_DEPENDENCY],
) -> HTMLResponse:
    if not _is_platform_admin(principal):
        return _forbidden(request, principal)
    try:
        await service.rollback(decision_id)
    except ActivationDecisionNotFoundError:
        return _not_found(request, principal)
    except NotActivatedError:
        return _conflict(
            request, principal, "This decision was never activated and cannot be rolled back."
        )
    except AlreadyRolledBackError:
        return _conflict(request, principal, "This decision has already been rolled back.")
    except SQLAlchemyError:
        return _unavailable(request, principal)
    try:
        decisions = await service.list_recent(limit=25)
    except SQLAlchemyError:
        return _unavailable(request, principal)
    return templates.TemplateResponse(
        request=request,
        name="profiles/list.html",
        context=_context(request, principal=principal, decisions=decisions),
    )


__all__ = ["router"]
