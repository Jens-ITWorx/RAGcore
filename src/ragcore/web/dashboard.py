"""Server-rendered admin dashboard: a real, never-fabricated workspace overview.

Every figure shown here comes from an actual service call for the signed-in
principal's own workspace. Where a principal lacks the permission for a
section (e.g. a Space Manager cannot list applications), or the backing
service is unavailable, the card says so explicitly rather than showing a
zero or omitting the section silently -- a missing feature must never look
identical to "nothing there yet".
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.exc import SQLAlchemyError

from ragcore.api.v1.control.dependencies import get_control_application, get_principal
from ragcore.application.authorization import AuthorizationService
from ragcore.application.control.api import ControlPlaneApplication
from ragcore.application.profiles import ActivationDecision
from ragcore.domain.authorization import AuthorizationError, Permission, Principal, PrincipalType
from ragcore.domain.control import Role
from ragcore.web.shell import shell_context

_TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATE_DIR))
router = APIRouter(prefix="/admin", tags=["dashboard"])
_PRINCIPAL_DEPENDENCY = Depends(get_principal)
_CONTROL_DEPENDENCY = Depends(get_control_application)

CardState = Literal["ok", "empty", "restricted", "unavailable"]


@dataclass(frozen=True, slots=True)
class CountCard:
    state: CardState
    count: int | None = None
    preview: tuple[str, ...] = field(default_factory=tuple)


async def _count_card[T](
    call: Awaitable[tuple[T, ...]], label: Callable[[T], str] = str
) -> CountCard:
    try:
        items = await call
    except AuthorizationError:
        return CountCard(state="restricted")
    except SQLAlchemyError:
        return CountCard(state="unavailable")
    count = len(items)
    preview = tuple(label(item) for item in items[:3])
    return CountCard(state="ok" if count else "empty", count=count, preview=preview)


async def _system_health(request: Request) -> tuple[tuple[str, str, float | None], ...]:
    """(component, state, latency_ms) rows from the real readiness checker.

    Returns an empty tuple when no checker is wired (tests, degraded boot);
    the template then says "Not instrumented" instead of inventing state.
    """

    checker = getattr(request.app.state, "readiness_checker", None)
    if checker is None:
        return ()
    try:
        result = await checker.check()
    except Exception:
        return ()
    return tuple(
        (
            name,
            "Healthy" if component.status == "ok" else "Unavailable",
            component.latency_ms,
        )
        for name, component in sorted(result.components.items())
    )


async def _job_summary(request: Request, principal: Principal) -> dict[str, int] | None:
    """Queue counts for the viewer's own scope.

    A count is tenant data: "eleven jobs failed" describes activity a foreign
    operator has no business observing, even with every individual job hidden.
    Only a platform administrator gets the global figure.
    """

    repository = getattr(request.app.state, "job_repository", None)
    if repository is None:
        return None
    scope = None if Role.PLATFORM_ADMIN in principal.roles else principal.workspace_id
    try:
        counts = await repository.status_counts(workspace_id=scope)
    except SQLAlchemyError:
        return None
    return {
        "queued": counts.get("ready", 0),
        "running": counts.get("leased", 0),
        "retrying": counts.get("retry_wait", 0),
        "failed": counts.get("terminal", 0),
        "succeeded": counts.get("succeeded", 0),
    }


@router.get("/dashboard", response_class=HTMLResponse)
async def dashboard(
    request: Request,
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    service: ControlPlaneApplication = _CONTROL_DEPENDENCY,
) -> HTMLResponse:
    applications = await _count_card(service.list_applications(principal), label=lambda a: a.name)
    spaces = await _count_card(service.list_spaces(principal), label=lambda s: s.name)
    policies = await _count_card(service.list_policies(principal), label=lambda p: p.operation)

    oidc_configured = getattr(request.app.state, "session_service", None) is not None
    system_health = await _system_health(request)
    job_summary = await _job_summary(request, principal)

    is_platform_admin = Role.PLATFORM_ADMIN in principal.roles
    latest_decision: ActivationDecision | None = None
    profile_state: CardState = "restricted"
    if is_platform_admin:
        profile_service = getattr(request.app.state, "profile_activation_service", None)
        if profile_service is None:
            profile_state = "unavailable"
        else:
            try:
                recent = await profile_service.list_recent(limit=1)
            except SQLAlchemyError:
                profile_state = "unavailable"
            else:
                latest_decision = recent[0] if recent else None
                profile_state = "ok" if latest_decision else "empty"

    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "request": request,
            "title": "Dashboard",
            "eyebrow": "Overview",
            **shell_context(request, principal, active_nav="dashboard"),
            "job_scope": "All workspaces" if is_platform_admin else "This workspace",
            "applications": applications,
            "spaces": spaces,
            "policies": policies,
            "oidc_configured": oidc_configured,
            "system_health": system_health,
            "job_summary": job_summary,
            "profile_state": profile_state,
            "latest_decision": latest_decision,
            "is_platform_admin": is_platform_admin,
            "can_answer": principal.principal_type is PrincipalType.HUMAN
            and AuthorizationService().can(
                principal, Permission.ANSWER, resource_workspace_id=principal.workspace_id
            ),
        },
    )


__all__ = ["router"]
