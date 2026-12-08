"""System Health screen: the real readiness probes, the real queue counts,
the active embedding profile and the running version -- nothing synthetic.
Admin/auditor roles only (operational, cross-space state)."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.exc import SQLAlchemyError

from ragcore import __version__
from ragcore.api.v1.control.dependencies import get_principal
from ragcore.application.jobs.models import JobStatus
from ragcore.config import get_settings
from ragcore.domain.authorization import Principal
from ragcore.domain.control import Role
from ragcore.infrastructure.parsers.docling_runtime import docling_available
from ragcore.web.shell import shell_context

_TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATE_DIR))
router = APIRouter(prefix="/admin", tags=["system"])
_PRINCIPAL_DEPENDENCY = Depends(get_principal)
_ALLOWED_ROLES = frozenset({Role.PLATFORM_ADMIN, Role.WORKSPACE_ADMIN, Role.AUDITOR})


@router.get("/system", response_class=HTMLResponse)
async def system_page(
    request: Request, principal: Principal = _PRINCIPAL_DEPENDENCY
) -> HTMLResponse:
    base = {
        "request": request,
        "title": "System Health",
        **shell_context(request, principal, active_nav="system"),
    }
    if not principal.roles.intersection(_ALLOWED_ROLES):
        return templates.TemplateResponse(
            request=request,
            name="error.html",
            context={
                **base,
                "state": "forbidden",
                "message": "You are not authorized to view system health.",
                "return_url": "/admin/dashboard",
                "return_label": "Return to dashboard",
            },
            status_code=403,
        )

    components: list[tuple[str, str, float | None, str | None]] = []
    checker = getattr(request.app.state, "readiness_checker", None)
    if checker is not None:
        try:
            result = await checker.check()
            components = [
                (
                    name,
                    "Healthy" if component.status == "ok" else "Unavailable",
                    component.latency_ms,
                    getattr(component, "error", None),
                )
                for name, component in sorted(result.components.items())
            ]
        except Exception:
            components = []

    queue: dict[str, int] | None = None
    repository = getattr(request.app.state, "job_repository", None)
    if repository is not None:
        # Same rule as the Jobs screen and the dashboard card: a workspace-
        # scoped operator sees their own queue, a platform administrator sees
        # the deployment's.
        scope = None if Role.PLATFORM_ADMIN in principal.roles else principal.workspace_id
        try:
            counts = await repository.status_counts(workspace_id=scope)
            queue = {
                "queued": counts.get(JobStatus.READY.value, 0),
                "running": counts.get(JobStatus.LEASED.value, 0),
                "retrying": counts.get(JobStatus.RETRY_WAIT.value, 0),
                "succeeded": counts.get(JobStatus.SUCCEEDED.value, 0),
                "failed": counts.get(JobStatus.TERMINAL.value, 0),
            }
        except SQLAlchemyError:
            queue = None

    embedding_profile = None
    embedding_selection = None
    resolver = getattr(request.app.state, "embedding_selection_service", None)
    if resolver is not None:
        try:
            selected = await resolver.resolve_active()
            embedding_profile = selected.profile
            embedding_selection = selected
        except Exception:
            embedding_profile = None
            embedding_selection = None

    settings = get_settings()
    return templates.TemplateResponse(
        request=request,
        name="system.html",
        context={
            **base,
            "components": components,
            "queue": queue,
            "queue_scope": "All workspaces"
            if Role.PLATFORM_ADMIN in principal.roles
            else "This workspace",
            "embedding_profile": embedding_profile,
            "embedding_selection": embedding_selection,
            "version": __version__,
            "environment": settings.env,
            "docling": docling_available(),
            "otel_enabled": settings.otel_enabled,
            "oidc_configured": getattr(request.app.state, "session_service", None) is not None,
        },
    )


__all__ = ["router"]
