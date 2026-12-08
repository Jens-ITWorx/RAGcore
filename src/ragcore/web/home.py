"""Public entry points: the "/" root redirect and the "/login" landing page."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from ragcore.config import get_settings
from ragcore.domain.authorization import Principal

_TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATE_DIR))

router = APIRouter(tags=["home"])


def _signed_in(request: Request) -> bool:
    return isinstance(getattr(request.state, "principal", None), Principal)


@router.get("/", include_in_schema=False)
async def root(request: Request) -> RedirectResponse:
    target = "/admin/dashboard" if _signed_in(request) else "/login"
    return RedirectResponse(target, status_code=302)


@router.get("/login", response_class=HTMLResponse, response_model=None)
async def login_page(request: Request) -> HTMLResponse | RedirectResponse:
    if _signed_in(request):
        return RedirectResponse("/admin/dashboard", status_code=302)
    oidc_configured = getattr(request.app.state, "session_service", None) is not None
    return templates.TemplateResponse(
        request=request,
        name="login.html",
        context={
            "request": request,
            "title": "Sign in",
            "oidc_configured": oidc_configured,
            "environment": get_settings().env,
        },
    )


__all__ = ["router"]
