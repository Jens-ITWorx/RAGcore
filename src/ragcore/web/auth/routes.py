"""OIDC login/callback/logout routes: the authorization-code + PKCE dance."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.responses import RedirectResponse

from ragcore.api.v1.control.dependencies import ControlAPIProblem
from ragcore.application.auth import (
    DEFAULT_PENDING_LOGIN_TTL,
    InvalidStateError,
    SessionService,
    SignedTokenCodec,
    decode_pending_login,
    encode_pending_login,
    encode_session,
)
from ragcore.domain.auth import AuthError, Session
from ragcore.web.auth.dependencies import (
    PENDING_LOGIN_COOKIE_NAME,
    SESSION_COOKIE_NAME,
    get_session_codec,
    get_session_service,
    require_csrf,
)

router = APIRouter(prefix="/auth", tags=["auth"])
_SESSION_SERVICE_DEPENDENCY = Depends(get_session_service)
_SESSION_CODEC_DEPENDENCY = Depends(get_session_codec)
_CSRF_DEPENDENCY = Depends(require_csrf)


def _redirect_uri(request: Request) -> str:
    return str(request.url_for("auth_callback"))


def _set_cookie(
    response: RedirectResponse, *, name: str, value: str, secure: bool, max_age: int
) -> None:
    response.set_cookie(
        name,
        value,
        max_age=max_age,
        httponly=True,
        secure=secure,
        samesite="lax",
        path="/",
    )


@router.get("/login")
async def login(
    request: Request,
    service: Annotated[SessionService, _SESSION_SERVICE_DEPENDENCY],
    codec: Annotated[SignedTokenCodec, _SESSION_CODEC_DEPENDENCY],
) -> RedirectResponse:
    start = await service.start_login(redirect_uri=_redirect_uri(request))
    response = RedirectResponse(start.redirect_url, status_code=302)
    expires_at = datetime.now(UTC) + DEFAULT_PENDING_LOGIN_TTL
    token = encode_pending_login(start.pending, codec=codec, expires_at=expires_at)
    _set_cookie(
        response,
        name=PENDING_LOGIN_COOKIE_NAME,
        value=token,
        secure=request.url.scheme == "https",
        max_age=int(DEFAULT_PENDING_LOGIN_TTL.total_seconds()),
    )
    return response


@router.get("/callback", name="auth_callback")
async def callback(
    request: Request,
    code: str,
    state: str,
    service: Annotated[SessionService, _SESSION_SERVICE_DEPENDENCY],
    codec: Annotated[SignedTokenCodec, _SESSION_CODEC_DEPENDENCY],
) -> RedirectResponse:
    pending_token = request.cookies.get(PENDING_LOGIN_COOKIE_NAME)
    if not pending_token:
        raise ControlAPIProblem(
            400,
            "LOGIN_EXPIRED",
            "Login attempt expired",
            "Restart the login flow; the pending login could not be found.",
        )
    try:
        pending = decode_pending_login(pending_token, codec=codec)
        session = await service.complete_login(
            code=code,
            state=state,
            pending=pending,
            redirect_uri=_redirect_uri(request),
        )
    except InvalidStateError as error:
        raise ControlAPIProblem(
            400,
            "INVALID_STATE",
            "Invalid login callback",
            "The login callback did not match the pending login.",
        ) from error
    except AuthError as error:
        raise ControlAPIProblem(
            400,
            "LOGIN_FAILED",
            "Login failed",
            "The identity provider's response could not be validated.",
        ) from error

    response = RedirectResponse("/admin/dashboard", status_code=302)
    response.delete_cookie(PENDING_LOGIN_COOKIE_NAME, path="/")
    token = encode_session(session, codec=codec)
    _set_cookie(
        response,
        name=SESSION_COOKIE_NAME,
        value=token,
        secure=request.url.scheme == "https",
        max_age=int((session.expires_at - session.issued_at).total_seconds()),
    )
    return response


@router.post("/logout")
async def logout(session: Annotated[Session, _CSRF_DEPENDENCY]) -> RedirectResponse:
    # Land on the branded /login screen, not /auth/login directly -- the
    # latter is a technical OIDC-start endpoint, not a page a signed-out
    # visitor should be dropped on.
    response = RedirectResponse("/login", status_code=302)
    response.delete_cookie(SESSION_COOKIE_NAME, path="/")
    return response


__all__ = ["router"]
