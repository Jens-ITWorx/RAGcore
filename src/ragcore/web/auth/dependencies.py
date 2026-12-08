"""Cookie-backed session dependencies and CSRF enforcement for web routes."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from ragcore.api.v1.control.dependencies import ControlAPIProblem
from ragcore.application.auth import (
    SessionService,
    SignedTokenCodec,
    decode_session,
    verify_csrf_token,
)
from ragcore.domain.auth import AuthError, Session

SESSION_COOKIE_NAME = "ragcore_session"
PENDING_LOGIN_COOKIE_NAME = "ragcore_pending_login"
CSRF_HEADER_NAME = "x-csrf-token"


def get_session_codec(request: Request) -> SignedTokenCodec:
    codec = getattr(request.app.state, "auth_session_codec", None)
    if not isinstance(codec, SignedTokenCodec):
        raise ControlAPIProblem(
            503,
            "AUTH_UNAVAILABLE",
            "Authentication unavailable",
            "The authentication service is unavailable.",
        )
    return codec


def get_session_service(request: Request) -> SessionService:
    service = getattr(request.app.state, "session_service", None)
    if not isinstance(service, SessionService):
        raise ControlAPIProblem(
            503,
            "AUTH_UNAVAILABLE",
            "Authentication unavailable",
            "The authentication service is unavailable.",
        )
    return service


def get_current_session(
    request: Request, codec: Annotated[SignedTokenCodec, Depends(get_session_codec)]
) -> Session | None:
    """Return the caller's session if the cookie is present, signed and unexpired.

    Takes ``codec`` as an injected FastAPI dependency (rather than calling
    ``get_session_codec`` directly) so that tests overriding it via
    ``app.dependency_overrides`` -- the same mechanism every other API
    module in this codebase already relies on -- actually take effect here
    too; a plain function call would silently bypass the override.
    """

    token = request.cookies.get(SESSION_COOKIE_NAME)
    if not token:
        return None
    try:
        session = decode_session(token, codec=codec)
    except AuthError:
        return None
    return None if session.is_expired else session


def require_session(
    session: Annotated[Session | None, Depends(get_current_session)],
) -> Session:
    """Fail closed with 401 if there is no valid, unexpired session."""

    if session is None:
        raise ControlAPIProblem(
            401,
            "AUTHENTICATION_REQUIRED",
            "Authentication required",
            "A valid session is required.",
        )
    return session


def require_csrf(
    request: Request, session: Annotated[Session, Depends(require_session)]
) -> Session:
    """Double-submit CSRF check for a state-changing action on an authenticated session."""

    presented = request.headers.get(CSRF_HEADER_NAME, "")
    if not presented or not verify_csrf_token(session=session, presented_token=presented):
        raise ControlAPIProblem(
            403,
            "CSRF_TOKEN_INVALID",
            "Forbidden",
            "A valid CSRF token is required for this action.",
        )
    return session


__all__ = [
    "CSRF_HEADER_NAME",
    "PENDING_LOGIN_COOKIE_NAME",
    "SESSION_COOKIE_NAME",
    "get_current_session",
    "get_session_codec",
    "get_session_service",
    "require_csrf",
    "require_session",
]
