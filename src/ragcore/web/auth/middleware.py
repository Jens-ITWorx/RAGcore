"""Populate ``request.state.principal`` from a verified session cookie.

``web.auth``'s own routes (``/auth/login``, ``/auth/callback``) mint a real,
signed session cookie, but until now nothing outside that package ever read
it back: every other module's ``get_principal`` dependency only ever saw
whatever a caller or test explicitly set on ``request.state``. This
middleware closes that gap for real requests, without changing test
behavior at all -- every existing test overrides the ``get_principal``
dependency directly via ``app.dependency_overrides``, which bypasses
``request.state`` entirely regardless of what this middleware does.

Reuses the exact cookie name and decode path
``web.auth.dependencies.get_current_session`` already uses and this
codebase already tests, rather than re-deriving it: an invalid, tampered,
or expired cookie simply leaves ``request.state.principal`` unset -- the
same null-on-any-``AuthError`` behavior ``get_current_session`` has -- and
``get_principal``'s existing fail-closed 401 is what actually enforces
"authentication required" downstream. This middleware only ever adds a
principal; it never rejects a request itself.
"""

from __future__ import annotations

from starlette.requests import Request
from starlette.types import ASGIApp, Receive, Scope, Send

from ragcore.application.auth import SignedTokenCodec, decode_session
from ragcore.domain.auth import AuthError, Session, principal_id_for_subject
from ragcore.domain.authorization import Principal, PrincipalType
from ragcore.web.auth.dependencies import SESSION_COOKIE_NAME


class SessionAuthenticationMiddleware:
    """Attach the caller's ``Principal`` to every request with a valid session cookie."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        codec = getattr(scope.get("app"), "state", None)
        codec = getattr(codec, "auth_session_codec", None) if codec is not None else None
        if isinstance(codec, SignedTokenCodec):
            request = Request(scope, receive)
            token = request.cookies.get(SESSION_COOKIE_NAME)
            if token:
                principal = _principal_from_token(token, codec)
                if principal is not None:
                    scope.setdefault("state", {})["principal"] = principal

        await self.app(scope, receive, send)


def _principal_from_token(token: str, codec: SignedTokenCodec) -> Principal | None:
    try:
        session = decode_session(token, codec=codec)
    except AuthError:
        return None
    if session.is_expired:
        return None
    return _principal_from_session(session)


def _principal_from_session(session: Session) -> Principal:
    return Principal(
        id=principal_id_for_subject(session.subject),
        workspace_id=session.workspace_id,
        principal_type=PrincipalType.HUMAN,
        roles=session.roles,
    )


__all__ = ["SessionAuthenticationMiddleware"]
