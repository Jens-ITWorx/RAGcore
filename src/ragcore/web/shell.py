"""Shared page-shell context: signed-in principal, role label, active nav, sign-out.

Every server-rendered admin screen extends the same sidebar/topbar shell in
``base.html`` and needs to know who is signed in, which nav entry to
highlight, and (when a real browser session cookie is present) a CSRF token
so the shell's "Sign out" control can call the CSRF-protected
``POST /auth/logout`` route. Centralizing that here means each route
module's own ``_context`` helper only has to merge this dict in, rather than
re-deriving role display or session-decoding logic per module.
"""

from __future__ import annotations

from fastapi import Request

from ragcore.application.auth import SignedTokenCodec, decode_session
from ragcore.config import get_settings
from ragcore.domain.auth import AuthError
from ragcore.domain.authorization import Principal
from ragcore.domain.control import Role
from ragcore.web.auth.dependencies import SESSION_COOKIE_NAME

_ROLE_LABELS: dict[Role, str] = {
    Role.PLATFORM_ADMIN: "Platform Admin",
    Role.WORKSPACE_ADMIN: "Workspace Admin",
    Role.SPACE_MANAGER: "Space Manager",
    Role.EDITOR: "Editor",
    Role.VIEWER: "Viewer",
    Role.AUDITOR: "Auditor",
}


def primary_role_label(principal: Principal) -> str:
    """Return the most senior role held, matching ``Role``'s declared order."""

    for role in Role:
        if role in principal.roles:
            return _ROLE_LABELS[role]
    return "No role assigned"


def _csrf_token_for_request(request: Request) -> str | None:
    """Best-effort CSRF token for the shell's sign-out form.

    Only present when the request actually carries a real, valid
    ``ragcore_session`` cookie (a genuine browser session) -- tests that
    inject a ``Principal`` directly via ``app.dependency_overrides`` never
    set that cookie, so this quietly returns ``None`` for them and the
    sign-out control stays hidden rather than rendering a button that would
    always 403.
    """

    codec = getattr(request.app.state, "auth_session_codec", None)
    if not isinstance(codec, SignedTokenCodec):
        return None
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if not token:
        return None
    try:
        session = decode_session(token, codec=codec)
    except AuthError:
        return None
    if session.is_expired:
        return None
    return session.csrf_token


def shell_context(
    request: Request,
    principal: Principal | None,
    *,
    active_nav: str,
    breadcrumbs: tuple[tuple[str, str | None], ...] = (),
) -> dict[str, object]:
    """Build the context every shelled template needs.

    ``breadcrumbs`` is a tuple of ``(label, url)`` pairs for secondary/detail
    screens reached from a list screen (e.g. issuing a credential, viewing
    one space's grants); top-level nav destinations pass none, matching the
    route contract's "breadcrumbs on secondary/detail screens" rule. The
    final crumb should use ``url=None`` -- it names the current page and is
    rendered unlinked.
    """

    return {
        "principal": principal,
        "principal_role_label": primary_role_label(principal) if principal else None,
        "active_nav": active_nav,
        "csrf_token": _csrf_token_for_request(request) if principal else None,
        "breadcrumbs": breadcrumbs,
        "environment": get_settings().env,
    }


__all__ = ["primary_role_label", "shell_context"]
