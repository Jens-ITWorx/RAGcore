"""Send an unauthenticated browser navigation to the sign-in page.

Only a top-level ``GET`` of an admin screen that asks for HTML is redirected;
every API call, form post and non-HTML client keeps the stable 401 problem
document. The target is the fixed ``/login`` page, never a caller-supplied
URL, so this cannot become an open redirect.
"""

from __future__ import annotations

from fastapi import Request
from fastapi.responses import RedirectResponse

SIGN_IN_PATH = "/login"
_ADMIN_PREFIX = "/admin"


def sign_in_redirect(request: Request, status: int) -> RedirectResponse | None:
    if status != 401 or request.method != "GET":
        return None
    path = request.url.path
    if path != _ADMIN_PREFIX and not path.startswith(_ADMIN_PREFIX + "/"):
        return None
    if "text/html" not in request.headers.get("accept", ""):
        return None
    return RedirectResponse(SIGN_IN_PATH, status_code=303)


__all__ = ["SIGN_IN_PATH", "sign_in_redirect"]
