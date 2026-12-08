"""Shared Bearer-token authentication fallback for machine-to-machine callers.

Session-cookie auth (`get_principal`) is the default across the control plane. Routes that
must also be reachable by a service account without a browser session (n8n and similar
automation) can additionally accept `Authorization: Bearer <token>` by depending on
`bearer_principal(required_scope)` instead of `get_principal` directly. Mirrors the pattern
already used by `api/v1/uploads/dependencies.py::get_upload_principal`.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Annotated

from fastapi import Depends, Request

from ragcore.api.v1.control.dependencies import (
    ControlAPIProblem,
    get_credential_service,
)
from ragcore.application.identity.credentials import ServiceAccountCredentialService
from ragcore.domain.authorization import Principal, PrincipalType
from ragcore.domain.control import Role, Scope

_CREDENTIAL_SERVICE_DEPENDENCY = Depends(get_credential_service)


def bearer_principal(
    required_scope: Scope,
    *alternative_scopes: Scope,
) -> Callable[[Request, ServiceAccountCredentialService], Awaitable[Principal]]:
    """Build a dependency that accepts a session principal or a scoped Bearer token.

    ``alternative_scopes`` lets a route accept any ONE of several scopes (a sync
    client holding only ``sources:sync`` may read the identity/version of the
    documents it manages without also being granted ``documents:read``); each
    scope is checked on its own, never as a combined requirement.
    """

    async def dependency(
        request: Request,
        credential_service: Annotated[
            ServiceAccountCredentialService, _CREDENTIAL_SERVICE_DEPENDENCY
        ],
    ) -> Principal:
        principal = getattr(request.state, "principal", None)
        if isinstance(principal, Principal):
            return principal

        authorization = request.headers.get("authorization", "")
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() == "bearer" and token:
            for scope in (required_scope, *alternative_scopes):
                authenticated = await credential_service.authenticate(
                    token, required_scopes=[scope]
                )
                if authenticated is not None:
                    return Principal(
                        id=authenticated.service_account_id,
                        workspace_id=authenticated.workspace_id,
                        principal_type=PrincipalType.SERVICE_ACCOUNT,
                        roles=frozenset({Role.EDITOR}),
                        application_id=authenticated.application_id,
                    )

        raise ControlAPIProblem(
            401,
            "AUTHENTICATION_REQUIRED",
            "Authentication required",
            "Authentication is required.",
        )

    return dependency


__all__ = ["bearer_principal"]
