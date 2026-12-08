"""Request-scoped upload infrastructure dependencies."""

from __future__ import annotations

from typing import cast

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.api.v1.control.dependencies import (
    ControlAPIProblem,
    get_credential_service,
)
from ragcore.application.identity.credentials import ServiceAccountCredentialService
from ragcore.application.jobs import JobService
from ragcore.config import get_settings
from ragcore.domain.authorization import Principal, PrincipalType
from ragcore.domain.control import Role, Scope
from ragcore.infrastructure.blob import FilesystemBlobStorage
from ragcore.infrastructure.connectors.upload import (
    DEFAULT_UPLOAD_MAX_BYTES,
    UploadIdempotencyStore,
    UploadPolicy,
    UploadService,
)
from ragcore.infrastructure.database.jobs import PostgresJobRepository

_CREDENTIAL_SERVICE_DEPENDENCY = Depends(get_credential_service)


async def get_upload_principal(
    request: Request,
    credential_service: ServiceAccountCredentialService = _CREDENTIAL_SERVICE_DEPENDENCY,
) -> Principal:
    """Authenticate the upload caller from a session principal or a bearer token.

    Uploads are the one route family machine callers (e.g. n8n) hit directly with
    a service-account token rather than a browser session, so unlike the rest of
    the control plane this dependency also accepts `Authorization: Bearer <token>`
    and maps it to an equivalent Principal instead of requiring a session cookie.
    """

    principal = getattr(request.state, "principal", None)
    if isinstance(principal, Principal):
        return principal

    authorization = request.headers.get("authorization", "")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() == "bearer" and token:
        authenticated = await credential_service.authenticate(
            token, required_scopes=[Scope.SOURCES_SYNC]
        )
        if authenticated is not None:
            return Principal(
                id=authenticated.service_account_id,
                workspace_id=authenticated.workspace_id,
                principal_type=PrincipalType.SERVICE_ACCOUNT,
                roles=frozenset({Role.EDITOR}),
            )

    raise ControlAPIProblem(
        401,
        "AUTHENTICATION_REQUIRED",
        "Authentication required",
        "Authentication is required.",
    )


def get_upload_service(request: Request) -> UploadService:
    """Build the upload service over the configured storage and job ports."""

    factory = getattr(request.app.state, "session_factory", None)
    if not isinstance(factory, async_sessionmaker):
        raise ControlAPIProblem(
            503,
            "UPLOAD_UNAVAILABLE",
            "Upload unavailable",
            "The upload service is unavailable.",
        )
    settings = get_settings()
    store = getattr(request.app.state, "upload_idempotency", None)
    if not isinstance(store, UploadIdempotencyStore):
        store = UploadIdempotencyStore()
        request.app.state.upload_idempotency = store
    return UploadService(
        FilesystemBlobStorage(settings.blob_root, max_size=DEFAULT_UPLOAD_MAX_BYTES),
        JobService(PostgresJobRepository(cast(async_sessionmaker[AsyncSession], factory))),
        policy=UploadPolicy(max_bytes=DEFAULT_UPLOAD_MAX_BYTES),
        idempotency=store,
    )


__all__ = ["get_upload_service"]
