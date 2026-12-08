"""Fail-closed dependencies for control-plane routes."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import cast
from uuid import UUID

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.application.authorization import AuthorizationService
from ragcore.application.control.api import ControlPlaneApplication
from ragcore.application.identity.credentials import ServiceAccountCredentialService
from ragcore.config import get_settings
from ragcore.domain.authorization import Principal
from ragcore.domain.control import ServiceAccount
from ragcore.infrastructure.database.content import PostgresDocumentRepository
from ragcore.infrastructure.database.control import ControlPlaneRepository
from ragcore.infrastructure.database.identity.repository import PostgresCredentialRepository


class ControlAPIProblem(Exception):
    """Stable problem-details error raised before entering a use case."""

    def __init__(self, status: int, code: str, title: str, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.code = code
        self.title = title
        self.detail = detail


def get_principal(request: Request) -> Principal:
    """Read the authenticated principal installed by the auth boundary."""

    principal = getattr(request.state, "principal", None)
    if not isinstance(principal, Principal):
        raise ControlAPIProblem(
            401,
            "AUTHENTICATION_REQUIRED",
            "Authentication required",
            "Authentication is required.",
        )
    return principal


async def get_control_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Yield one request-scoped, transactional DB session shared by every control-plane
    dependency for this request.

    Control-plane use cases are routinely composed within a single request (e.g. create a
    service account, then immediately issue a credential for it). Each dependency used to
    open its own `factory.begin()` transaction, so a write in one was invisible to a read
    in the other under READ COMMITTED isolation until the first transaction committed —
    which happens only after the endpoint returns. That made every fresh-service-account
    credential issuance fail. Depending on this single cached session instead fixes it.
    """

    factory = getattr(request.app.state, "session_factory", None)
    if not isinstance(factory, async_sessionmaker):
        raise ControlAPIProblem(
            503,
            "CONTROL_PLANE_UNAVAILABLE",
            "Control plane unavailable",
            "The control plane is unavailable.",
        )
    async with factory.begin() as session:
        yield cast(AsyncSession, session)


_CONTROL_SESSION_DEPENDENCY = Depends(get_control_session)


async def get_control_application(
    request: Request,
    session: AsyncSession = _CONTROL_SESSION_DEPENDENCY,
) -> ControlPlaneApplication:
    """Create one request-scoped application service over the shared DB session.

    The document repository is built from the app-wide session factory rather
    than the shared request session: it opens its own short-lived sessions per
    call, which is fine for read-only document listing (unlike the
    credential-issuance case above, nothing here composes a document read with
    a control-plane write within the same request).
    """

    factory = cast(async_sessionmaker[AsyncSession], request.app.state.session_factory)
    return ControlPlaneApplication(
        ControlPlaneRepository(session),
        AuthorizationService(),
        document_repository=PostgresDocumentRepository(factory),
    )


async def get_credential_service(
    session: AsyncSession = _CONTROL_SESSION_DEPENDENCY,
) -> ServiceAccountCredentialService:
    """Provide a transactional credential service backed by the shared DB session."""

    settings = get_settings()
    control_repository = ControlPlaneRepository(session)

    async def load_service_account(service_account_id: UUID) -> ServiceAccount | None:
        return await control_repository.get_service_account_by_id(service_account_id)

    return ServiceAccountCredentialService(
        PostgresCredentialRepository(session),
        settings.api_token_pepper.get_secret_value(),
        load_service_account,
    )


__all__ = [
    "ControlAPIProblem",
    "get_control_application",
    "get_control_session",
    "get_credential_service",
    "get_principal",
]
