"""Fail-closed dependencies and real wiring for the Query Lab admin surface."""

from __future__ import annotations

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.api.v1.control.dependencies import ControlAPIProblem, get_principal
from ragcore.api.v1.search.service import AuthorizationInputs
from ragcore.domain.authorization import Principal, PrincipalType
from ragcore.infrastructure.database.control import ControlPlaneRepository

from .service import QueryLabService


class ControlPlaneAuthorizationInputsProvider:
    """Load the spaces/grants/application a principal's workspace currently has.

    Shared by Query Lab (human-admin-only) and the real `/v1/search`,
    `/v1/context`, `/v1/answers` wiring, which also serves
    ``SERVICE_ACCOUNT`` principals authenticated via
    ``bearer_principal()``. A human principal has no ``Application``
    context, so only the workspace's active spaces and this human's own
    ``UserGrant``s are loaded (workspace-level ``Grant``s only apply
    alongside an ``Application``). A service-account principal carries
    ``Principal.application_id`` (the `Application` its bearer credential
    belongs to); for it, the owning `Application` and the workspace's
    `Grant`s are loaded instead, so `EffectiveSpaceResolver` can resolve
    that application's default spaces and any spaces explicitly granted to
    it -- without this, every service-account search/context/answers call
    always resolved to zero effective spaces, regardless of what it
    requested.
    """

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def load(self, principal: Principal) -> AuthorizationInputs:
        async with self._session_factory() as session:
            repository = ControlPlaneRepository(session)
            spaces = await repository.list_spaces(principal.workspace_id)
            if principal.principal_type is PrincipalType.HUMAN:
                user_grants = await repository.list_user_grants(principal.workspace_id)
                return AuthorizationInputs(
                    spaces=spaces, grants=(), user_grants=user_grants, application=None
                )
            application = (
                await repository.get_application(principal.application_id, principal.workspace_id)
                if principal.application_id is not None
                else None
            )
            grants = await repository.list_grants(principal.workspace_id) if application else ()
            return AuthorizationInputs(
                spaces=spaces, grants=grants, user_grants=(), application=application
            )


def get_query_lab_service(request: Request) -> QueryLabService:
    service = getattr(request.app.state, "query_lab_service", None)
    if not isinstance(service, QueryLabService):
        raise ControlAPIProblem(
            503,
            "QUERY_LAB_UNAVAILABLE",
            "Query Lab unavailable",
            "Query Lab is unavailable.",
        )
    return service


__all__ = [
    "ControlAPIProblem",
    "ControlPlaneAuthorizationInputsProvider",
    "get_principal",
    "get_query_lab_service",
]
