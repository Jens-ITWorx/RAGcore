"""Fail-closed dependencies and real wiring for the answer workspace."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import Depends, Form, Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.api.v1.control.dependencies import ControlAPIProblem, get_principal
from ragcore.application.auth import verify_csrf_token
from ragcore.domain.auth import Session, principal_id_for_subject
from ragcore.domain.authorization import Principal
from ragcore.infrastructure.database.control import ControlPlaneRepository
from ragcore.web.answer.workspace import AnswerWorkspaceData, AnswerWorkspaceService
from ragcore.web.auth.dependencies import get_current_session


class ControlPlaneAnswerDirectory:
    """Read one workspace's applications, spaces and application grants."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def load(self, workspace_id: UUID) -> AnswerWorkspaceData:
        async with self._session_factory() as session:
            repository = ControlPlaneRepository(session)
            return AnswerWorkspaceData(
                applications=await repository.list_applications(workspace_id),
                spaces=await repository.list_spaces(workspace_id),
                grants=await repository.list_grants(workspace_id),
            )


def get_answer_workspace_service(request: Request) -> AnswerWorkspaceService:
    service = getattr(request.app.state, "answer_workspace_service", None)
    if not isinstance(service, AnswerWorkspaceService):
        raise ControlAPIProblem(
            503,
            "ANSWER_WORKSPACE_UNAVAILABLE",
            "Answer workspace unavailable",
            "The answer workspace is unavailable.",
        )
    return service


def _csrf_rejected() -> ControlAPIProblem:
    return ControlAPIProblem(
        403,
        "CSRF_TOKEN_INVALID",
        "Forbidden",
        "A valid CSRF token is required for this action.",
    )


def require_answer_csrf(
    principal: Annotated[Principal, Depends(get_principal)],
    session: Annotated[Session | None, Depends(get_current_session)],
    csrf_token: Annotated[str, Form(max_length=256)] = "",
) -> None:
    """Form-field double-submit CSRF check, bound to the caller's own session.

    The token must match the session cookie's token, and that session must
    be the one the request's principal was derived from -- a token lifted
    from another session, or a session for another subject or workspace,
    is rejected the same way as a missing one.
    """

    # hmac.compare_digest rejects non-ASCII str with TypeError; a token is
    # URL-safe base64, so anything else is simply not a valid token.
    if session is None or not csrf_token or not csrf_token.isascii():
        raise _csrf_rejected()
    if (
        principal_id_for_subject(session.subject) != principal.id
        or session.workspace_id != principal.workspace_id
    ):
        raise _csrf_rejected()
    if not verify_csrf_token(session=session, presented_token=csrf_token):
        raise _csrf_rejected()


__all__ = [
    "ControlPlaneAnswerDirectory",
    "get_answer_workspace_service",
    "require_answer_csrf",
]
