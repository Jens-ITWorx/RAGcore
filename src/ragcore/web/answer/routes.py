"""Answer workspace: ask a grounded question as an authorized human operator.

A thin presentation layer over :class:`AnswerWorkspaceService`, which itself
delegates every answer to the settled ``AnswerService``. Scope is always
recomputed server-side from the submitted application and spaces; nothing
the form sends is trusted as authorization.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.exc import SQLAlchemyError

from ragcore.api.v1.control.dependencies import get_principal
from ragcore.api.v1.search.presentation import CitationPresenter
from ragcore.api.v1.search.schemas import CitationResponse
from ragcore.application.authorization import AuthorizationService
from ragcore.application.retrieval.authorization import RetrievalAuthorizationError
from ragcore.domain.authorization import AuthorizationError, Principal
from ragcore.web.answer.workspace import (
    MAX_QUESTION_CHARS,
    AnswerOutcomeState,
    AnswerWorkspaceForbidden,
    AnswerWorkspaceOptions,
    AnswerWorkspaceOutcome,
    AnswerWorkspaceRequest,
    AnswerWorkspaceService,
)
from ragcore.web.shell import shell_context

from .dependencies import get_answer_workspace_service, require_answer_csrf
from .presentation import (
    AnswerGuidance,
    forbidden_guidance,
    guidance_for,
    unavailable_guidance,
    visible_to,
)

logger = logging.getLogger(__name__)

_TEMPLATE_DIR = Path(__file__).resolve().parents[2] / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATE_DIR))
router = APIRouter(prefix="/admin/answers", tags=["answers-admin"])

_PRINCIPAL = Depends(get_principal)
_SERVICE = Depends(get_answer_workspace_service)
_CSRF = Depends(require_answer_csrf)
_AUTHORIZATION = AuthorizationService()
# Infrastructure failures loading the directory, the human's own inputs or
# resolving scope: answered with the stable "unavailable" state, never a 500.
_UNAVAILABLE_ERRORS = (SQLAlchemyError, OSError, RetrievalAuthorizationError)
_NO_OPTIONS = AnswerWorkspaceOptions(applications=(), spaces=())


def _presenter(request: Request) -> CitationPresenter:
    presenter = getattr(request.app.state, "citation_presenter", None)
    return presenter if isinstance(presenter, CitationPresenter) else CitationPresenter()


def _render(
    request: Request,
    principal: Principal,
    *,
    options: AnswerWorkspaceOptions,
    question: str = "",
    selected_application: str = "",
    selected_spaces: tuple[str, ...] = (),
    outcome: AnswerWorkspaceOutcome | None = None,
    citations: list[CitationResponse] | None = None,
    guidance: AnswerGuidance | None = None,
    form_error: str | None = None,
    status_code: int = 200,
) -> HTMLResponse:
    space_names = dict(options.spaces)
    return templates.TemplateResponse(
        request=request,
        name="answer/workspace.html",
        context={
            "request": request,
            "title": "Answers",
            **shell_context(request, principal, active_nav="answers"),
            "options": options,
            "question": question,
            "selected_application": selected_application,
            "selected_spaces": selected_spaces,
            "outcome": outcome,
            "citations": citations or [],
            "citation_numbers": {
                citation.id: index for index, citation in enumerate(citations or [], start=1)
            },
            # Only spaces the human may answer from are ever named.
            "space_names": space_names,
            "guidance": visible_to(guidance, principal, _AUTHORIZATION) if guidance else None,
            "form_error": form_error,
            "max_question_chars": MAX_QUESTION_CHARS,
        },
        status_code=status_code,
    )


def _forbidden_page(request: Request, principal: Principal) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="error.html",
        context={
            "request": request,
            "title": "Answers",
            **shell_context(request, principal, active_nav="answers"),
            "state": "forbidden",
            "message": "You are not authorized to ask grounded questions.",
            "return_url": "/admin/dashboard",
            "return_label": "Return to dashboard",
        },
        status_code=403,
    )


async def _options(service: AnswerWorkspaceService, principal: Principal) -> AnswerWorkspaceOptions:
    return await service.options(principal)


@router.get("", response_class=HTMLResponse)
async def answer_workspace(
    request: Request,
    principal: Annotated[Principal, _PRINCIPAL],
    service: Annotated[AnswerWorkspaceService, _SERVICE],
) -> HTMLResponse:
    if not service.can_use(principal):
        return _forbidden_page(request, principal)
    try:
        options = await _options(service, principal)
    except _UNAVAILABLE_ERRORS:
        return _render(
            request,
            principal,
            options=_NO_OPTIONS,
            guidance=unavailable_guidance(),
            status_code=503,
        )
    return _render(
        request,
        principal,
        options=options,
        selected_application=str(options.applications[0][0]) if options.applications else "",
    )


@router.post("", response_class=HTMLResponse)
async def ask(
    request: Request,
    principal: Annotated[Principal, _PRINCIPAL],
    service: Annotated[AnswerWorkspaceService, _SERVICE],
    _csrf: Annotated[None, _CSRF],
    question: Annotated[str, Form(min_length=1, max_length=MAX_QUESTION_CHARS)],
    application_id: Annotated[str, Form(max_length=64)],
    space_ids: Annotated[list[str], Form()] = [],  # noqa: B006 - FastAPI multi-value form
) -> HTMLResponse:
    if not service.can_use(principal):
        return _forbidden_page(request, principal)
    selected_spaces = tuple(space_ids)
    try:
        options = await _options(service, principal)
    except _UNAVAILABLE_ERRORS:
        return _render(
            request,
            principal,
            options=_NO_OPTIONS,
            question=question,
            guidance=unavailable_guidance(),
            status_code=503,
        )
    try:
        answer_request = AnswerWorkspaceRequest(
            question=question,
            application_id=UUID(application_id),
            space_ids=tuple(dict.fromkeys(UUID(value) for value in space_ids if value)),
        )
    except ValueError:
        return _render(
            request,
            principal,
            options=options,
            question=question,
            selected_application=application_id,
            selected_spaces=selected_spaces,
            form_error="The question or selection was invalid.",
            status_code=400,
        )
    try:
        outcome = await service.ask(principal, answer_request)
    except AnswerWorkspaceForbidden as error:
        logger.info(
            "answer_workspace_forbidden",
            extra={
                "event": "answer_workspace_forbidden",
                "principal_id": str(principal.id),
                "workspace_id": str(principal.workspace_id),
                "code": error.code,
            },
        )
        return _render(
            request,
            principal,
            options=options,
            question=question,
            selected_application=application_id,
            selected_spaces=selected_spaces,
            guidance=forbidden_guidance(),
            status_code=403,
        )
    except AuthorizationError:
        return _forbidden_page(request, principal)
    except _UNAVAILABLE_ERRORS:
        logger.warning(
            "answer_workspace_unavailable",
            extra={
                "event": "answer_workspace_unavailable",
                "principal_id": str(principal.id),
                "workspace_id": str(principal.workspace_id),
            },
        )
        return _render(
            request,
            principal,
            options=options,
            question=question,
            selected_application=application_id,
            selected_spaces=selected_spaces,
            guidance=unavailable_guidance(),
            status_code=503,
        )

    logger.info(
        "answer_workspace_run",
        extra={
            "event": "answer_workspace_run",
            "principal_id": str(principal.id),
            "workspace_id": str(principal.workspace_id),
            "application_id": str(outcome.application_id),
            "retrieval_run_id": str(outcome.retrieval_run_id),
            "state": outcome.state.value,
            "searched_space_count": len(outcome.searched_space_ids),
        },
    )
    citations = await _presenter(request).present(list(outcome.citations))
    return _render(
        request,
        principal,
        options=options,
        question=question,
        selected_application=str(outcome.application_id),
        selected_spaces=selected_spaces,
        outcome=outcome,
        citations=citations,
        guidance=guidance_for(outcome),
        status_code=503 if outcome.state is AnswerOutcomeState.UNAVAILABLE else 200,
    )


__all__ = ["router"]
