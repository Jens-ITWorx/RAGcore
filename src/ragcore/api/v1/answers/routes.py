"""Versioned answers HTTP route: sync JSON or Server-Sent Events."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Annotated, cast

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ragcore.api.v1.answers.dependencies import get_answer_application, get_answer_principal
from ragcore.api.v1.answers.schemas import AnswerClaim, AnswerRequest, AnswerResponse
from ragcore.api.v1.answers.service import (
    AnswerApplicationError,
    AnswerDebugNotAllowedError,
    AnswerQuery,
    AnswerResult,
    AnswerService,
    AnswerStreamEvent,
    AuthorizedAnswerContext,
)
from ragcore.api.v1.control.dependencies import ControlAPIProblem
from ragcore.api.v1.control.routes import _problem
from ragcore.api.v1.control.schemas import ProblemDetails
from ragcore.api.v1.search.presentation import CitationPresenter
from ragcore.api.v1.search.service import SearchFilterData, SearchQuery
from ragcore.domain.authorization import AuthorizationError, Principal
from ragcore.domain.citations import Citation

router = APIRouter(prefix="/v1", tags=["retrieval"])
_PRINCIPAL_DEPENDENCY = Depends(get_answer_principal)
_ANSWER_DEPENDENCY = Depends(get_answer_application)


def _presenter(request: Request) -> CitationPresenter:
    presenter = getattr(request.app.state, "citation_presenter", None)
    return presenter if isinstance(presenter, CitationPresenter) else CitationPresenter()


def _query(body: AnswerRequest) -> AnswerQuery:
    filters = body.filters
    return AnswerQuery(
        query=SearchQuery(
            query=body.query,
            requested_space_ids=tuple(body.requested_space_ids),
            profile=body.profile,
            max_results=body.max_results,
            filters=SearchFilterData(
                content_types=tuple(filters.content_types or ()) if filters else (),
                languages=tuple(filters.languages or ()) if filters else (),
                source_ids=tuple(filters.source_ids or ()) if filters else (),
                document_ids=tuple(filters.document_ids or ()) if filters else (),
                trust_levels=tuple(item.value for item in filters.trust_levels or ())
                if filters
                else (),
            ),
            include_debug=body.include_debug,
        ),
        max_context_tokens=body.max_context_tokens,
        generation_profile=body.generation_profile,
    )


def _authorization_failure_problem(request: Request, error: Exception) -> JSONResponse:
    if isinstance(error, AuthorizationError):
        return _problem(
            request,
            status=403,
            code=error.code,
            title="Forbidden",
            detail="The caller is not authorized to request an answer for the requested spaces.",
        )
    assert isinstance(error, AnswerDebugNotAllowedError)
    return _problem(
        request,
        status=403,
        code=error.code.upper(),
        title="Forbidden",
        detail="Debug output is not available to this caller.",
    )


async def _answer_response(result: AnswerResult, presenter: CitationPresenter) -> AnswerResponse:
    return AnswerResponse(
        answer_id=result.answer_id,
        retrieval_run_id=result.retrieval_run_id,
        answerability=result.answerability,
        answer=result.answer,
        claims=[
            AnswerClaim(text=claim.text, citation_ids=list(claim.citation_ids))
            for claim in result.claims
        ],
        citations=await presenter.present(list(result.citations)),
        degraded=result.degraded,
        degradation_reasons=list(result.degradation_reasons),
    )


async def _sse_payload(event: AnswerStreamEvent, presenter: CitationPresenter) -> dict[str, object]:
    data = dict(event.data)
    if "citations" in data:
        citations = cast("list[Citation]", data["citations"])
        data["citations"] = [
            citation.model_dump(mode="json")
            for citation in await presenter.present(list(citations))
        ]
    return data


async def _sse_body(
    service: AnswerService,
    principal: Principal,
    query: AnswerQuery,
    authorized: AuthorizedAnswerContext,
    presenter: CitationPresenter,
) -> AsyncIterator[bytes]:
    async for event in service.answer_stream(principal, query, authorized):
        payload = json.dumps(await _sse_payload(event, presenter))
        yield f"event: {event.type.value}\ndata: {payload}\n\n".encode()


@router.post(
    "/answers",
    response_model=AnswerResponse,
    responses={
        400: {"model": ProblemDetails},
        403: {"model": ProblemDetails},
        422: {"model": ProblemDetails},
        503: {"model": ProblemDetails},
    },
)
async def answers(
    request: Request,
    body: AnswerRequest,
    principal: Annotated[Principal, _PRINCIPAL_DEPENDENCY],
    service: Annotated[AnswerService, _ANSWER_DEPENDENCY],
) -> AnswerResponse | JSONResponse | StreamingResponse:
    answer_query = _query(body)
    try:
        authorized = await service.authorize(principal, answer_query)
    except (AuthorizationError, AnswerDebugNotAllowedError) as error:
        return _authorization_failure_problem(request, error)
    except (ControlAPIProblem, ValueError):
        return _problem(
            request,
            status=400,
            code="INVALID_ANSWER_REQUEST",
            title="Invalid answer request",
            detail="The answer request could not be processed.",
        )

    if body.stream:
        return StreamingResponse(
            _sse_body(service, principal, answer_query, authorized, _presenter(request)),
            media_type="text/event-stream",
        )

    try:
        result = await service.answer(principal, answer_query, authorized)
    except AnswerApplicationError as error:
        # Every code reaching here is a pipeline/provider-side failure, not
        # a bad client request (client-caused failures are already handled
        # above via authorization/validation) -- so all of them are 503.
        return _problem(
            request,
            status=503,
            code=error.code.upper(),
            title="Answers unavailable",
            detail="The answer service is temporarily unavailable.",
        )
    return await _answer_response(result, _presenter(request))


__all__ = ["router"]
