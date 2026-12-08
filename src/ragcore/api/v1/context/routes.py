"""Versioned context HTTP route."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from ragcore.api.v1.context.dependencies import get_context_application, get_context_principal
from ragcore.api.v1.context.schemas import (
    ContextBlockResponse,
    ContextRequest,
    ContextResponse,
)
from ragcore.api.v1.context.service import (
    ContextApplicationError,
    ContextDebugNotAllowedError,
    ContextQuery,
    ContextService,
)
from ragcore.api.v1.control.dependencies import ControlAPIProblem
from ragcore.api.v1.control.routes import _problem
from ragcore.api.v1.control.schemas import ProblemDetails
from ragcore.api.v1.search.presentation import CitationPresenter
from ragcore.api.v1.search.service import SearchFilterData, SearchQuery
from ragcore.domain.authorization import AuthorizationError, Principal
from ragcore.retrieval.context import ContextContractError

router = APIRouter(prefix="/v1", tags=["retrieval"])
_PRINCIPAL_DEPENDENCY = Depends(get_context_principal)
_CONTEXT_DEPENDENCY = Depends(get_context_application)


def _presenter(request: Request) -> CitationPresenter:
    presenter = getattr(request.app.state, "citation_presenter", None)
    return presenter if isinstance(presenter, CitationPresenter) else CitationPresenter()


def _query(body: ContextRequest) -> ContextQuery:
    filters = body.filters
    return ContextQuery(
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
    )


@router.post(
    "/context",
    response_model=ContextResponse,
    responses={
        400: {"model": ProblemDetails},
        403: {"model": ProblemDetails},
        422: {"model": ProblemDetails},
        503: {"model": ProblemDetails},
    },
)
async def context(
    request: Request,
    body: ContextRequest,
    principal: Annotated[Principal, _PRINCIPAL_DEPENDENCY],
    service: Annotated[ContextService, _CONTEXT_DEPENDENCY],
) -> ContextResponse | JSONResponse:
    try:
        package = await service.build(principal, _query(body))
    except AuthorizationError as error:
        return _problem(
            request,
            status=403,
            code=error.code,
            title="Forbidden",
            detail="The caller is not authorized to build context.",
        )
    except ContextDebugNotAllowedError as error:
        return _problem(
            request,
            status=403,
            code=error.code.upper(),
            title="Forbidden",
            detail="Debug output is not available to this caller.",
        )
    except ContextApplicationError as error:
        status = 503 if error.code == "context_unavailable" else 400
        return _problem(
            request,
            status=status,
            code=error.code.upper(),
            title="Context unavailable" if status == 503 else "Invalid context request",
            detail="The context service is temporarily unavailable."
            if status == 503
            else "The context request could not be processed.",
        )
    except (ContextContractError, ControlAPIProblem, ValueError):
        return _problem(
            request,
            status=503,
            code="CONTEXT_CONTRACT_VIOLATION",
            title="Context unavailable",
            detail="The context result did not satisfy the context contract.",
        )

    return ContextResponse(
        retrieval_run_id=package.retrieval_run_id,
        answerability=package.answerability,
        answerability_reasons=list(package.answerability_reasons),
        blocks=[
            ContextBlockResponse(
                text=block.text,
                citation_ids=list(block.citation_ids),
                token_count=block.token_count,
            )
            for block in package.blocks
        ],
        citations=await _presenter(request).present(list(package.citations)),
        token_count=package.token_count,
        degraded=package.degraded,
        degradation_reasons=list(package.degradation_reasons),
    )


__all__ = ["router"]
