"""Versioned search HTTP route."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from ragcore.api.v1.control.dependencies import ControlAPIProblem
from ragcore.api.v1.control.routes import _problem
from ragcore.api.v1.control.schemas import ProblemDetails
from ragcore.api.v1.search.dependencies import get_search_application, get_search_principal
from ragcore.api.v1.search.presentation import CitationPresenter
from ragcore.api.v1.search.schemas import (
    SearchRequest,
    SearchResponse,
    SearchResult,
    SearchScores,
)
from ragcore.api.v1.search.service import (
    SearchApplicationError,
    SearchContractError,
    SearchFilterData,
    SearchQuery,
    SearchService,
)
from ragcore.domain.authorization import AuthorizationError, Principal

router = APIRouter(prefix="/v1", tags=["retrieval"])
_PRINCIPAL_DEPENDENCY = Depends(get_search_principal)
_SEARCH_DEPENDENCY = Depends(get_search_application)


def _presenter(request: Request) -> CitationPresenter:
    presenter = getattr(request.app.state, "citation_presenter", None)
    return presenter if isinstance(presenter, CitationPresenter) else CitationPresenter()


def _query(body: SearchRequest) -> SearchQuery:
    filters = body.filters
    return SearchQuery(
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
    )


@router.post(
    "/search",
    response_model=SearchResponse,
    responses={
        400: {"model": ProblemDetails},
        403: {"model": ProblemDetails},
        503: {"model": ProblemDetails},
        422: {"model": ProblemDetails},
    },
)
async def search(
    request: Request,
    body: SearchRequest,
    principal: Annotated[Principal, _PRINCIPAL_DEPENDENCY],
    service: Annotated[SearchService, _SEARCH_DEPENDENCY],
) -> SearchResponse | JSONResponse:
    try:
        result = await service.search(principal, _query(body))
    except AuthorizationError as error:
        return _problem(
            request,
            status=403,
            code=error.code,
            title="Forbidden",
            detail="The caller is not authorized to search the requested spaces.",
        )
    except SearchContractError as error:
        return _problem(
            request,
            status=503,
            code=error.code.upper(),
            title="Search unavailable",
            detail="The retrieval result did not satisfy the search contract.",
        )
    except SearchApplicationError as error:
        status = (
            403
            if error.code == "debug_not_allowed"
            else 503
            if error.code == "search_unavailable"
            else 400
        )
        return _problem(
            request,
            status=status,
            code=error.code.upper(),
            title=(
                "Forbidden"
                if status == 403
                else "Search unavailable"
                if status == 503
                else "Invalid search request"
            ),
            detail=(
                "Debug output is not available to this caller."
                if status == 403
                else "The search service is temporarily unavailable."
                if status == 503
                else "The search request could not be processed."
            ),
        )
    except (ControlAPIProblem, ValueError):
        return _problem(
            request,
            status=400,
            code="INVALID_SEARCH",
            title="Invalid search request",
            detail="The search request could not be processed.",
        )

    citations = await _presenter(request).present(
        [hit.citation for hit in result.hits],
        titles={hit.citation.document_id: hit.title for hit in result.hits},
    )
    results: list[SearchResult] = []
    for rank, (hit, citation) in enumerate(zip(result.hits, citations, strict=True), start=1):
        results.append(
            SearchResult(
                chunk_id=hit.fused.candidate.provenance.chunk_id,
                parent_chunk_id=hit.fused.candidate.provenance.parent_chunk_id,
                text=hit.text,
                rank=rank,
                scores=SearchScores(
                    dense=hit.dense_score,
                    sparse=hit.sparse_score,
                    fused=hit.fused.rrf_score,
                    rerank=hit.rerank_score,
                ),
                citation=citation,
            )
        )
    return SearchResponse(
        retrieval_run_id=result.retrieval_run_id,
        effective_space_ids=list(result.effective_space_ids),
        results=results,
        degraded=result.degraded,
        degradation_codes=list(result.degradation_codes),
        timings_ms=dict(result.timings_ms),
    )


__all__ = ["router"]
