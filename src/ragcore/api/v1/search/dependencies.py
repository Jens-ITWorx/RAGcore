"""Fail-closed dependencies for the search API."""

from __future__ import annotations

from fastapi import Request

from ragcore.api.v1.control.bearer_auth import bearer_principal
from ragcore.api.v1.control.dependencies import ControlAPIProblem
from ragcore.api.v1.search.service import SearchService
from ragcore.domain.control import Scope

get_search_principal = bearer_principal(Scope.SEARCH)


def get_search_application(request: Request) -> SearchService:
    service = getattr(request.app.state, "search_application", None)
    if not isinstance(service, SearchService):
        raise ControlAPIProblem(
            503,
            "SEARCH_UNAVAILABLE",
            "Search unavailable",
            "The search service is unavailable.",
        )
    return service


__all__ = ["ControlAPIProblem", "get_search_application", "get_search_principal"]
