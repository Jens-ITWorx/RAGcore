"""Fail-closed dependencies for the context API."""

from __future__ import annotations

from fastapi import Request

from ragcore.api.v1.context.service import ContextService
from ragcore.api.v1.control.bearer_auth import bearer_principal
from ragcore.api.v1.control.dependencies import ControlAPIProblem
from ragcore.domain.control import Scope

get_context_principal = bearer_principal(Scope.CONTEXT)


def get_context_application(request: Request) -> ContextService:
    service = getattr(request.app.state, "context_application", None)
    if not isinstance(service, ContextService):
        raise ControlAPIProblem(
            503,
            "CONTEXT_UNAVAILABLE",
            "Context unavailable",
            "The context service is unavailable.",
        )
    return service


__all__ = ["ControlAPIProblem", "get_context_application", "get_context_principal"]
