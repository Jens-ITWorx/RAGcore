"""Fail-closed dependencies for the answers API."""

from __future__ import annotations

from fastapi import Request

from ragcore.api.v1.answers.service import AnswerService
from ragcore.api.v1.control.bearer_auth import bearer_principal
from ragcore.api.v1.control.dependencies import ControlAPIProblem
from ragcore.domain.control import Scope

get_answer_principal = bearer_principal(Scope.ANSWER)


def get_answer_application(request: Request) -> AnswerService:
    service = getattr(request.app.state, "answer_application", None)
    if not isinstance(service, AnswerService):
        raise ControlAPIProblem(
            503,
            "ANSWERS_UNAVAILABLE",
            "Answers unavailable",
            "The answer service is unavailable.",
        )
    return service


__all__ = ["ControlAPIProblem", "get_answer_application", "get_answer_principal"]
