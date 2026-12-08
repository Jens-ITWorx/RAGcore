"""Fail-closed dependencies for the profile-activation admin surface."""

from __future__ import annotations

from fastapi import Request

from ragcore.api.v1.control.dependencies import ControlAPIProblem, get_principal
from ragcore.application.indexes.rebuild_job import IndexRebuildService
from ragcore.application.profiles import ProfileActivationService
from ragcore.web.answer.dependencies import require_answer_csrf

# The same session-bound form CSRF check the answer workspace uses; aliased so
# the profiles routes name what they protect, not where it was first written.
require_profiles_csrf = require_answer_csrf


def get_profile_activation_service(request: Request) -> ProfileActivationService:
    service = getattr(request.app.state, "profile_activation_service", None)
    if not isinstance(service, ProfileActivationService):
        raise ControlAPIProblem(
            503,
            "PROFILE_ACTIVATION_UNAVAILABLE",
            "Profile activation unavailable",
            "Profile activation is unavailable.",
        )
    return service


def get_index_rebuild_service(request: Request) -> IndexRebuildService:
    service = getattr(request.app.state, "index_rebuild_service", None)
    if not isinstance(service, IndexRebuildService):
        raise ControlAPIProblem(
            503,
            "INDEX_REBUILD_UNAVAILABLE",
            "Index rebuild unavailable",
            "Index rebuilds are unavailable.",
        )
    return service


__all__ = [
    "ControlAPIProblem",
    "get_index_rebuild_service",
    "get_principal",
    "get_profile_activation_service",
    "require_profiles_csrf",
]
