"""Fail-closed dependencies for the profile-activation admin surface."""

from __future__ import annotations

from fastapi import Request

from ragcore.api.v1.control.dependencies import ControlAPIProblem, get_principal
from ragcore.application.profiles import ProfileActivationService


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


__all__ = ["ControlAPIProblem", "get_principal", "get_profile_activation_service"]
