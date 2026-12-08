"""Stable authorization errors with safe resource-hiding semantics."""

from __future__ import annotations


class AuthorizationError(PermissionError):
    """Base error for denied authorization decisions."""

    code = "AUTHORIZATION_DENIED"


class PermissionDenied(AuthorizationError):
    """The principal cannot perform the requested operation."""

    code = "PERMISSION_DENIED"


class ResourceNotFound(AuthorizationError):
    """The resource is intentionally indistinguishable from a missing resource."""

    code = "RESOURCE_NOT_FOUND"
