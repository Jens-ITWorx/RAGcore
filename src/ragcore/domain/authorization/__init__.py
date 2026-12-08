"""Authorization domain model and centralized permission matrix."""

from .entities import ROLE_PERMISSIONS, Permission, Principal, PrincipalType
from .errors import AuthorizationError, PermissionDenied, ResourceNotFound

__all__ = [
    "ROLE_PERMISSIONS",
    "AuthorizationError",
    "Permission",
    "PermissionDenied",
    "Principal",
    "PrincipalType",
    "ResourceNotFound",
]
