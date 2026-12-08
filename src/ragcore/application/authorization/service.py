"""Centralized role authorization use cases."""

from __future__ import annotations

from uuid import UUID

from ragcore.domain.authorization import (
    ROLE_PERMISSIONS,
    Permission,
    PermissionDenied,
    Principal,
    ResourceNotFound,
)

_HIDDEN_RESOURCE_PERMISSIONS = frozenset(
    {
        Permission.APPLICATION_READ,
        Permission.APPLICATION_MANAGE,
        Permission.CREDENTIAL_ISSUE,
        Permission.SPACE_READ,
        Permission.SPACE_MANAGE,
        Permission.GRANT_MANAGE,
        Permission.POLICY_MANAGE,
        Permission.DOCUMENT_READ,
        Permission.SOURCE_MANAGE,
    }
)


class AuthorizationService:
    """Evaluate role permissions before any resource repository call."""

    def can(
        self,
        principal: Principal,
        permission: Permission,
        *,
        resource_workspace_id: UUID,
    ) -> bool:
        """Return false for every denied or invalid authorization context."""

        try:
            self.authorize(
                principal,
                permission,
                resource_workspace_id=resource_workspace_id,
            )
        except (PermissionDenied, ResourceNotFound):
            return False
        return True

    def authorize(
        self,
        principal: Principal,
        permission: Permission,
        *,
        resource_workspace_id: UUID,
    ) -> None:
        """Raise a stable denial before downstream resource access."""

        denied = not principal.active or resource_workspace_id != principal.workspace_id
        allowed = any(
            permission in ROLE_PERMISSIONS.get(role, frozenset()) for role in principal.roles
        )
        if denied or not allowed:
            if permission in _HIDDEN_RESOURCE_PERMISSIONS:
                raise ResourceNotFound("resource not found")
            raise PermissionDenied("permission denied")


__all__ = ["AuthorizationService"]

