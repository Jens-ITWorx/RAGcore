"""Framework-independent authorization context and permission matrix."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final
from uuid import UUID

from ragcore.domain.control import Role


class PrincipalType(StrEnum):
    """Principal sources recognized by the authorization boundary."""

    HUMAN = "human"
    SERVICE_ACCOUNT = "service_account"
    WORKER = "worker"


class Permission(StrEnum):
    """Stable use-case permissions, deliberately separate from API routes."""

    WORKSPACE_READ = "workspace:read"
    APPLICATION_READ = "application:read"
    APPLICATION_MANAGE = "application:manage"
    CREDENTIAL_ISSUE = "credential:issue"
    SPACE_READ = "space:read"
    SPACE_MANAGE = "space:manage"
    GRANT_MANAGE = "grant:manage"
    POLICY_MANAGE = "policy:manage"
    DOCUMENT_READ = "document:read"
    SOURCE_MANAGE = "source:manage"
    FILESYSTEM_SOURCE_MANAGE = "source:manage_filesystem"
    """Configure a source that reads the *server's own filesystem*.

    Strictly stronger than ``SOURCE_MANAGE``, and deliberately separate from
    it. Creating an upload source only says where bytes a caller pushes will
    land; naming a Folder root or a Git checkout root hands the worker a path
    on the host and says "read everything under here". Even fenced by
    ``RAGCORE_SOURCE_ROOTS``, that is a server-side read primitive, not a
    content-management action, so it does not travel with the role that
    curates content.
    """
    SEARCH = "search"
    CONTEXT = "context"
    ANSWER = "answer"
    AUDIT_READ = "audit:read"
    RETRIEVAL_INSPECT = "retrieval:inspect"


_ALL_PERMISSIONS: Final[frozenset[Permission]] = frozenset(Permission)
ROLE_PERMISSIONS: Final[dict[Role, frozenset[Permission]]] = {
    Role.PLATFORM_ADMIN: _ALL_PERMISSIONS,
    # Everything except the filesystem capability. A workspace administrator
    # is the top of *their tenant*, not of the host: the allowed source roots
    # are a single deployment-wide list, so a path inside them may well be
    # another workspace's data. Until roots are per-workspace, choosing one is
    # a deployment decision and stays with the platform administrator
    # (docs/07_SECURITY/SECURITY_CONTROLS.md, "Filesystem-backed sources").
    Role.WORKSPACE_ADMIN: frozenset(
        permission
        for permission in Permission
        if permission is not Permission.FILESYSTEM_SOURCE_MANAGE
    ),
    Role.SPACE_MANAGER: frozenset(
        {
            Permission.SPACE_READ,
            Permission.SPACE_MANAGE,
            Permission.GRANT_MANAGE,
            Permission.POLICY_MANAGE,
            Permission.DOCUMENT_READ,
            Permission.SOURCE_MANAGE,
            Permission.SEARCH,
            Permission.CONTEXT,
            Permission.ANSWER,
            Permission.RETRIEVAL_INSPECT,
        }
    ),
    Role.EDITOR: frozenset(
        {
            Permission.DOCUMENT_READ,
            Permission.SOURCE_MANAGE,
            Permission.SEARCH,
            Permission.CONTEXT,
            Permission.ANSWER,
        }
    ),
    Role.VIEWER: frozenset({Permission.DOCUMENT_READ, Permission.SEARCH}),
    Role.AUDITOR: frozenset({Permission.AUDIT_READ}),
}


@dataclass(frozen=True, slots=True)
class Principal:
    """Authenticated principal context passed into every authorization check."""

    id: UUID
    workspace_id: UUID
    principal_type: PrincipalType
    roles: frozenset[Role] = field(default_factory=frozenset)
    active: bool = True
    application_id: UUID | None = None
    """Set only for a SERVICE_ACCOUNT principal: the `Application` the
    calling service account belongs to, needed by `EffectiveSpaceResolver`
    to resolve that application's default spaces and workspace-level
    grants. Always `None` for a HUMAN principal.
    """

    def __post_init__(self) -> None:
        if not isinstance(self.id, UUID) or not isinstance(self.workspace_id, UUID):
            raise ValueError("principal and workspace ids must be UUIDs")
        if self.application_id is not None and not isinstance(self.application_id, UUID):
            raise ValueError("principal application_id must be a UUID when set")
        if not isinstance(self.active, bool):
            raise ValueError("principal active state must be a boolean")
        try:
            normalized_roles = frozenset(
                role if isinstance(role, Role) else Role(role) for role in self.roles
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("principal roles must use documented values") from exc
        object.__setattr__(self, "roles", normalized_roles)


__all__ = ["ROLE_PERMISSIONS", "Permission", "Principal", "PrincipalType"]
