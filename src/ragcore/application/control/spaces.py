"""Control-plane use cases for spaces, grants and effective-space policy."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from uuid import UUID

from ragcore.domain.authorization import ROLE_PERMISSIONS, Permission
from ragcore.domain.control import (
    Application,
    DataPolicy,
    Grant,
    KnowledgeSpace,
    ProviderKind,
    Role,
    SpaceOperation,
    UserGrant,
    Workspace,
)


class KnowledgeSpaceLifecycle:
    """Create and transition immutable knowledge-space state."""

    def create(
        self,
        workspace: Workspace,
        *,
        id: UUID,
        name: str,
        slug: str,
        active: bool = True,
        trust_required: bool = False,
        data_policy: DataPolicy = DataPolicy.LOCAL_ONLY,
        retention_days: int | None = None,
    ) -> KnowledgeSpace:
        """Create a space owned by the supplied workspace."""

        return workspace.create_knowledge_space(
            id=id,
            name=name,
            slug=slug,
            active=active,
            trust_required=trust_required,
            data_policy=data_policy,
            retention_days=retention_days,
        )

    def activate(self, space: KnowledgeSpace) -> KnowledgeSpace:
        """Return an active copy without mutating the immutable source."""

        return replace(space, active=True)

    def deactivate(self, space: KnowledgeSpace) -> KnowledgeSpace:
        """Return an inactive copy that cannot enter effective retrieval."""

        return replace(space, active=False)

    def set_data_policy(self, space: KnowledgeSpace, data_policy: DataPolicy) -> KnowledgeSpace:
        """Return a copy with an explicit, documented data policy."""

        return replace(space, data_policy=data_policy)


class GrantService:
    """Create workspace-bound application and user grants."""

    def application_grant(
        self,
        workspace: Workspace,
        *,
        id: UUID,
        application: Application,
        space: KnowledgeSpace,
        role: Role,
        active: bool = True,
    ) -> Grant:
        """Create an application grant through the domain boundary."""

        return workspace.grant(
            id=id,
            application=application,
            knowledge_space=space,
            role=role,
            active=active,
        )

    def user_grant(
        self,
        workspace: Workspace,
        *,
        id: UUID,
        user_id: UUID,
        space: KnowledgeSpace,
        role: Role,
        active: bool = True,
    ) -> UserGrant:
        """Create a human-user grant through the domain boundary."""

        return workspace.grant_user(
            id=id,
            user_id=user_id,
            knowledge_space=space,
            role=role,
            active=active,
        )


_OPERATION_PERMISSIONS: dict[SpaceOperation, Permission] = {
    SpaceOperation.SEARCH: Permission.SEARCH,
    SpaceOperation.CONTEXT: Permission.CONTEXT,
    SpaceOperation.ANSWER: Permission.ANSWER,
}


def _grant_allows_operation(role: Role, operation: SpaceOperation) -> bool:
    try:
        permission = _OPERATION_PERMISSIONS[operation]
    except (KeyError, TypeError):
        return False
    return permission in ROLE_PERMISSIONS.get(role, frozenset())


class EffectiveSpaceResolver:
    """Compute effective spaces by intersection only, never by grant expansion."""

    def resolve(
        self,
        *,
        workspace_id: UUID,
        spaces: Iterable[KnowledgeSpace],
        grants: Iterable[Grant] = (),
        user_grants: Iterable[UserGrant] = (),
        application: Application | None = None,
        user_id: UUID | None = None,
        requested_space_ids: Iterable[UUID] = (),
        operation: SpaceOperation = SpaceOperation.SEARCH,
        provider: ProviderKind = ProviderKind.LOCAL,
    ) -> frozenset[UUID]:
        """Return requested/default IDs intersected with access and policy filters."""

        requested = frozenset(requested_space_ids)
        if not requested and application is not None:
            requested = application.default_knowledge_space_ids

        spaces_by_id = {
            space.id: space
            for space in spaces
            if space.workspace_id == workspace_id
            and space.active
            and space.allows(operation=operation, provider=provider)
        }
        if (
            application is None
            or not application.active
            or application.workspace_id != workspace_id
        ):
            application_id = None
        else:
            application_id = application.id

        granted_ids = {
            grant.knowledge_space_id
            for grant in grants
            if grant.active
            and grant.workspace_id == workspace_id
            and application_id is not None
            and _grant_allows_operation(grant.role, operation)
            and grant.application_id == application_id
        }
        if user_id is not None:
            granted_ids.update(
                grant.knowledge_space_id
                for grant in user_grants
                if grant.active
                and grant.workspace_id == workspace_id
                and _grant_allows_operation(grant.role, operation)
                and grant.user_id == user_id
            )

        return frozenset(requested & spaces_by_id.keys() & granted_ids)


__all__ = ["EffectiveSpaceResolver", "GrantService", "KnowledgeSpaceLifecycle"]
