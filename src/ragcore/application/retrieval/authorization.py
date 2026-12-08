"""Resolve the server-owned authorization scope for one retrieval query."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from uuid import UUID

from ragcore.application.authorization import AuthorizationService
from ragcore.application.control import EffectiveSpaceResolver
from ragcore.domain.authorization import Permission, Principal, PrincipalType
from ragcore.domain.control import (
    Application,
    Grant,
    KnowledgeSpace,
    ProviderKind,
    SpaceOperation,
    UserGrant,
)

_MAX_AUTHORIZATION_ITEMS = 4096

_OPERATION_PERMISSIONS: dict[SpaceOperation, Permission] = {
    SpaceOperation.SEARCH: Permission.SEARCH,
    SpaceOperation.CONTEXT: Permission.CONTEXT,
    SpaceOperation.ANSWER: Permission.ANSWER,
}


class RetrievalAuthorizationError(PermissionError):
    """Raised when a retrieval request cannot produce a valid authorization scope."""


@dataclass(frozen=True, slots=True)
class AuthorizedRetrievalScope:
    """Immutable, workspace-bound result consumed by the Qdrant filter compiler."""

    workspace_id: UUID
    effective_space_ids: frozenset[UUID]
    trust_required_space_ids: frozenset[UUID] = frozenset()

    def __post_init__(self) -> None:
        if self.workspace_id.int == 0:
            raise ValueError("retrieval workspace_id must not be nil")
        if len(self.effective_space_ids) > _MAX_AUTHORIZATION_ITEMS:
            raise ValueError("effective retrieval spaces exceed the value limit")
        if len(self.trust_required_space_ids) > _MAX_AUTHORIZATION_ITEMS:
            raise ValueError("trust-required retrieval spaces exceed the value limit")
        if any(space_id.int == 0 for space_id in self.effective_space_ids):
            raise ValueError("effective retrieval space IDs must not be nil")
        if any(space_id.int == 0 for space_id in self.trust_required_space_ids):
            raise ValueError("trust-required space IDs must not be nil")
        if not self.trust_required_space_ids.issubset(self.effective_space_ids):
            raise ValueError("trust-required spaces must be effective spaces")
        object.__setattr__(self, "effective_space_ids", frozenset(self.effective_space_ids))
        object.__setattr__(
            self,
            "trust_required_space_ids",
            frozenset(self.trust_required_space_ids),
        )

    @property
    def is_empty(self) -> bool:
        return not self.effective_space_ids


class RetrievalAuthorizationService:
    """Authorize and resolve a retrieval scope before any index query."""

    def __init__(
        self,
        *,
        authorization: AuthorizationService | None = None,
        resolver: EffectiveSpaceResolver | None = None,
    ) -> None:
        self._authorization = authorization or AuthorizationService()
        self._resolver = resolver or EffectiveSpaceResolver()

    def resolve(
        self,
        *,
        principal: Principal,
        spaces: Iterable[KnowledgeSpace],
        grants: Iterable[Grant] = (),
        user_grants: Iterable[UserGrant] = (),
        application: Application | None = None,
        requested_space_ids: Iterable[UUID] = (),
        operation: SpaceOperation = SpaceOperation.SEARCH,
        provider: ProviderKind = ProviderKind.LOCAL,
    ) -> AuthorizedRetrievalScope:
        """Return only requested, granted, active and policy-compatible spaces."""

        try:
            operation = (
                operation if isinstance(operation, SpaceOperation) else SpaceOperation(operation)
            )
            provider = provider if isinstance(provider, ProviderKind) else ProviderKind(provider)
            permission = _OPERATION_PERMISSIONS[operation]
        except (KeyError, TypeError, ValueError) as exc:
            raise RetrievalAuthorizationError(
                "unsupported retrieval operation or provider"
            ) from exc

        self._authorization.authorize(
            principal,
            permission,
            resource_workspace_id=principal.workspace_id,
        )
        materialized_spaces = _bounded(spaces, "spaces")
        materialized_grants = _bounded(grants, "grants")
        materialized_user_grants = _bounded(user_grants, "user_grants")
        materialized_requested = _bounded(requested_space_ids, "requested_space_ids")
        effective_space_ids = self._resolver.resolve(
            workspace_id=principal.workspace_id,
            spaces=materialized_spaces,
            grants=materialized_grants,
            user_grants=materialized_user_grants,
            application=application,
            user_id=principal.id if principal.principal_type is PrincipalType.HUMAN else None,
            requested_space_ids=materialized_requested,
            operation=operation,
            provider=provider,
        )
        trust_required = frozenset(
            space.id
            for space in materialized_spaces
            if space.id in effective_space_ids and space.trust_required
        )
        return AuthorizedRetrievalScope(
            workspace_id=principal.workspace_id,
            effective_space_ids=effective_space_ids,
            trust_required_space_ids=trust_required,
        )


def _bounded[T](values: Iterable[T], field_name: str) -> tuple[T, ...]:
    if isinstance(values, (str, bytes)):
        raise RetrievalAuthorizationError(f"{field_name} must be an iterable, not text")
    materialized: list[T] = []
    for value in values:
        materialized.append(value)
        if len(materialized) > _MAX_AUTHORIZATION_ITEMS:
            raise RetrievalAuthorizationError(f"{field_name} input exceeds the value limit")
    return tuple(materialized)


__all__ = [
    "AuthorizedRetrievalScope",
    "RetrievalAuthorizationError",
    "RetrievalAuthorizationService",
]
