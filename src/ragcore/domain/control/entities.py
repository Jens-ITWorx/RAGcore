"""Framework-independent control-plane entities and relationship factories."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol
from uuid import UUID

from ragcore.domain.control.errors import CrossWorkspaceRelationship, InvalidEntity

_SLUG_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_MAX_NAME_LENGTH = 120


class Role(StrEnum):
    """Roles defined by the authorization contract."""

    PLATFORM_ADMIN = "platform_admin"
    WORKSPACE_ADMIN = "workspace_admin"
    SPACE_MANAGER = "space_manager"
    EDITOR = "editor"
    VIEWER = "viewer"
    AUDITOR = "auditor"


class Scope(StrEnum):
    """Application scopes defined by the authorization contract."""

    SEARCH = "search"
    CONTEXT = "context"
    ANSWER = "answer"
    DOCUMENTS_READ = "documents:read"
    CITATIONS_READ = "citations:read"
    FEEDBACK_WRITE = "feedback:write"
    SOURCES_SYNC = "sources:sync"



class DataPolicy(StrEnum):
    """Space-level privacy and generation policy from the model contract."""

    LOCAL_ONLY = "local_only"
    LOCAL_PREFERRED = "local_preferred"
    CLOUD_ALLOWED = "cloud_allowed"
    RETRIEVAL_ONLY = "retrieval_only"
    NO_GENERATION = "no_generation"


class ProviderKind(StrEnum):
    """Provider locality used when evaluating space compatibility."""

    LOCAL = "local"
    CLOUD = "cloud"


class SpaceOperation(StrEnum):
    """Operations whose provider compatibility is policy checked."""

    SEARCH = "search"
    CONTEXT = "context"
    ANSWER = "answer"

def _require_uuid(value: UUID, field_name: str) -> None:
    if not isinstance(value, UUID):
        raise InvalidEntity(f"{field_name} must be a UUID")


def _require_name(value: str, field_name: str = "name") -> None:
    if not isinstance(value, str) or not value.strip():
        raise InvalidEntity(f"{field_name} must not be empty")
    if len(value) > _MAX_NAME_LENGTH:
        raise InvalidEntity(f"{field_name} must be at most {_MAX_NAME_LENGTH} characters")


def _require_slug(value: str) -> None:
    if not _SLUG_PATTERN.fullmatch(value):
        raise InvalidEntity("slug must use lowercase letters, numbers and single hyphens")


def _scopes(values: frozenset[Scope] | set[Scope] | tuple[Scope, ...]) -> frozenset[Scope]:
    try:
        return frozenset(value if isinstance(value, Scope) else Scope(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise InvalidEntity("scopes must contain only documented application scopes") from exc


def _same_workspace(left: WorkspaceBound, right: WorkspaceBound) -> None:
    if left.workspace_id != right.workspace_id:
        raise CrossWorkspaceRelationship(
            f"{type(left).__name__} and {type(right).__name__} must belong to the same workspace"
        )


class WorkspaceBound(Protocol):
    """Structural protocol substitute for the small shared workspace check."""

    @property
    def workspace_id(self) -> UUID: ...


@dataclass(frozen=True, slots=True)
class Workspace:
    """Administrative and security boundary for control-plane objects."""

    id: UUID
    name: str
    slug: str
    active: bool = True

    def __post_init__(self) -> None:
        _require_uuid(self.id, "id")
        _require_name(self.name)
        _require_slug(self.slug)

    @property
    def workspace_id(self) -> UUID:
        return self.id

    def create_application(
        self,
        *,
        id: UUID,
        name: str,
        slug: str | None = None,
        scopes: frozenset[Scope] | set[Scope] | tuple[Scope, ...] = (),
        default_knowledge_space_ids: frozenset[UUID] = frozenset(),
        active: bool = True,
    ) -> Application:
        """Create an application explicitly owned by this workspace."""

        return Application(
            id=id,
            workspace_id=self.id,
            name=name,
            slug=slug,
            scopes=_scopes(scopes),
            default_knowledge_space_ids=default_knowledge_space_ids,
            active=active,
        )

    def create_knowledge_space(
        self,
        *,
        id: UUID,
        name: str,
        slug: str,
        active: bool = True,
        trust_required: bool = False,
        data_policy: DataPolicy = DataPolicy.LOCAL_ONLY,
        retention_days: int | None = None,
    ) -> KnowledgeSpace:
        """Create a knowledge space explicitly owned by this workspace."""

        return KnowledgeSpace(
            id=id,
            workspace_id=self.id,
            name=name,
            slug=slug,
            active=active,
            trust_required=trust_required,
            data_policy=data_policy,
            retention_days=retention_days,
        )

    def create_policy(
        self,
        *,
        id: UUID,
        operation: str,
        knowledge_space: KnowledgeSpace | None = None,
        required_scopes: frozenset[Scope] | set[Scope] | tuple[Scope, ...] = (),
        active: bool = True,
    ) -> Policy:
        """Create a workspace policy, optionally scoped to one knowledge space."""

        if knowledge_space is not None:
            _same_workspace(self, knowledge_space)
        return Policy(
            id=id,
            workspace_id=self.id,
            operation=operation,
            knowledge_space_id=knowledge_space.id if knowledge_space else None,
            required_scopes=_scopes(required_scopes),
            active=active,
        )

    def grant(
        self,
        *,
        id: UUID,
        application: Application,
        knowledge_space: KnowledgeSpace,
        role: Role,
        active: bool = True,
    ) -> Grant:
        """Create an explicit application-to-space grant within this workspace."""

        _same_workspace(self, application)
        _same_workspace(self, knowledge_space)
        return Grant(
            id=id,
            workspace_id=self.id,
            application_id=application.id,
            knowledge_space_id=knowledge_space.id,
            role=role,
            active=active,
        )


    def grant_user(
        self,
        *,
        id: UUID,
        user_id: UUID,
        knowledge_space: KnowledgeSpace,
        role: Role,
        active: bool = True,
    ) -> UserGrant:
        """Create a human-user grant within this workspace."""

        _same_workspace(self, knowledge_space)
        return UserGrant(
            id=id,
            workspace_id=self.id,
            user_id=user_id,
            knowledge_space_id=knowledge_space.id,
            role=role,
            active=active,
        )


@dataclass(frozen=True, slots=True)
class Application:
    """A project/client using RAGCore within one workspace."""

    id: UUID
    workspace_id: UUID
    name: str
    slug: str | None = None
    scopes: frozenset[Scope] = field(default_factory=frozenset)
    default_knowledge_space_ids: frozenset[UUID] = field(default_factory=frozenset)
    active: bool = True

    def __post_init__(self) -> None:
        _require_uuid(self.id, "id")
        _require_uuid(self.workspace_id, "workspace_id")
        _require_name(self.name)
        resolved_slug = (
            re.sub(r"[^a-z0-9]+", "-", self.name.lower()).strip("-")
            if self.slug is None
            else self.slug
        )
        _require_slug(resolved_slug)
        object.__setattr__(self, "slug", resolved_slug)
        object.__setattr__(self, "scopes", _scopes(self.scopes))
        if any(not isinstance(value, UUID) for value in self.default_knowledge_space_ids):
            raise InvalidEntity("default knowledge-space ids must be UUIDs")
        object.__setattr__(
            self, "default_knowledge_space_ids", frozenset(self.default_knowledge_space_ids)
        )

    def create_service_account(
        self,
        *,
        id: UUID,
        name: str,
        slug: str | None = None,
        scopes: frozenset[Scope] | set[Scope] | tuple[Scope, ...],
        active: bool = True,
    ) -> ServiceAccount:
        """Create a service account that inherits this application's workspace."""

        requested = _scopes(scopes)
        if not requested.issubset(self.scopes):
            raise InvalidEntity("service-account scopes must be granted to the application")
        return ServiceAccount(
            id=id,
            workspace_id=self.workspace_id,
            application_id=self.id,
            name=name,
            scopes=requested,
            active=active,
        )


@dataclass(frozen=True, slots=True)
class ServiceAccount:
    """Bearer-token identity owned by an application."""

    id: UUID
    workspace_id: UUID
    application_id: UUID
    name: str
    scopes: frozenset[Scope]
    active: bool = True

    def __post_init__(self) -> None:
        _require_uuid(self.id, "id")
        _require_uuid(self.workspace_id, "workspace_id")
        _require_uuid(self.application_id, "application_id")
        _require_name(self.name)
        object.__setattr__(self, "scopes", _scopes(self.scopes))


@dataclass(frozen=True, slots=True)
class KnowledgeSpace:
    """Logical knowledge boundary with access and retention policy inputs."""

    id: UUID
    workspace_id: UUID
    name: str
    slug: str
    active: bool = True
    trust_required: bool = False
    data_policy: DataPolicy = DataPolicy.LOCAL_ONLY
    retention_days: int | None = None

    def __post_init__(self) -> None:
        _require_uuid(self.id, "id")
        _require_uuid(self.workspace_id, "workspace_id")
        _require_name(self.name)
        _require_slug(self.slug)
        try:
            normalized_policy = (
                self.data_policy
                if isinstance(self.data_policy, DataPolicy)
                else DataPolicy(self.data_policy)
            )
        except (TypeError, ValueError) as exc:
            raise InvalidEntity("data_policy must use a documented value") from exc
        object.__setattr__(self, "data_policy", normalized_policy)
        if self.retention_days is not None and self.retention_days <= 0:
            raise InvalidEntity("retention_days must be greater than zero")



    def allows(self, *, operation: SpaceOperation, provider: ProviderKind) -> bool:
        """Return whether a provider may perform an operation in this space."""

        try:
            operation = (
                operation
                if isinstance(operation, SpaceOperation)
                else SpaceOperation(operation)
            )
            provider = provider if isinstance(provider, ProviderKind) else ProviderKind(provider)
        except (TypeError, ValueError):
            return False
        if self.data_policy in {DataPolicy.RETRIEVAL_ONLY, DataPolicy.NO_GENERATION}:
            return operation in {SpaceOperation.SEARCH, SpaceOperation.CONTEXT}
        if self.data_policy is DataPolicy.LOCAL_ONLY:
            return provider is ProviderKind.LOCAL
        return True

@dataclass(frozen=True, slots=True)
class Grant:
    """Explicit application access to one knowledge space."""

    id: UUID
    workspace_id: UUID
    application_id: UUID
    knowledge_space_id: UUID
    role: Role
    active: bool = True

    def __post_init__(self) -> None:
        for name, value in (
            ("id", self.id),
            ("workspace_id", self.workspace_id),
            ("application_id", self.application_id),
            ("knowledge_space_id", self.knowledge_space_id),
        ):
            _require_uuid(value, name)
        if not isinstance(self.role, Role):
            try:
                object.__setattr__(self, "role", Role(self.role))
            except (TypeError, ValueError) as exc:
                raise InvalidEntity("role must be a documented authorization role") from exc


@dataclass(frozen=True, slots=True)
class UserGrant:
    """Explicit human-user access to one knowledge space."""

    id: UUID
    workspace_id: UUID
    user_id: UUID
    knowledge_space_id: UUID
    role: Role
    active: bool = True

    def __post_init__(self) -> None:
        for name, value in (
            ("id", self.id),
            ("workspace_id", self.workspace_id),
            ("user_id", self.user_id),
            ("knowledge_space_id", self.knowledge_space_id),
        ):
            _require_uuid(value, name)
        if not isinstance(self.role, Role):
            try:
                object.__setattr__(self, "role", Role(self.role))
            except (TypeError, ValueError) as exc:
                raise InvalidEntity("role must be a documented authorization role") from exc


@dataclass(frozen=True, slots=True)
class Policy:
    """Operation policy owned by a workspace or one of its knowledge spaces."""

    id: UUID
    workspace_id: UUID
    operation: str
    knowledge_space_id: UUID | None = None
    required_scopes: frozenset[Scope] = field(default_factory=frozenset)
    active: bool = True

    def __post_init__(self) -> None:
        _require_uuid(self.id, "id")
        _require_uuid(self.workspace_id, "workspace_id")
        _require_name(self.operation, "operation")
        if self.knowledge_space_id is not None:
            _require_uuid(self.knowledge_space_id, "knowledge_space_id")
        object.__setattr__(self, "required_scopes", _scopes(self.required_scopes))


__all__ = [
    "Application",
    "DataPolicy",
    "Grant",
    "KnowledgeSpace",
    "Policy",
    "ProviderKind",
    "Role",
    "Scope",
    "ServiceAccount",
    "SpaceOperation",
    "UserGrant",
    "Workspace",
]
