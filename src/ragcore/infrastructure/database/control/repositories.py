"""Workspace-scoped repositories for control-plane entities."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from uuid import UUID

from sqlalchemy import insert, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ragcore.domain.control import (
    Application,
    DataPolicy,
    Grant,
    KnowledgeSpace,
    Policy,
    Role,
    Scope,
    ServiceAccount,
    UserGrant,
    Workspace,
)
from ragcore.infrastructure.database.control.tables import (
    application_default_spaces,
    applications,
    grants,
    policies,
    service_accounts,
    spaces,
    user_grants,
    workspaces,
)


def _workspace(row: Mapping[Any, Any]) -> Workspace:
    return Workspace(row["id"], row["name"], row["slug"], row["active"])


def _application(
    row: Mapping[Any, Any], *, default_knowledge_space_ids: frozenset[UUID] = frozenset()
) -> Application:
    return Application(
        id=row["id"],
        workspace_id=row["workspace_id"],
        name=row["name"],
        slug=row["slug"],
        scopes=frozenset(Scope(value) for value in row["scopes"]),
        active=row["active"],
        default_knowledge_space_ids=default_knowledge_space_ids,
    )


def _service_account(row: Mapping[Any, Any]) -> ServiceAccount:
    return ServiceAccount(
        id=row["id"],
        workspace_id=row["workspace_id"],
        application_id=row["application_id"],
        name=row["name"],
        scopes=frozenset(Scope(value) for value in row["scopes"]),
        active=row["active"],
    )


def _space(row: Mapping[Any, Any]) -> KnowledgeSpace:
    retention = row["retention_days"]
    return KnowledgeSpace(
        id=row["id"],
        workspace_id=row["workspace_id"],
        name=row["name"],
        slug=row["slug"],
        active=row["active"],
        trust_required=row["trust_required"],
        data_policy=DataPolicy(row["data_policy"]),
        retention_days=int(retention) if retention is not None else None,
    )


def _grant(row: Mapping[Any, Any]) -> Grant:
    return Grant(
        id=row["id"],
        workspace_id=row["workspace_id"],
        application_id=row["application_id"],
        knowledge_space_id=row["knowledge_space_id"],
        role=Role(row["role"]),
        active=row["active"],
    )


def _user_grant(row: Mapping[Any, Any]) -> UserGrant:
    return UserGrant(
        id=row["id"],
        workspace_id=row["workspace_id"],
        user_id=row["user_id"],
        knowledge_space_id=row["knowledge_space_id"],
        role=Role(row["role"]),
        active=row["active"],
    )


def _policy(row: Mapping[Any, Any]) -> Policy:
    return Policy(
        id=row["id"],
        workspace_id=row["workspace_id"],
        knowledge_space_id=row["knowledge_space_id"],
        operation=row["operation"],
        required_scopes=frozenset(Scope(value) for value in row["required_scopes"]),
        active=row["active"],
    )


class ControlPlaneRepository:
    """Persist control entities while requiring a workspace on every lookup."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_workspace(self, entity: Workspace) -> Workspace:
        result = await self._session.execute(
            insert(workspaces)
            .values(id=entity.id, name=entity.name, slug=entity.slug, active=entity.active)
            .returning(*workspaces.c)
        )
        return _workspace(result.mappings().one())

    async def get_workspace(self, workspace_id: UUID) -> Workspace | None:
        result = await self._session.execute(
            select(workspaces).where(workspaces.c.id == workspace_id)
        )
        row = result.mappings().first()
        return _workspace(row) if row else None

    async def create_application(self, entity: Application) -> Application:
        result = await self._session.execute(
            insert(applications)
            .values(
                id=entity.id,
                workspace_id=entity.workspace_id,
                name=entity.name,
                slug=entity.slug,
                scopes=sorted(scope.value for scope in entity.scopes),
                active=entity.active,
            )
            .returning(*applications.c)
        )
        row = result.mappings().one()
        if entity.default_knowledge_space_ids:
            await self._session.execute(
                insert(application_default_spaces),
                [
                    {
                        "application_id": entity.id,
                        "workspace_id": entity.workspace_id,
                        "knowledge_space_id": space_id,
                    }
                    for space_id in entity.default_knowledge_space_ids
                ],
            )
        return _application(row, default_knowledge_space_ids=entity.default_knowledge_space_ids)

    async def _default_space_ids(
        self, application_ids: tuple[UUID, ...]
    ) -> dict[UUID, frozenset[UUID]]:
        if not application_ids:
            return {}
        result = await self._session.execute(
            select(
                application_default_spaces.c.application_id,
                application_default_spaces.c.knowledge_space_id,
            ).where(application_default_spaces.c.application_id.in_(application_ids))
        )
        grouped: dict[UUID, set[UUID]] = {}
        for row in result.mappings():
            grouped.setdefault(row["application_id"], set()).add(row["knowledge_space_id"])
        return {application_id: frozenset(ids) for application_id, ids in grouped.items()}

    async def get_application(self, application_id: UUID, workspace_id: UUID) -> Application | None:
        result = await self._session.execute(
            select(applications).where(
                applications.c.id == application_id,
                applications.c.workspace_id == workspace_id,
            )
        )
        row = result.mappings().first()
        if row is None:
            return None
        default_spaces = await self._default_space_ids((application_id,))
        return _application(
            row, default_knowledge_space_ids=default_spaces.get(application_id, frozenset())
        )

    async def list_applications(self, workspace_id: UUID) -> tuple[Application, ...]:
        result = await self._session.execute(
            select(applications)
            .where(applications.c.workspace_id == workspace_id)
            .order_by(applications.c.slug)
        )
        rows = tuple(result.mappings())
        default_spaces = await self._default_space_ids(tuple(row["id"] for row in rows))
        return tuple(
            _application(
                row, default_knowledge_space_ids=default_spaces.get(row["id"], frozenset())
            )
            for row in rows
        )

    async def create_service_account(self, entity: ServiceAccount) -> ServiceAccount:
        result = await self._session.execute(
            insert(service_accounts)
            .values(
                id=entity.id,
                workspace_id=entity.workspace_id,
                application_id=entity.application_id,
                name=entity.name,
                scopes=sorted(scope.value for scope in entity.scopes),
                active=entity.active,
            )
            .returning(*service_accounts.c)
        )
        return _service_account(result.mappings().one())

    async def get_service_account(
        self, service_account_id: UUID, workspace_id: UUID
    ) -> ServiceAccount | None:
        result = await self._session.execute(
            select(service_accounts).where(
                service_accounts.c.id == service_account_id,
                service_accounts.c.workspace_id == workspace_id,
            )
        )
        row = result.mappings().first()
        return _service_account(row) if row else None

    async def get_service_account_by_id(self, service_account_id: UUID) -> ServiceAccount | None:
        result = await self._session.execute(
            select(service_accounts).where(service_accounts.c.id == service_account_id)
        )
        row = result.mappings().first()
        return _service_account(row) if row else None

    async def create_space(self, entity: KnowledgeSpace) -> KnowledgeSpace:
        result = await self._session.execute(
            insert(spaces)
            .values(
                id=entity.id,
                workspace_id=entity.workspace_id,
                name=entity.name,
                slug=entity.slug,
                active=entity.active,
                trust_required=entity.trust_required,
                data_policy=entity.data_policy.value,
                retention_days=entity.retention_days,
            )
            .returning(*spaces.c)
        )
        return _space(result.mappings().one())

    async def list_spaces(self, workspace_id: UUID) -> tuple[KnowledgeSpace, ...]:
        result = await self._session.execute(
            select(spaces).where(spaces.c.workspace_id == workspace_id).order_by(spaces.c.slug)
        )
        return tuple(_space(row) for row in result.mappings())

    async def update_space(self, entity: KnowledgeSpace) -> KnowledgeSpace:
        result = await self._session.execute(
            update(spaces)
            .where(spaces.c.id == entity.id, spaces.c.workspace_id == entity.workspace_id)
            .values(
                active=entity.active,
                trust_required=entity.trust_required,
                data_policy=entity.data_policy.value,
                retention_days=entity.retention_days,
            )
            .returning(*spaces.c)
        )
        return _space(result.mappings().one())

    async def create_grant(self, entity: Grant) -> Grant:
        result = await self._session.execute(
            insert(grants)
            .values(
                id=entity.id,
                workspace_id=entity.workspace_id,
                application_id=entity.application_id,
                knowledge_space_id=entity.knowledge_space_id,
                role=entity.role.value,
                active=entity.active,
            )
            .returning(*grants.c)
        )
        return _grant(result.mappings().one())

    async def list_grants(self, workspace_id: UUID) -> tuple[Grant, ...]:
        result = await self._session.execute(
            select(grants)
            .where(grants.c.workspace_id == workspace_id)
            .order_by(grants.c.created_at, grants.c.id)
        )
        return tuple(_grant(row) for row in result.mappings())

    async def create_user_grant(self, entity: UserGrant) -> UserGrant:
        result = await self._session.execute(
            insert(user_grants)
            .values(
                id=entity.id,
                workspace_id=entity.workspace_id,
                user_id=entity.user_id,
                knowledge_space_id=entity.knowledge_space_id,
                role=entity.role.value,
                active=entity.active,
            )
            .returning(*user_grants.c)
        )
        return _user_grant(result.mappings().one())

    async def list_user_grants(self, workspace_id: UUID) -> tuple[UserGrant, ...]:
        result = await self._session.execute(
            select(user_grants)
            .where(user_grants.c.workspace_id == workspace_id)
            .order_by(user_grants.c.created_at, user_grants.c.id)
        )
        return tuple(_user_grant(row) for row in result.mappings())

    async def create_policy(self, entity: Policy) -> Policy:
        result = await self._session.execute(
            insert(policies)
            .values(
                id=entity.id,
                workspace_id=entity.workspace_id,
                knowledge_space_id=entity.knowledge_space_id,
                operation=entity.operation,
                required_scopes=sorted(scope.value for scope in entity.required_scopes),
                active=entity.active,
            )
            .returning(*policies.c)
        )
        return _policy(result.mappings().one())

    async def list_policies(self, workspace_id: UUID) -> tuple[Policy, ...]:
        result = await self._session.execute(
            select(policies)
            .where(policies.c.workspace_id == workspace_id)
            .order_by(policies.c.operation, policies.c.id)
        )
        return tuple(_policy(row) for row in result.mappings())


__all__ = ["ControlPlaneRepository"]
