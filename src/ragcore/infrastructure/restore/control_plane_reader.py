"""Read control-plane rows from an arbitrary database (source or restored)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from uuid import UUID

from sqlalchemy.ext.asyncio import create_async_engine

from ragcore.domain.control import Grant, KnowledgeSpace, UserGrant
from ragcore.infrastructure.database import create_session_factory
from ragcore.infrastructure.database.control.repositories import ControlPlaneRepository


class SqlAlchemyControlPlaneReader:
    """Open a short-lived engine per call, scoped to the given database URL.

    This is a low-frequency operational path (a restore-gate run, not a hot
    request path), so a fresh engine per call is simpler and safer than
    caching one per URL -- there is no risk of a stale connection pointing
    at a database that no longer exists once a disposable target is dropped.
    """

    async def list_spaces(
        self, *, database_url: str, workspace_id: UUID
    ) -> tuple[KnowledgeSpace, ...]:
        return await self._read(
            database_url, lambda repo: repo.list_spaces(workspace_id)
        )

    async def list_grants(self, *, database_url: str, workspace_id: UUID) -> tuple[Grant, ...]:
        return await self._read(
            database_url, lambda repo: repo.list_grants(workspace_id)
        )

    async def list_user_grants(
        self, *, database_url: str, workspace_id: UUID
    ) -> tuple[UserGrant, ...]:
        return await self._read(
            database_url, lambda repo: repo.list_user_grants(workspace_id)
        )

    async def _read[T](
        self, database_url: str, read: Callable[[ControlPlaneRepository], Awaitable[T]]
    ) -> T:
        engine = create_async_engine(database_url)
        try:
            session_factory = create_session_factory(engine)
            async with session_factory() as session:
                return await read(ControlPlaneRepository(session))
        finally:
            await engine.dispose()


__all__ = ["SqlAlchemyControlPlaneReader"]
