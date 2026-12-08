"""I/O seams for the restore gate: disposable Postgres, disposable Qdrant,
and read-only access to a database's own control-plane rows.

Every port here operates purely on an explicitly-passed database URL or
collection name -- never an implicit "current" target -- so the same
adapter instance can safely read the live source and a disposable restore
target within one gate run without risk of a call landing on the wrong one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol
from uuid import UUID

from ragcore.domain.control import Grant, KnowledgeSpace, UserGrant


class PostgresRestorer(Protocol):
    """Stand up a disposable database and restore a dump into it."""

    async def create_empty_database(self, *, database_name: str) -> str:
        """Create a fresh, empty database and return its connection URL."""
        ...

    async def restore_dump(self, *, dump_path: Path, target_database_url: str) -> None: ...

    async def upgrade_to_head(self, *, target_database_url: str) -> str:
        """Apply migrations up to head and return the resulting revision."""
        ...

    async def drop_database(self, *, database_name: str) -> None: ...


class QdrantRestorer(Protocol):
    """Recreate collections and aliases from a backup's snapshot files."""

    async def restore_collection(self, *, snapshot_path: Path, collection_name: str) -> None: ...

    async def restore_aliases(self, *, alias_to_collection: Mapping[str, str]) -> None: ...

    async def scroll_point_ids(self, *, collection_name: str) -> frozenset[UUID]: ...

    async def fetch_point_payload(
        self, *, collection_name: str, point_id: UUID
    ) -> Mapping[str, object] | None: ...

    async def search_nearest(
        self, *, collection_name: str, query_vector: Sequence[float], limit: int = 1
    ) -> tuple[UUID, ...]:
        """Return the nearest point ids to ``query_vector``, best match first."""
        ...

    async def drop_collection(self, *, collection_name: str) -> None: ...


class ControlPlaneReader(Protocol):
    """Read the rows a retrieval authorization decision needs, from any database."""

    async def list_spaces(
        self, *, database_url: str, workspace_id: UUID
    ) -> tuple[KnowledgeSpace, ...]: ...

    async def list_grants(self, *, database_url: str, workspace_id: UUID) -> tuple[Grant, ...]: ...

    async def list_user_grants(
        self, *, database_url: str, workspace_id: UUID
    ) -> tuple[UserGrant, ...]: ...


__all__ = [
    "ControlPlaneReader",
    "PostgresRestorer",
    "QdrantRestorer",
]
