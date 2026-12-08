"""Real Qdrant collection/alias restore from local snapshot files."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from uuid import UUID

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models
from qdrant_client.http.exceptions import UnexpectedResponse

from ragcore.application.restore.models import RestoreError

_SCROLL_PAGE_SIZE = 256


class QdrantHttpRestorer:
    """Upload each backup snapshot back into a fresh, disposable collection.

    Uses the raw ``recover_from_uploaded_snapshot`` REST call (there is no
    high-level ``AsyncQdrantClient`` wrapper for it, only the URL-based
    ``recover_snapshot``, which would require the server to fetch the file
    itself from a reachable location) -- the same "reach for the generated
    REST client when the high-level wrapper doesn't cover an operation"
    pattern this codebase already uses for the equivalent download gap in
    ``infrastructure/backup/qdrant_snapshot.py``.
    """

    def __init__(self, *, client: AsyncQdrantClient) -> None:
        self._client = client

    async def restore_collection(self, *, snapshot_path: Path, collection_name: str) -> None:
        with snapshot_path.open("rb") as snapshot_file:
            await self._client.http.snapshots_api.recover_from_uploaded_snapshot(
                collection_name=collection_name, wait=True, snapshot=snapshot_file
            )

    async def restore_aliases(self, *, alias_to_collection: Mapping[str, str]) -> None:
        await self._client.update_collection_aliases(
            change_aliases_operations=[
                models.CreateAliasOperation(
                    create_alias=models.CreateAlias(
                        collection_name=collection_name, alias_name=alias
                    )
                )
                for alias, collection_name in alias_to_collection.items()
            ]
        )

    async def scroll_point_ids(self, *, collection_name: str) -> frozenset[UUID]:
        point_ids: set[UUID] = set()
        offset = None
        while True:
            points, offset = await self._client.scroll(
                collection_name=collection_name,
                limit=_SCROLL_PAGE_SIZE,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            point_ids.update(UUID(str(point.id)) for point in points)
            if offset is None:
                break
        return frozenset(point_ids)

    async def fetch_point_payload(
        self, *, collection_name: str, point_id: UUID
    ) -> Mapping[str, object] | None:
        try:
            records = await self._client.retrieve(
                collection_name=collection_name,
                ids=[str(point_id)],
                with_payload=True,
                with_vectors=False,
            )
        except UnexpectedResponse:
            return None
        if not records:
            return None
        return records[0].payload or {}

    async def search_nearest(
        self, *, collection_name: str, query_vector: Sequence[float], limit: int = 1
    ) -> tuple[UUID, ...]:
        try:
            response = await self._client.query_points(
                collection_name=collection_name,
                query=list(query_vector),
                using="dense",
                limit=limit,
                with_payload=False,
            )
        except UnexpectedResponse as exc:
            raise RestoreError(
                f"golden-query search failed against {collection_name}: {exc}"
            ) from exc
        return tuple(UUID(str(point.id)) for point in response.points)

    async def drop_collection(self, *, collection_name: str) -> None:
        await self._client.delete_collection(collection_name)


__all__ = ["QdrantHttpRestorer"]
