"""Qdrant implementation of shadow-build and reconciliation storage ports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
from uuid import UUID

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models
from qdrant_client.http.exceptions import UnexpectedResponse

from ragcore.application.indexes.models import (
    MAX_INDEX_POINTS,
    IndexBuildError,
    MalformedIndexPoint,
    StoredIndexPoint,
    fingerprint_values,
    wire_fingerprint_values,
)
from ragcore.application.indexes.space_reconcile import SpacePoint
from ragcore.infrastructure.qdrant.adapter import QdrantIndexAdapter
from ragcore.infrastructure.qdrant.models import CollectionProfile, IndexPoint

_SCROLL_LIMIT = 1_000


class QdrantRebuildStore:
    """Keep shadow collection creation and alias mutation behind one port."""

    def __init__(
        self,
        client: AsyncQdrantClient,
        adapter: QdrantIndexAdapter | None = None,
    ) -> None:
        self._client = client
        self._adapter = adapter or QdrantIndexAdapter(client)

    async def collection_exists(self, profile: CollectionProfile) -> bool:
        return bool(await self._client.collection_exists(profile.collection_name))

    async def create_shadow(self, profile: CollectionProfile) -> None:
        await self._adapter.ensure_collection_storage(profile)

    async def create_new_shadow(self, profile: CollectionProfile) -> None:
        await self._adapter.create_new_collection_storage(profile)

    async def verify_existing_selection(self, profile: CollectionProfile) -> int:
        """Verify a selected collection's existence, shape, and every identity pin.

        Runtime ingest must never turn a missing pinned collection into a new,
        empty one. This path is read-only and deliberately separate from the
        shadow-build helper, which is allowed to create collections.
        """

        await self._adapter.verify_existing_collection_storage(profile)
        verified_point_count = 0
        offset: str | int | UUID | None = None
        expected_space_id = (
            str(profile.embedding_space_id) if profile.embedding_space_id is not None else None
        )
        while True:
            records, next_offset = await self._client.scroll(
                collection_name=profile.collection_name,
                offset=offset,
                limit=_SCROLL_LIMIT,
                with_payload=[
                    "embedding_model_digest",
                    "chunk_profile_version",
                    "embedding_space_id",
                ],
                with_vectors=False,
                timeout=30,
            )
            for record in records:
                verified_point_count += 1
                payload = record.payload
                if not isinstance(payload, Mapping) or (
                    payload.get("embedding_model_digest") != profile.model_digest
                    or payload.get("chunk_profile_version") != profile.version
                    or payload.get("embedding_space_id") != expected_space_id
                ):
                    raise IndexBuildError(
                        "pinned embedding collection contains incompatible identity pins"
                    )
                if verified_point_count > MAX_INDEX_POINTS:
                    raise IndexBuildError("pinned embedding collection point limit exceeded")
            if next_offset is None:
                return verified_point_count
            offset = next_offset

    async def delete_shadow(self, profile: CollectionProfile) -> None:
        """Best-effort compensation for a shadow that never reached activation."""

        try:
            await self._client.delete_collection(
                collection_name=profile.collection_name, timeout=30
            )
        except UnexpectedResponse as error:
            if error.status_code != 404:
                raise

    async def upsert_points(self, profile: CollectionProfile, points: Sequence[IndexPoint]) -> None:
        await self._adapter.upsert_points(profile, points)

    async def delete_points(self, profile: CollectionProfile, point_ids: Sequence[UUID]) -> None:
        await self._adapter.delete_points(profile, point_ids)

    async def delete_raw_points(self, profile: CollectionProfile, raw_ids: Sequence[str]) -> None:
        await self._adapter.delete_raw_points(profile, raw_ids)

    async def count_points(self, profile: CollectionProfile) -> int:
        result = await self._client.count(
            collection_name=profile.collection_name,
            exact=True,
            timeout=30,
        )
        return int(result.count)

    async def list_points(
        self, profile: CollectionProfile
    ) -> tuple[tuple[StoredIndexPoint, ...], tuple[MalformedIndexPoint, ...]]:
        """Scroll the collection in bounded batches, never aborting on one bad point.

        Points that fail identity, wire-integrity or shape checks are collected as
        diagnostics instead of raising, so a single corrupt or legacy point cannot
        block reconciliation of the rest of the collection.
        """

        stored: list[StoredIndexPoint] = []
        malformed: list[MalformedIndexPoint] = []
        offset: str | int | UUID | None = None
        while True:
            records, next_offset = await self._client.scroll(
                collection_name=profile.collection_name,
                offset=offset,
                limit=_SCROLL_LIMIT,
                with_payload=True,
                with_vectors=True,
                timeout=30,
            )
            for record in records:
                try:
                    stored.append(_stored_point(record))
                except IndexBuildError as error:
                    malformed.append(_malformed_point(record, str(error)))
            if len(stored) + len(malformed) > MAX_INDEX_POINTS:
                raise IndexBuildError("indexed point limit exceeded")
            if next_offset is None:
                break
            offset = next_offset
        return (
            tuple(sorted(stored, key=lambda item: str(item.point_id))),
            tuple(sorted(malformed, key=lambda item: item.raw_id)),
        )

    async def list_space_points(
        self, profile: CollectionProfile, space_id: UUID
    ) -> tuple[SpacePoint, ...]:
        """Scroll only the points whose payload ``space_id`` is the given space.

        Payload-only (no vectors), bounded batches, and a server-side filter so a
        per-space reconciliation never reads another tenant's points. Points
        without a well-formed ``document_id``/``document_version_id`` payload are
        skipped here (they are the full-collection reconcile's concern).
        """

        points: list[SpacePoint] = []
        offset: str | int | UUID | None = None
        space_filter = models.Filter(
            must=[
                models.FieldCondition(key="space_id", match=models.MatchValue(value=str(space_id)))
            ]
        )
        while True:
            records, next_offset = await self._client.scroll(
                collection_name=profile.collection_name,
                scroll_filter=space_filter,
                offset=offset,
                limit=_SCROLL_LIMIT,
                with_payload=["document_id", "document_version_id", "space_id"],
                with_vectors=False,
                timeout=30,
            )
            for record in records:
                payload = record.payload or {}
                try:
                    point_id = UUID(str(record.id))
                    document_id = UUID(str(payload.get("document_id")))
                    version_id = UUID(str(payload.get("document_version_id")))
                except (ValueError, TypeError):
                    continue
                if str(payload.get("space_id")) != str(space_id):
                    continue
                points.append(
                    SpacePoint(
                        point_id=point_id, document_id=document_id, document_version_id=version_id
                    )
                )
            if len(points) > MAX_INDEX_POINTS:
                raise IndexBuildError("indexed point limit exceeded")
            if next_offset is None:
                break
            offset = next_offset
        return tuple(sorted(points, key=lambda item: str(item.point_id)))

    async def current_alias_target(self, alias_name: str) -> str | None:
        aliases = await self._client.get_aliases()
        return next(
            (alias.collection_name for alias in aliases.aliases if alias.alias_name == alias_name),
            None,
        )

    async def activate(self, profile: CollectionProfile) -> None:
        await self._adapter.activate_alias(profile)

    async def rollback(self, alias_name: str, previous_collection: str | None) -> None:
        current = await self.current_alias_target(alias_name)
        operations: list[models.CreateAliasOperation | models.DeleteAliasOperation] = []
        if current is not None:
            operations.append(
                models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias_name))
            )
        if previous_collection is not None:
            operations.append(
                models.CreateAliasOperation(
                    create_alias=models.CreateAlias(
                        alias_name=alias_name,
                        collection_name=previous_collection,
                    )
                )
            )
        await self._client.update_collection_aliases(change_aliases_operations=operations)
        if await self.current_alias_target(alias_name) != previous_collection:
            raise IndexBuildError("alias rollback did not reach the previous collection")


def _malformed_point(record: Any, reason: str) -> MalformedIndexPoint:
    raw_id = str(record.id)
    try:
        point_id: UUID | None = UUID(raw_id)
    except ValueError:
        point_id = None
    return MalformedIndexPoint(point_id=point_id, raw_id=raw_id, reason=reason)


def _stored_point(record: Any) -> StoredIndexPoint:
    try:
        point_id = UUID(str(record.id))
    except ValueError as error:
        raise IndexBuildError("indexed point has a non-deterministic point id") from error
    payload = record.payload
    if not isinstance(payload, Mapping):
        raise IndexBuildError("indexed point has no typed payload")
    dense, sparse_indices, sparse_values = _vectors(record.vector)
    fingerprint = payload.get("index_fingerprint")
    payload_wire_fingerprint = payload.get("index_payload_wire_fingerprint")
    vector_wire_fingerprint = payload.get("index_vector_wire_fingerprint")
    if not isinstance(fingerprint, str) or len(fingerprint) != 64:
        raise IndexBuildError("indexed point has no authoritative fingerprint")
    if not isinstance(payload_wire_fingerprint, str) or len(payload_wire_fingerprint) != 64:
        raise IndexBuildError("indexed point has no payload wire fingerprint")
    if not isinstance(vector_wire_fingerprint, str) or len(vector_wire_fingerprint) != 64:
        raise IndexBuildError("indexed point has no vector wire fingerprint")
    base_payload = dict(payload)
    base_payload.pop("index_fingerprint", None)
    base_payload.pop("index_payload_wire_fingerprint", None)
    base_payload.pop("index_vector_wire_fingerprint", None)
    actual_payload_wire_fingerprint = fingerprint_values(
        point_id=point_id,
        dense_vector=(),
        sparse_indices=(),
        sparse_values=(),
        payload=base_payload,
    )
    actual_vector_wire_fingerprint = wire_fingerprint_values(
        point_id=point_id,
        dense_vector=dense,
        sparse_indices=sparse_indices,
        sparse_values=sparse_values,
        payload={},
    )
    if actual_payload_wire_fingerprint != payload_wire_fingerprint:
        raise IndexBuildError("indexed point payload wire integrity check failed")
    if actual_vector_wire_fingerprint != vector_wire_fingerprint:
        raise IndexBuildError("indexed point vector wire integrity check failed")
    return StoredIndexPoint(point_id=point_id, fingerprint=fingerprint)


def _vectors(vector: object) -> tuple[tuple[float, ...], tuple[int, ...], tuple[float, ...]]:
    if not isinstance(vector, Mapping):
        raise IndexBuildError("indexed point has no named vectors")
    dense = vector.get("dense")
    sparse = vector.get("sparse")
    dense_values = tuple(float(value) for value in dense) if isinstance(dense, Sequence) else ()
    if not dense_values:
        raise IndexBuildError("indexed point has no dense vector")
    if isinstance(sparse, Mapping):
        indices = sparse.get("indices", ())
        values = sparse.get("values", ())
    else:
        indices = getattr(sparse, "indices", ())
        values = getattr(sparse, "values", ())
    if not isinstance(indices, Sequence) or not isinstance(values, Sequence):
        raise IndexBuildError("indexed point has an invalid sparse vector")
    return (
        dense_values,
        tuple(int(value) for value in indices),
        tuple(float(value) for value in values),
    )


__all__ = ["QdrantRebuildStore"]
