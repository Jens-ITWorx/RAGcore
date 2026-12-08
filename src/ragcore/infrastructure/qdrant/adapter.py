"""Fail-closed Qdrant collection and idempotent point operations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final
from uuid import UUID

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models
from qdrant_client.http.exceptions import UnexpectedResponse

from ragcore.application.indexes.models import (
    IndexTargetExistsError,
    fingerprint_values,
    index_point_fingerprint,
    point_wire_bytes,
    wire_fingerprint_values,
)
from ragcore.infrastructure.qdrant.models import (
    CollectionProfile,
    IndexPoint,
)

MAX_POINTS_PER_OPERATION: Final = 10_000
MAX_BATCH_BYTES: Final = 32 * 1024 * 1024
REQUIRED_PAYLOAD_INDEXES: Final[tuple[str, ...]] = (
    "workspace_id",
    "space_id",
    "document_id",
    "document_version_id",
    "source_id",
    "status",
    "content_type",
    "language",
    "trust_level",
)


class QdrantIndexError(RuntimeError):
    """Stable adapter error for an operation that cannot be completed safely."""


class CollectionProfileMismatchError(QdrantIndexError):
    """Raised when an existing collection violates the requested profile."""


class QdrantIndexAdapter:
    """Own Qdrant settings and expose only typed point-ID operations."""

    def __init__(self, client: AsyncQdrantClient) -> None:
        self._client = client

    async def ensure_collection_storage(self, profile: CollectionProfile) -> None:
        """Create and validate a collection and its required payload indexes."""

        if await self._collection_exists(profile.collection_name):
            await self._validate_collection(profile)
        else:
            await self._create_collection(profile)
        await self._ensure_payload_indexes(profile)

    async def create_new_collection_storage(self, profile: CollectionProfile) -> None:
        """Create a collection that must not exist yet; never reuse one.

        A fresh shadow build deletes what it created when it fails, so it may
        only ever own a collection it created itself. Qdrant refuses to create
        an existing name, which also settles a race between two creators.
        """

        if await self._collection_exists(profile.collection_name):
            raise IndexTargetExistsError("target collection already exists")
        try:
            await self._create_collection(profile)
        except Exception:
            if await self._collection_exists(profile.collection_name):
                raise IndexTargetExistsError("target collection already exists") from None
            raise
        await self._ensure_payload_indexes(profile)

    async def _create_collection(self, profile: CollectionProfile) -> None:
        await self._client.create_collection(
            collection_name=profile.collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=profile.dimensions,
                    distance=models.Distance.COSINE,
                    on_disk=True,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    index=models.SparseIndexParams(on_disk=True),
                    modifier=models.Modifier.IDF,
                )
            },
            hnsw_config=models.HnswConfigDiff(
                m=16,
                ef_construct=128,
                on_disk=True,
            ),
            on_disk_payload=True,
            strict_mode_config=models.StrictModeConfig(enabled=True),
            timeout=30,
        )

    async def _ensure_payload_indexes(self, profile: CollectionProfile) -> None:
        for field_name in REQUIRED_PAYLOAD_INDEXES:
            await self._client.create_payload_index(
                collection_name=profile.collection_name,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True,
                timeout=30,
            )

    async def ensure_collection(self, profile: CollectionProfile) -> None:
        await self.ensure_collection_storage(profile)
        await self.activate_alias(profile)

    async def verify_existing_collection_storage(self, profile: CollectionProfile) -> None:
        """Read and validate a pinned collection without creating or mutating it."""

        if not await self._collection_exists(profile.collection_name):
            raise CollectionProfileMismatchError(
                "pinned embedding collection does not exist; refusing to recreate it"
            )
        await self._validate_collection(profile)

    async def activate_alias(self, profile: CollectionProfile) -> None:
        await self._ensure_alias(profile)

    async def upsert_points(
        self,
        profile: CollectionProfile,
        points: Sequence[IndexPoint],
    ) -> None:
        """Upsert typed points; repeating the same IDs is intentionally idempotent."""

        if not points:
            return
        if len(points) > MAX_POINTS_PER_OPERATION:
            raise ValueError("point operation exceeds the bounded batch size")
        qdrant_points = []
        estimated_bytes = 0
        for point in points:
            if len(point.dense_vector) != profile.dimensions:
                raise CollectionProfileMismatchError(
                    "point vector dimensions do not match the collection profile"
                )
            if point.payload.embedding_model_digest != profile.model_digest:
                raise CollectionProfileMismatchError(
                    "point model digest does not match the collection profile"
                )
            if point.payload.embedding_space_id != profile.embedding_space_id:
                raise CollectionProfileMismatchError(
                    "point embedding space does not match the collection profile"
                )
            if point.payload.chunk_profile_version != profile.version:
                raise CollectionProfileMismatchError(
                    "point chunk profile does not match the collection profile"
                )
            if point.payload.status != "published":
                raise CollectionProfileMismatchError(
                    "only published points may enter a searchable collection"
                )
            estimated_bytes += point_wire_bytes(point)
            if estimated_bytes > MAX_BATCH_BYTES:
                raise ValueError("point operation exceeds the serialized batch limit")
            vector: dict[str, object] = {"dense": list(point.dense_vector)}
            if point.sparse_indices:
                vector["sparse"] = models.SparseVector(
                    indices=list(point.sparse_indices), values=list(point.sparse_values)
                )
            payload = point.payload.as_dict()
            payload_wire_fingerprint = fingerprint_values(
                point_id=point.point_id,
                dense_vector=(),
                sparse_indices=(),
                sparse_values=(),
                payload=payload,
            )
            payload["index_fingerprint"] = index_point_fingerprint(point)
            payload["index_payload_wire_fingerprint"] = payload_wire_fingerprint
            qdrant_points.append(
                models.PointStruct(id=str(point.point_id), vector=vector, payload=payload)
            )
        await self._client.upsert(
            collection_name=profile.collection_name,
            points=qdrant_points,
            wait=True,
            timeout=30,
        )
        records = await self._client.retrieve(
            collection_name=profile.collection_name,
            ids=[str(point.point_id) for point in points],
            with_payload=False,
            with_vectors=True,
            timeout=30,
        )
        if len(records) != len(points):
            raise QdrantIndexError("Qdrant did not return every upserted point")
        for record in records:
            dense, sparse_indices, sparse_values = _wire_vectors(record.vector)
            vector_fingerprint = wire_fingerprint_values(
                point_id=UUID(str(record.id)),
                dense_vector=dense,
                sparse_indices=sparse_indices,
                sparse_values=sparse_values,
                payload={},
            )
            await self._client.set_payload(
                collection_name=profile.collection_name,
                payload={"index_vector_wire_fingerprint": vector_fingerprint},
                points=[str(record.id)],
                wait=True,
                timeout=30,
            )

    async def delete_points(
        self,
        profile: CollectionProfile,
        point_ids: Sequence[UUID],
    ) -> None:
        """Delete only explicit point IDs; arbitrary Qdrant filters are not exposed."""

        if not point_ids:
            return
        if len(point_ids) > MAX_POINTS_PER_OPERATION:
            raise ValueError("point operation exceeds the bounded batch size")
        await self._client.delete(
            collection_name=profile.collection_name,
            points_selector=models.PointIdsList(points=[str(point_id) for point_id in point_ids]),
            wait=True,
        )

    async def delete_raw_points(
        self,
        profile: CollectionProfile,
        raw_ids: Sequence[str],
    ) -> None:
        """Quarantine points by their exact stored id, including non-deterministic ones.

        Unlike ``delete_points``, this accepts ids that could not be parsed as the
        deterministic ``UUID`` identity so malformed or legacy points can still be
        removed by the id Qdrant actually stored. Qdrant's point-id wire format is a
        discriminated union of UUID-string and unsigned-integer: a digit-only raw id
        must be sent back as an ``int`` or Qdrant rejects it outright, so it cannot
        be quarantined at all.
        """

        if not raw_ids:
            return
        if len(raw_ids) > MAX_POINTS_PER_OPERATION:
            raise ValueError("point operation exceeds the bounded batch size")
        wire_ids = [_wire_point_id(raw_id) for raw_id in raw_ids]
        await self._client.delete(
            collection_name=profile.collection_name,
            points_selector=models.PointIdsList(points=wire_ids),
            wait=True,
        )

    async def _collection_exists(self, collection_name: str) -> bool:
        try:
            await self._client.get_collection(collection_name)
        except UnexpectedResponse as error:
            if error.status_code == 404:
                return False
            raise
        return True

    async def _validate_collection(self, profile: CollectionProfile) -> None:
        info = await self._client.get_collection(profile.collection_name)
        vectors = info.config.params.vectors
        if not isinstance(vectors, dict) or "dense" not in vectors:
            raise CollectionProfileMismatchError("collection has no named dense vector")
        dense = vectors["dense"]
        if dense.size != profile.dimensions or dense.distance != models.Distance.COSINE:
            raise CollectionProfileMismatchError("collection vector settings do not match profile")
        sparse = info.config.params.sparse_vectors
        if not isinstance(sparse, dict) or "sparse" not in sparse:
            raise CollectionProfileMismatchError("collection has no named sparse vector")

    async def _ensure_alias(self, profile: CollectionProfile) -> None:
        aliases = await self._client.get_aliases()
        current = next(
            (
                alias.collection_name
                for alias in aliases.aliases
                if alias.alias_name == profile.alias_name
            ),
            None,
        )
        if current == profile.collection_name:
            return

        actions: list[models.CreateAliasOperation | models.DeleteAliasOperation] = []
        if current is not None:
            actions.append(
                models.DeleteAliasOperation(
                    delete_alias=models.DeleteAlias(alias_name=profile.alias_name)
                )
            )
        actions.append(
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(
                    collection_name=profile.collection_name,
                    alias_name=profile.alias_name,
                )
            )
        )
        await self._client.update_collection_aliases(change_aliases_operations=actions)
        aliases = await self._client.get_aliases()
        if not any(
            alias.alias_name == profile.alias_name
            and alias.collection_name == profile.collection_name
            for alias in aliases.aliases
        ):
            raise QdrantIndexError("alias activation did not reach the requested collection")


def _wire_point_id(raw_id: str) -> str | int:
    return int(raw_id) if raw_id.isdigit() else raw_id


def _wire_vectors(
    vector: object,
) -> tuple[tuple[float, ...], tuple[int, ...], tuple[float, ...]]:
    if not isinstance(vector, Mapping):
        raise QdrantIndexError("Qdrant returned no named vectors")
    dense = vector.get("dense")
    if not isinstance(dense, Sequence) or not dense:
        raise QdrantIndexError("Qdrant returned no dense vector")
    sparse = vector.get("sparse")
    if isinstance(sparse, Mapping):
        indices = sparse.get("indices", ())
        values = sparse.get("values", ())
    else:
        indices = getattr(sparse, "indices", ())
        values = getattr(sparse, "values", ())
    if not isinstance(indices, Sequence) or not isinstance(values, Sequence):
        raise QdrantIndexError("Qdrant returned an invalid sparse vector")
    return (
        tuple(float(value) for value in dense),
        tuple(int(value) for value in indices),
        tuple(float(value) for value in values),
    )


__all__ = [
    "MAX_POINTS_PER_OPERATION",
    "REQUIRED_PAYLOAD_INDEXES",
    "CollectionProfileMismatchError",
    "QdrantIndexAdapter",
    "QdrantIndexError",
]
