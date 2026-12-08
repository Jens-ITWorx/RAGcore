"""Batch byte-quota boundaries: exact limit, one byte over, and fail-closed I/O."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

from ragcore.application.indexes.models import point_wire_bytes
from ragcore.infrastructure.qdrant import adapter as adapter_module
from ragcore.infrastructure.qdrant.adapter import QdrantIndexAdapter
from ragcore.infrastructure.qdrant.models import (
    CollectionKind,
    CollectionProfile,
    IndexPayload,
    IndexPoint,
)


class _RefusingClient:
    """Proves a quota rejection happens before any network mutation is attempted."""

    async def upsert(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("upsert must not run once the batch quota is exceeded")

    async def retrieve(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("retrieve must not run once the batch quota is exceeded")

    async def set_payload(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("set_payload must not run once the batch quota is exceeded")


class _RecordingClient:
    """A minimal working double so an at-quota batch can complete normally."""

    def __init__(self) -> None:
        self.upserted_ids: list[str] = []

    async def upsert(self, *, points: Any, **kwargs: Any) -> None:
        self.upserted_ids = [point.id for point in points]

    async def retrieve(self, *, ids: list[str], **kwargs: Any) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(
                id=point_id,
                vector={
                    "dense": [0.1, 0.2, 0.3, 0.4],
                    "sparse": SimpleNamespace(indices=[1], values=[0.5]),
                },
            )
            for point_id in ids
        ]

    async def set_payload(self, **kwargs: Any) -> None:
        return None


def _profile() -> CollectionProfile:
    return CollectionProfile(
        kind=CollectionKind.DENSE,
        profile="quota",
        version="v1",
        dimensions=4,
        model_digest="a" * 64,
    )


def _point(profile: CollectionProfile, *, text: str = "x" * 1000) -> IndexPoint:
    chunk_id = uuid4()
    return IndexPoint(
        point_id=chunk_id,
        dense_vector=(0.1, 0.2, 0.3, 0.4),
        sparse_indices=(1, 2),
        sparse_values=(0.5, 0.5),
        payload=IndexPayload(
            workspace_id=uuid4(),
            space_id=uuid4(),
            document_id=uuid4(),
            document_version_id=uuid4(),
            chunk_id=chunk_id,
            parent_chunk_id=None,
            source_id=uuid4(),
            status="published",
            content_type="text/markdown",
            language="en",
            trust_level="source",
            location={"page": 1},
            parser_version="text-v1",
            chunk_profile_version=profile.version,
            embedding_model_digest=profile.model_digest,
            text=text,
            excerpt="short excerpt",
        ),
    )


async def test_batch_exactly_at_the_byte_limit_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    profile = _profile()
    point = _point(profile)
    monkeypatch.setattr(adapter_module, "MAX_BATCH_BYTES", point_wire_bytes(point))
    adapter = QdrantIndexAdapter(_RecordingClient())  # type: ignore[arg-type]

    await adapter.upsert_points(profile, (point,))


async def test_batch_one_byte_over_the_limit_is_rejected_with_no_partial_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = _profile()
    point = _point(profile)
    monkeypatch.setattr(adapter_module, "MAX_BATCH_BYTES", point_wire_bytes(point) - 1)
    adapter = QdrantIndexAdapter(_RefusingClient())  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="serialized batch limit"):
        await adapter.upsert_points(profile, (point,))


async def test_batch_quota_counts_every_metadata_field_not_only_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = _profile()
    small = _point(profile, text="short")
    large_location = replace(
        small.payload, location={f"k{i}": f"v{i}" for i in range(500)}
    )
    large_metadata_point = replace(small, payload=large_location)

    # Set the limit strictly between the two sizes: only the metadata-heavy point
    # must be rejected, proving the estimate is not text/excerpt-only.
    threshold = (point_wire_bytes(small) + point_wire_bytes(large_metadata_point)) // 2
    monkeypatch.setattr(adapter_module, "MAX_BATCH_BYTES", threshold)

    accepting_adapter = QdrantIndexAdapter(_RecordingClient())  # type: ignore[arg-type]
    await accepting_adapter.upsert_points(profile, (small,))

    refusing_adapter = QdrantIndexAdapter(_RefusingClient())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="serialized batch limit"):
        await refusing_adapter.upsert_points(profile, (large_metadata_point,))


async def test_batch_quota_counts_multibyte_unicode_by_real_utf8_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = _profile()
    ascii_point = _point(profile, text="a" * 300)
    multibyte_point = _point(profile, text="漢" * 300)

    assert point_wire_bytes(multibyte_point) > point_wire_bytes(ascii_point)

    monkeypatch.setattr(adapter_module, "MAX_BATCH_BYTES", point_wire_bytes(ascii_point))
    refusing_adapter = QdrantIndexAdapter(_RefusingClient())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="serialized batch limit"):
        await refusing_adapter.upsert_points(profile, (multibyte_point,))


async def test_batch_quota_is_cumulative_across_many_small_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = _profile()
    points = tuple(_point(profile, text=f"passage {i}") for i in range(20))
    per_point = point_wire_bytes(points[0])
    # Allow 5 points' worth of bytes; the 6th must trip the cumulative check even
    # though no single point is anywhere near the limit on its own.
    monkeypatch.setattr(adapter_module, "MAX_BATCH_BYTES", per_point * 5 + per_point // 2)

    refusing_adapter = QdrantIndexAdapter(_RefusingClient())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="serialized batch limit"):
        await refusing_adapter.upsert_points(profile, points)
