"""Cumulative per-build byte quota: many small points must not evade it."""

from __future__ import annotations

from collections.abc import AsyncIterator
from uuid import uuid4

import pytest

import ragcore.application.indexes.service as service_module
from ragcore.application.indexes import models as models_module
from ragcore.application.indexes.models import IndexBuildError
from ragcore.application.indexes.service import _stream_build
from ragcore.infrastructure.qdrant.models import (
    CollectionKind,
    CollectionProfile,
    IndexPayload,
    IndexPoint,
)


def _profile() -> CollectionProfile:
    return CollectionProfile(
        kind=CollectionKind.DENSE,
        profile="build-quota",
        version="v1",
        dimensions=4,
        model_digest="a" * 64,
    )


def _point(profile: CollectionProfile, index: int) -> IndexPoint:
    chunk_id = uuid4()
    return IndexPoint(
        point_id=chunk_id,
        dense_vector=(0.1, 0.2, 0.3, 0.4),
        sparse_indices=(),
        sparse_values=(),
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
            location={"page": index},
            parser_version="text-v1",
            chunk_profile_version=profile.version,
            embedding_model_digest=profile.model_digest,
            text=f"passage {index}",
            excerpt=f"passage {index}",
        ),
    )


class _RecordingStore:
    def __init__(self) -> None:
        self.upserted: list[IndexPoint] = []

    async def upsert_points(self, profile: CollectionProfile, points: object) -> None:
        self.upserted.extend(points)  # type: ignore[arg-type]


class _ListSource:
    def __init__(self, points: tuple[IndexPoint, ...]) -> None:
        self._points = points

    async def iter_points(self, profile: CollectionProfile) -> AsyncIterator[IndexPoint]:
        for point in self._points:
            yield point


async def test_many_small_points_are_bounded_by_the_cumulative_build_quota(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = _profile()
    points = tuple(_point(profile, index) for index in range(10))
    per_point_bytes = models_module.point_wire_bytes(points[0])
    # _stream_build resolves MAX_BUILD_BYTES against service.py's own module
    # globals (bound at import time), so it must be patched there, not on models.
    monkeypatch.setattr(
        service_module, "MAX_BUILD_BYTES", per_point_bytes * 5 + per_point_bytes // 2
    )

    store = _RecordingStore()
    with pytest.raises(IndexBuildError, match="byte quota"):
        await _stream_build(store, profile, _ListSource(points))

    # Fewer than all ten points may have been accepted; none beyond the quota.
    assert len(store.upserted) < len(points)


async def test_build_quota_is_not_evaded_by_many_tiny_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = _profile()
    points = tuple(_point(profile, index) for index in range(50))
    per_point_bytes = models_module.point_wire_bytes(points[0])

    monkeypatch.setattr(service_module, "MAX_BUILD_BYTES", per_point_bytes * 10)

    store = _RecordingStore()
    with pytest.raises(IndexBuildError, match="byte quota"):
        await _stream_build(store, profile, _ListSource(points))
