from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from qdrant_client.http import models
from qdrant_client.http.exceptions import UnexpectedResponse

from ragcore.application.indexes.models import IndexBuildError
from ragcore.infrastructure.qdrant.adapter import CollectionProfileMismatchError
from ragcore.infrastructure.qdrant.models import CollectionKind, CollectionProfile
from ragcore.infrastructure.qdrant.rebuild import QdrantRebuildStore


class MissingQdrantCollection:
    def __init__(self) -> None:
        self.reads = 0
        self.creates = 0

    async def get_collection(self, _name: str) -> object:
        self.reads += 1
        raise UnexpectedResponse(404, "Not Found", b"missing", httpx.Headers())

    async def create_collection(self, **_kwargs: object) -> None:
        self.creates += 1


@pytest.mark.asyncio
async def test_selected_collection_verification_fails_without_recreating_missing_collection() -> (
    None
):
    client = MissingQdrantCollection()
    profile = CollectionProfile(
        kind=CollectionKind.DENSE,
        profile="selected-profile",
        version="v2",
        dimensions=4,
        model_digest="a" * 64,
        embedding_space_id=uuid4(),
    )

    with pytest.raises(CollectionProfileMismatchError, match="refusing to recreate"):
        await QdrantRebuildStore(client).verify_existing_selection(profile)  # type: ignore[arg-type]

    assert client.reads == 1
    assert client.creates == 0


@pytest.mark.asyncio
async def test_selected_collection_verification_checks_every_existing_point_pin() -> None:
    space_id = uuid4()

    class StalePinnedCollection:
        async def get_collection(self, _name: str) -> object:
            return SimpleNamespace(
                config=SimpleNamespace(
                    params=SimpleNamespace(
                        vectors={
                            "dense": models.VectorParams(size=4, distance=models.Distance.COSINE)
                        },
                        sparse_vectors={"sparse": models.SparseVectorParams()},
                    )
                )
            )

        async def scroll(self, **_kwargs: object) -> tuple[list[SimpleNamespace], None]:
            return [
                SimpleNamespace(
                    payload={
                        "embedding_model_digest": "b" * 64,
                        "chunk_profile_version": "v2",
                        "embedding_space_id": str(space_id),
                    }
                )
            ], None

    profile = CollectionProfile(
        kind=CollectionKind.DENSE,
        profile="selected-profile",
        version="v2",
        dimensions=4,
        model_digest="a" * 64,
        embedding_space_id=space_id,
    )

    with pytest.raises(IndexBuildError, match="incompatible identity pins"):
        await QdrantRebuildStore(StalePinnedCollection()).verify_existing_selection(  # type: ignore[arg-type]
            profile
        )
