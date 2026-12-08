"""A minimal, real golden-smoke check for a freshly built Qdrant collection."""

from __future__ import annotations

import asyncio

from qdrant_client import AsyncQdrantClient

from ragcore.application.indexes.models import CollectionProfileLike, IndexBuildError

_TIMEOUT_SECONDS = 30


class QdrantGoldenSmoke:
    """Confirm a shadow collection answers a bounded dense query before activation.

    Deliberately narrow: it only proves the collection is queryable with the
    right named vector and returns at least one point, matching exactly what
    ``IndexBuildService.build`` needs before flipping the alias. It does not
    (and cannot, without knowing the candidate embedding model's real semantic
    space) assert anything about result *quality* -- that is the activation
    gate's job (``evaluate_gate`` over real evaluation-run metrics), not the
    smoke check's. The probe vector's length is read back from the collection
    itself (``CollectionProfileLike`` carries no dimension count), so this
    works for any embedding model's dimensionality.
    """

    def __init__(self, client: AsyncQdrantClient) -> None:
        self._client = client

    async def run(self, profile: CollectionProfileLike) -> None:
        try:
            # get_collection takes no timeout kwarg in this client version
            # (only query_points does); enforce a bound ourselves.
            info = await asyncio.wait_for(
                self._client.get_collection(profile.collection_name),
                timeout=_TIMEOUT_SECONDS,
            )
            vectors = info.config.params.vectors
            dense = vectors.get("dense") if isinstance(vectors, dict) else None
            if dense is None or not dense.size:
                raise IndexBuildError("golden smoke could not determine the dense vector size")
            probe = [0.1] * dense.size
            response = await self._client.query_points(
                collection_name=profile.collection_name,
                query=probe,
                using="dense",
                limit=1,
                with_payload=False,
                timeout=_TIMEOUT_SECONDS,
            )
        except IndexBuildError:
            raise
        except Exception as error:
            raise IndexBuildError("golden smoke query failed") from error
        if not response.points:
            raise IndexBuildError("golden smoke query returned no points")


__all__ = ["QdrantGoldenSmoke"]
