"""Read-only Qdrant verification for a pinned embedding selection."""

from __future__ import annotations

from collections.abc import Mapping
from uuid import UUID

import httpx
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models
from qdrant_client.http.exceptions import UnexpectedResponse

from ragcore.application.models.selection import (
    EmbeddingCutoverRejected,
    EmbeddingSelectionVerificationResult,
)
from ragcore.domain.models import EmbeddingProfile, EmbeddingSelection

_SCROLL_LIMIT = 256


class QdrantEmbeddingSelectionVerifier:
    """Verify named collection shape and every stored embedding identity pin."""

    def __init__(self, client: AsyncQdrantClient) -> None:
        self._client = client

    async def verify(
        self, selection: EmbeddingSelection, profile: EmbeddingProfile
    ) -> EmbeddingSelectionVerificationResult:
        if not selection.matches_profile(profile):
            raise EmbeddingCutoverRejected("selection does not match the registered profile")
        try:
            info = await self._client.get_collection(selection.collection_name)
            vectors = info.config.params.vectors
            dense = vectors.get("dense") if isinstance(vectors, dict) else None
            sparse = info.config.params.sparse_vectors
            if (
                dense is None
                or dense.size != selection.dimensions
                or dense.distance != models.Distance.COSINE
                or not isinstance(sparse, dict)
                or "sparse" not in sparse
            ):
                raise EmbeddingCutoverRejected(
                    "selected collection has an incompatible vector shape"
                )
            verified_point_count = 0
            offset: str | int | UUID | None = None
            while True:
                records, next_offset = await self._client.scroll(
                    collection_name=selection.collection_name,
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
                    if not isinstance(payload, Mapping):
                        raise EmbeddingCutoverRejected(
                            "selected collection contains a point without identity pins"
                        )
                    if (
                        payload.get("embedding_model_digest") != selection.model_digest
                        or payload.get("chunk_profile_version") != selection.version
                    ):
                        raise EmbeddingCutoverRejected(
                            "selected collection contains stale model or profile pins"
                        )
                    raw_space_id = payload.get("embedding_space_id")
                    actual_space_id = UUID(str(raw_space_id)) if raw_space_id is not None else None
                    if actual_space_id != selection.embedding_space_id:
                        raise EmbeddingCutoverRejected(
                            "selected collection contains a different embedding-space pin"
                        )
                if next_offset is None:
                    break
                offset = next_offset
            return EmbeddingSelectionVerificationResult(verified_point_count=verified_point_count)
        except EmbeddingCutoverRejected:
            raise
        except (httpx.TimeoutException, httpx.RequestError, UnexpectedResponse) as error:
            raise EmbeddingCutoverRejected(
                "selected Qdrant collection could not be verified"
            ) from error
        except (TypeError, ValueError, AttributeError) as error:
            raise EmbeddingCutoverRejected(
                "selected Qdrant collection returned invalid identity data"
            ) from error


__all__ = ["QdrantEmbeddingSelectionVerifier"]
