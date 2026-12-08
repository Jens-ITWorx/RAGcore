"""The one mapping from a registered embedding profile to its dense collection."""

from __future__ import annotations

from ragcore.domain.models import EmbeddingProfile
from ragcore.infrastructure.qdrant.models import CollectionKind, CollectionProfile


def collection_profile_for(profile: EmbeddingProfile) -> CollectionProfile:
    """Same identity ingest and search derive (``rag_dense_<profile>_<version>``)."""

    return CollectionProfile(
        kind=CollectionKind.DENSE,
        profile=profile.profile,
        version=profile.version,
        dimensions=profile.dimensions,
        model_digest=profile.model_digest,
        embedding_space_id=profile.embedding_space_id,
    )


__all__ = ["collection_profile_for"]
