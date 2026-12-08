"""Auth and service dependencies for document read/retire/reconcile routes."""

from __future__ import annotations

from typing import cast

from fastapi import Request

from ragcore.api.v1.control.bearer_auth import bearer_principal
from ragcore.application.indexes.space_reconcile import SpaceIndexReconciler, SpaceIndexStore
from ragcore.application.models.selection import (
    EmbeddingSelectionError,
)
from ragcore.domain.control import Scope
from ragcore.infrastructure.qdrant.models import CollectionKind, CollectionProfile
from ragcore.infrastructure.qdrant.rebuild import QdrantRebuildStore

# A sync client may read the identity/active version of documents with either scope:
# deciding skip-vs-update is part of syncing, not a separate reading privilege.
get_documents_read_principal = bearer_principal(Scope.DOCUMENTS_READ, Scope.SOURCES_SYNC)
get_documents_sync_principal = bearer_principal(Scope.SOURCES_SYNC)


async def get_space_index_reconciler(request: Request) -> SpaceIndexReconciler | None:
    """Build the per-space reconciler from the running app's own Qdrant client and
    active durable selection — the same collection the ingest handler writes to.
    ``None`` when the index backend or selection is unavailable; the route turns
    that into a 503 instead of reconciling against a different profile."""

    qdrant_client = getattr(request.app.state, "qdrant_client", None)
    resolver = getattr(request.app.state, "embedding_selection_service", None)
    if qdrant_client is None or resolver is None:
        return None
    try:
        selected = await resolver.resolve_active()
    except EmbeddingSelectionError:
        return None
    embedding_profile = selected.profile
    profile = CollectionProfile(
        kind=CollectionKind.DENSE,
        profile=embedding_profile.profile,
        version=embedding_profile.version,
        dimensions=embedding_profile.dimensions,
        model_digest=embedding_profile.model_digest,
        embedding_space_id=embedding_profile.embedding_space_id,
    )
    return SpaceIndexReconciler(cast(SpaceIndexStore, QdrantRebuildStore(qdrant_client)), profile)


__all__ = [
    "get_documents_read_principal",
    "get_documents_sync_principal",
    "get_space_index_reconciler",
]
