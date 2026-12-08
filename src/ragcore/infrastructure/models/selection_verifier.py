"""Provider and Qdrant preflight checks for embedding selection operations."""

from __future__ import annotations

from typing import Protocol
from uuid import UUID

from ragcore.application.models.selection import (
    EmbeddingCutoverRejected,
    EmbeddingSelectionVerificationResult,
    ResolvedEmbeddingSelection,
)
from ragcore.domain.models import EmbeddingProfile, EmbeddingProvider, EmbeddingSelection

from .embedding_factory import EmbeddingAdapterFactory, adapter_for_selection
from .modelforge import ModelForgeEmbeddingAdapter


class SelectionComponentVerifier(Protocol):
    async def verify(
        self, selection: EmbeddingSelection, profile: EmbeddingProfile
    ) -> EmbeddingSelectionVerificationResult: ...


class ModelForgeRouteSelectionVerifier:
    """Probe the exact selected route and retain its gateway request IDs."""

    def __init__(self, adapter_factory: EmbeddingAdapterFactory) -> None:
        self._adapter_factory = adapter_factory

    async def verify(
        self, selection: EmbeddingSelection, profile: EmbeddingProfile
    ) -> EmbeddingSelectionVerificationResult:
        if profile.provider is not EmbeddingProvider.MODELFORGE:
            return EmbeddingSelectionVerificationResult()
        adapter = adapter_for_selection(
            self._adapter_factory,
            ResolvedEmbeddingSelection(generation=0, profile=profile, selection=selection),
        )
        if not isinstance(adapter, ModelForgeEmbeddingAdapter):
            raise EmbeddingCutoverRejected("selected ModelForge route has no ModelForge adapter")
        try:
            _vectors, evidence = await adapter.embed_with_evidence(
                ["RAGcore embedding selection identity probe"], query=True
            )
        except Exception as error:
            raise EmbeddingCutoverRejected(
                "selected ModelForge route failed its embedding identity probe"
            ) from error
        if not evidence.gateway_request_ids:
            raise EmbeddingCutoverRejected("ModelForge route probe returned no gateway identity")
        return EmbeddingSelectionVerificationResult(
            gateway_request_ids=evidence.gateway_request_ids
        )


class CompositeEmbeddingSelectionVerifier:
    """Require both provider identity and exact named-collection verification."""

    def __init__(self, *verifiers: SelectionComponentVerifier) -> None:
        if not verifiers:
            raise ValueError("at least one selection verifier is required")
        self._verifiers = verifiers

    async def verify(
        self, selection: EmbeddingSelection, profile: EmbeddingProfile
    ) -> EmbeddingSelectionVerificationResult:
        request_ids: list[UUID] = []
        point_count = 0
        for verifier in self._verifiers:
            result = await verifier.verify(selection, profile)
            request_ids.extend(result.gateway_request_ids)
            point_count = max(point_count, result.verified_point_count)
        return EmbeddingSelectionVerificationResult(
            gateway_request_ids=tuple(request_ids),
            verified_point_count=point_count,
        )


__all__ = ["CompositeEmbeddingSelectionVerifier", "ModelForgeRouteSelectionVerifier"]
