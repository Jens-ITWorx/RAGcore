"""Provider-aware construction for the active immutable embedding profile."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import httpx

from ragcore.application.limits import ConcurrencyBudget
from ragcore.application.models.selection import ResolvedEmbeddingSelection
from ragcore.config import Settings
from ragcore.domain.models import EmbeddingProfile, EmbeddingProvider
from ragcore.platform.telemetry import TelemetryMetrics

from .modelforge import ModelForgeEmbeddingAdapter
from .ollama import EmbeddingVector, OllamaEmbeddingAdapter


class EmbeddingAdapter(Protocol):
    async def embed(
        self, texts: Sequence[str], *, query: bool = False
    ) -> tuple[EmbeddingVector, ...]: ...


class EmbeddingAdapterFactory(Protocol):
    def __call__(
        self, profile: EmbeddingProfile, *, experiment_route_key: str | None = None
    ) -> EmbeddingAdapter: ...


def adapter_for_selection(
    factory: EmbeddingAdapterFactory, selected: ResolvedEmbeddingSelection
) -> EmbeddingAdapter:
    """Construct from one resolved selection, never from mutable route config."""

    if selected.selection.experiment_route_key is None:
        return factory(selected.profile)
    return factory(
        selected.profile,
        experiment_route_key=selected.selection.experiment_route_key,
    )


def create_embedding_adapter_factory(
    *,
    settings: Settings,
    http_client: httpx.AsyncClient,
    concurrency_budget: ConcurrencyBudget | None = None,
    metrics: TelemetryMetrics | None = None,
) -> EmbeddingAdapterFactory:
    """Build adapters only from the active profile's provider and its settings."""

    def create(
        profile: EmbeddingProfile, *, experiment_route_key: str | None = None
    ) -> EmbeddingAdapter:
        if profile.provider is EmbeddingProvider.OLLAMA:
            if experiment_route_key is not None:
                raise ValueError("Ollama profiles cannot pin a ModelForge experiment route")
            return OllamaEmbeddingAdapter(
                profile,
                http_client,
                base_url=settings.ollama_url,
                concurrency_budget=concurrency_budget,
                metrics=metrics,
            )
        if profile.provider is EmbeddingProvider.MODELFORGE:
            return ModelForgeEmbeddingAdapter(
                profile,
                http_client,
                base_url=settings.modelforge_base_url,
                credential_file=Path(settings.modelforge_credential_file),
                capability=settings.modelforge_embedding_capability,
                experiment_route=experiment_route_key,
                concurrency_budget=concurrency_budget,
                metrics=metrics,
            )
        raise ValueError("embedding profile provider is not supported")

    return create


__all__ = [
    "EmbeddingAdapter",
    "EmbeddingAdapterFactory",
    "adapter_for_selection",
    "create_embedding_adapter_factory",
]
