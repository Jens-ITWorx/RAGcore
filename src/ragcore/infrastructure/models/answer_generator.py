"""Production ``AnswerGenerator`` adapter backed by the local Ollama generation model.

Resolves the currently active :class:`GenerationProfile` (register/activate
by immutable UUID, mirroring embedding/reranker profiles -- never by the
caller-supplied ``generation_profile`` string, which is informational only)
and delegates to :class:`OllamaGenerationAdapter`, the already-hardened
local-only Ollama client.
"""

from __future__ import annotations

import httpx

from ragcore.application.limits import ConcurrencyBudget
from ragcore.application.models.generation import (
    GenerationProfileNotFoundError,
    GenerationProfileRegistry,
)
from ragcore.domain.control import KnowledgeSpace
from ragcore.infrastructure.models.ollama_generation import (
    GenerationProviderError,
    OllamaGenerationAdapter,
)
from ragcore.platform.telemetry import TelemetryMetrics


class AnswerGenerationUnavailableError(RuntimeError):
    """Raised when no active generation profile or the provider itself is unavailable."""


class OllamaAnswerGenerator:
    """Real ``AnswerGenerator``: resolves the active profile, then generates."""

    def __init__(
        self,
        registry: GenerationProfileRegistry,
        http_client: httpx.AsyncClient,
        *,
        base_url: str,
        concurrency_budget: ConcurrencyBudget | None = None,
        metrics: TelemetryMetrics | None = None,
    ) -> None:
        self._registry = registry
        self._http_client = http_client
        self._base_url = base_url
        self._concurrency_budget = concurrency_budget
        self._metrics = metrics

    async def generate(
        self, *, prompt: str, generation_profile: str, spaces: tuple[KnowledgeSpace, ...]
    ) -> str:
        try:
            profile = await self._registry.active()
        except GenerationProfileNotFoundError as error:
            raise AnswerGenerationUnavailableError("no active generation profile") from error
        adapter = OllamaGenerationAdapter(
            profile,
            self._http_client,
            base_url=self._base_url,
            concurrency_budget=self._concurrency_budget,
            metrics=self._metrics,
        )
        try:
            result = await adapter.generate(prompt)
        except GenerationProviderError as error:
            raise AnswerGenerationUnavailableError(error.code) from error
        return result.text


__all__ = ["AnswerGenerationUnavailableError", "OllamaAnswerGenerator"]
