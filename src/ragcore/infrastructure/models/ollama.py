"""Bounded async Ollama-compatible embedding adapter."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable, Sequence
from typing import Final
from urllib.parse import urlsplit

import httpx

from ragcore.application.limits.concurrency import ConcurrencyBudget
from ragcore.application.limits.models import ConcurrencyExceededError
from ragcore.domain.models import EmbeddingProfile, NormalizationMode
from ragcore.platform.telemetry import TelemetryMetrics

_PROVIDER_NAME = "ollama-embedding"

MAX_TOTAL_ITEMS: Final = 4_096
MAX_TOTAL_CHARACTERS: Final = 4_000_000
MAX_TOTAL_SECONDS: Final = 300.0
LOCAL_OLLAMA_HOSTS: Final = frozenset({"localhost", "127.0.0.1", "::1", "ollama"})
LOCAL_OLLAMA_PORTS: Final = frozenset({None, 11434})
MAX_BACKOFF_SECONDS: Final = 8.0
MAX_RESPONSE_BYTES: Final = 64 * 1024 * 1024
RETRYABLE_STATUS_CODES: Final = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
EmbeddingVector = tuple[float, ...]
Sleep = Callable[[float], Awaitable[None]]


class EmbeddingProviderError(RuntimeError):
    """Stable error for unavailable or malformed embedding-provider responses."""


class OllamaEmbeddingAdapter:
    """Embed one immutable profile with bounded batches and fail-closed responses."""

    def __init__(
        self,
        profile: EmbeddingProfile,
        client: httpx.AsyncClient,
        *,
        base_url: str,
        sleep: Sleep = asyncio.sleep,
        concurrency_budget: ConcurrencyBudget | None = None,
        metrics: TelemetryMetrics | None = None,
    ) -> None:
        parsed = urlsplit(base_url)
        if (
            parsed.scheme not in {"http", "https"}
            or parsed.hostname is None
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("base_url must be a credential-free HTTP(S) URL")
        if parsed.hostname.lower().rstrip(".") not in LOCAL_OLLAMA_HOSTS:
            raise ValueError("base_url must target an allowlisted local Ollama host")
        if parsed.port not in LOCAL_OLLAMA_PORTS or parsed.path not in {"", "/"}:
            raise ValueError("base_url must target the local Ollama origin")
        if getattr(client, "follow_redirects", False):
            raise ValueError("embedding client redirects must be disabled")
        base_url = base_url.rstrip("/")
        self._profile = profile
        self._client = client
        self._url = f"{base_url}/api/embed"
        self._sleep = sleep
        self._concurrency_budget = concurrency_budget
        self._metrics = metrics if metrics is not None else TelemetryMetrics()

    async def embed(
        self,
        texts: Sequence[str],
        *,
        query: bool = False,
    ) -> tuple[EmbeddingVector, ...]:
        if not texts:
            return ()
        if any(not isinstance(text, str) or not text for text in texts):
            raise ValueError("texts must contain non-empty strings")
        if len(texts) > MAX_TOTAL_ITEMS or sum(map(len, texts)) > MAX_TOTAL_CHARACTERS:
            raise ValueError("embedding request exceeds the total input limit")
        if any(len(text) > self._profile.max_input_characters for text in texts):
            raise ValueError("input exceeds the embedding profile limit")
        prefix = self._profile.query_prefix if query else self._profile.document_prefix
        if sum(len(prefix) + len(text) for text in texts) > MAX_TOTAL_CHARACTERS:
            raise ValueError("embedding request exceeds the total prefixed input limit")
        started = asyncio.get_running_loop().time()
        try:
            if self._concurrency_budget is None:
                result = await self._embed_unbounded(texts, prefix=prefix)
            else:
                try:
                    async with self._concurrency_budget.acquire():
                        result = await self._embed_unbounded(texts, prefix=prefix)
                except ConcurrencyExceededError as error:
                    raise EmbeddingProviderError("embedding_concurrency_exhausted") from error
        except EmbeddingProviderError:
            self._metrics.record_provider_error(provider=_PROVIDER_NAME)
            raise
        self._metrics.record_provider_duration(
            provider=_PROVIDER_NAME, duration_seconds=asyncio.get_running_loop().time() - started
        )
        return result

    async def _embed_unbounded(
        self, texts: Sequence[str], *, prefix: str
    ) -> tuple[EmbeddingVector, ...]:
        started = asyncio.get_running_loop().time()
        results: list[EmbeddingVector] = []
        for start in range(0, len(texts), self._profile.max_batch_size):
            source_batch = texts[start : start + self._profile.max_batch_size]
            batch = tuple(prefix + text for text in source_batch)
            if any(len(text) > self._profile.max_input_characters for text in batch):
                raise ValueError("prefixed input exceeds the embedding profile limit")
            raw_vectors = await self._request_batch(batch, deadline=started + MAX_TOTAL_SECONDS)
            if asyncio.get_running_loop().time() - started > MAX_TOTAL_SECONDS:
                raise EmbeddingProviderError("embedding operation exceeded its time limit")
            results.extend(self._validate_vectors(raw_vectors, expected_count=len(batch)))
        return tuple(results)

    async def _request_batch(self, texts: tuple[str, ...], *, deadline: float) -> object:
        payload = {"model": self._profile.model_identifier, "input": list(texts)}
        for attempt in range(self._profile.max_retries + 1):
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise EmbeddingProviderError("embedding operation exceeded its time limit")
            request_timeout = min(self._profile.timeout_seconds, remaining)
            try:
                response = await asyncio.wait_for(
                    self._client.post(
                        self._url,
                        json=payload,
                        timeout=request_timeout,
                    ),
                    timeout=request_timeout,
                )
            except (httpx.TimeoutException, httpx.TransportError, TimeoutError) as error:
                if attempt >= self._profile.max_retries:
                    raise EmbeddingProviderError("embedding provider request timed out") from error
                await self._backoff(attempt, deadline)
                continue
            if response.status_code in RETRYABLE_STATUS_CODES:
                if attempt >= self._profile.max_retries:
                    raise EmbeddingProviderError("embedding provider remained unavailable")
                await self._backoff(attempt, deadline)
                continue
            if response.status_code < 200 or response.status_code >= 300:
                raise EmbeddingProviderError("embedding provider rejected the request")
            if len(response.content) > MAX_RESPONSE_BYTES:
                raise EmbeddingProviderError("embedding provider response exceeds the size limit")
            if asyncio.get_running_loop().time() >= deadline:
                raise EmbeddingProviderError("embedding operation exceeded its time limit")
            try:
                body = response.json()
            except (TypeError, ValueError) as error:
                raise EmbeddingProviderError("embedding provider returned invalid JSON") from error
            if not isinstance(body, dict) or not isinstance(body.get("embeddings"), list):
                raise EmbeddingProviderError("embedding provider response has no embeddings")
            return body["embeddings"]
        raise EmbeddingProviderError("embedding provider request failed")

    async def _backoff(self, attempt: int, deadline: float) -> None:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise EmbeddingProviderError("embedding operation exceeded its time limit")
        await self._sleep(min(2**attempt, MAX_BACKOFF_SECONDS, remaining))

    def _validate_vectors(
        self,
        raw_vectors: object,
        *,
        expected_count: int,
    ) -> tuple[EmbeddingVector, ...]:
        if not isinstance(raw_vectors, list):
            raise EmbeddingProviderError("embedding provider returned invalid vectors")
        if len(raw_vectors) != expected_count:
            raise EmbeddingProviderError("embedding response cardinality does not match the batch")
        vectors: list[EmbeddingVector] = []
        for raw_vector in raw_vectors:
            if not isinstance(raw_vector, list) or len(raw_vector) != self._profile.dimensions:
                raise EmbeddingProviderError("embedding dimensions do not match the profile")
            if any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                for value in raw_vector
            ):
                raise EmbeddingProviderError("embedding vector contains a non-number")
            vector = tuple(float(value) for value in raw_vector)
            if any(not math.isfinite(value) for value in vector):
                raise EmbeddingProviderError("embedding vector contains a non-finite value")
            if self._profile.normalization is NormalizationMode.L2:
                magnitude = 0.0
                for value in vector:
                    magnitude = math.hypot(magnitude, value)
                if not math.isfinite(magnitude) or magnitude <= 1e-12:
                    raise EmbeddingProviderError("cannot normalize a zero or invalid embedding")
                vector = tuple(value / magnitude for value in vector)
            vectors.append(vector)
        return tuple(vectors)


__all__ = ["EmbeddingProviderError", "OllamaEmbeddingAdapter"]
