"""Bounded async Ollama-compatible rerank adapter."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable, Sequence
from typing import Final
from urllib.parse import urlsplit

import httpx

from ragcore.application.limits.concurrency import ConcurrencyBudget
from ragcore.application.limits.models import ConcurrencyExceededError
from ragcore.platform.telemetry import TelemetryMetrics
from ragcore.retrieval.rerank.models import RerankProviderError

from .models import RerankerProfile

_PROVIDER_NAME = "ollama-rerank"
LOCAL_OLLAMA_HOSTS: Final = frozenset({"localhost", "127.0.0.1", "::1", "ollama"})
LOCAL_OLLAMA_PORTS: Final = frozenset({None, 11434})
MAX_BACKOFF_SECONDS: Final = 8.0
MAX_RESPONSE_BYTES: Final = 16 * 1024 * 1024
RETRYABLE_STATUS_CODES: Final = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
Sleep = Callable[[float], Awaitable[None]]


class OllamaRerankAdapter:
    """Score one query against bounded documents with a pinned local model.

    Enforces its own request-shape and profile-bound validation; the caller
    (``RerankService``) owns the overall wall-clock deadline so a hung or
    misbehaving provider can never block the retrieval pipeline.
    """

    def __init__(
        self,
        profile: RerankerProfile,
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
            raise ValueError("rerank client redirects must be disabled")
        self._profile = profile
        self._client = client
        self._url = f"{base_url.rstrip('/')}/api/rerank"
        self._sleep = sleep
        self._concurrency_budget = concurrency_budget
        self._metrics = metrics if metrics is not None else TelemetryMetrics()

    async def score(self, query: str, documents: Sequence[str]) -> tuple[float, ...]:
        if not query:
            raise ValueError("rerank query must not be empty")
        if not documents:
            return ()
        if len(documents) > self._profile.max_candidates:
            raise ValueError("rerank request exceeds the profile candidate limit")
        if any(not isinstance(text, str) or not text for text in documents):
            raise ValueError("documents must contain non-empty strings")
        if any(len(text) > self._profile.max_document_characters for text in documents):
            raise ValueError("a document exceeds the reranker profile limit")
        started = asyncio.get_running_loop().time()
        try:
            if self._concurrency_budget is None:
                raw_results = await self._request(query, tuple(documents))
            else:
                try:
                    async with self._concurrency_budget.acquire():
                        raw_results = await self._request(query, tuple(documents))
                except ConcurrencyExceededError as error:
                    raise RerankProviderError("rerank_concurrency_exhausted") from error
        except RerankProviderError:
            self._metrics.record_provider_error(provider=_PROVIDER_NAME)
            raise
        self._metrics.record_provider_duration(
            provider=_PROVIDER_NAME, duration_seconds=asyncio.get_running_loop().time() - started
        )
        return self._validate_scores(raw_results, expected_count=len(documents))

    async def _request(self, query: str, documents: tuple[str, ...]) -> object:
        payload = {
            "model": self._profile.model_identifier,
            "query": query,
            "documents": list(documents),
        }
        for attempt in range(self._profile.max_retries + 1):
            try:
                response = await self._client.post(
                    self._url, json=payload, timeout=self._profile.timeout_seconds
                )
            except (httpx.TimeoutException, httpx.TransportError, TimeoutError) as error:
                if attempt >= self._profile.max_retries:
                    raise RerankProviderError("rerank_timeout") from error
                await self._backoff(attempt)
                continue
            if response.status_code in RETRYABLE_STATUS_CODES:
                if attempt >= self._profile.max_retries:
                    raise RerankProviderError("rerank_unavailable")
                await self._backoff(attempt)
                continue
            if response.status_code < 200 or response.status_code >= 300:
                raise RerankProviderError("rerank_rejected")
            if len(response.content) > MAX_RESPONSE_BYTES:
                raise RerankProviderError("rerank_response_too_large")
            try:
                body = response.json()
            except (TypeError, ValueError) as error:
                raise RerankProviderError("rerank_invalid_json") from error
            if not isinstance(body, dict) or not isinstance(body.get("results"), list):
                raise RerankProviderError("rerank_response_shape_invalid")
            return body["results"]
        raise RerankProviderError("rerank_failed")

    async def _backoff(self, attempt: int) -> None:
        await self._sleep(min(2**attempt, MAX_BACKOFF_SECONDS))

    def _validate_scores(self, raw_results: object, *, expected_count: int) -> tuple[float, ...]:
        if not isinstance(raw_results, list) or len(raw_results) != expected_count:
            raise RerankProviderError("rerank_cardinality_mismatch")
        by_index: dict[int, float] = {}
        for entry in raw_results:
            if not isinstance(entry, dict):
                raise RerankProviderError("rerank_result_shape_invalid")
            index = entry.get("index")
            relevance = entry.get("relevance_score")
            if type(index) is not int or not 0 <= index < expected_count:
                raise RerankProviderError("rerank_result_index_invalid")
            if index in by_index:
                raise RerankProviderError("rerank_result_duplicate_index")
            if isinstance(relevance, bool) or not isinstance(relevance, (int, float)):
                raise RerankProviderError("rerank_result_score_invalid")
            score = float(relevance)
            if not math.isfinite(score):
                raise RerankProviderError("rerank_result_score_invalid")
            by_index[index] = score
        if len(by_index) != expected_count:
            raise RerankProviderError("rerank_cardinality_mismatch")
        return tuple(by_index[index] for index in range(expected_count))


__all__ = ["OllamaRerankAdapter"]
