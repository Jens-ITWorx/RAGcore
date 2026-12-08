"""Bounded, capability-first ModelForge reranking adapter."""

from __future__ import annotations

import asyncio
import ipaddress
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit
from uuid import uuid4

import httpx

from ragcore.infrastructure.models.modelforge import _read_credential
from ragcore.retrieval.rerank.models import RerankProviderError

MAX_RERANK_DOCUMENTS: Final = 40
MAX_DOCUMENT_CHARACTERS: Final = 16_384
MAX_REQUEST_CHARACTERS: Final = 262_144
MAX_RESPONSE_BYTES: Final = 1_048_576
_LOCAL_HOSTS: Final = frozenset({"localhost", "modelforge", "host.docker.internal"})


@dataclass(frozen=True, slots=True)
class RerankDocument:
    id: str
    text: str


@dataclass(frozen=True, slots=True)
class RerankResult:
    id: str
    score: float
    rank: int


@dataclass(frozen=True, slots=True)
class RerankCallEvidence:
    gateway_round_trip_ms: float
    request_id: str


class ModelForgeRerankingAdapter:
    """Invoke only ``rag.reranking@1`` and validate its ranked-ID response."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        base_url: str,
        credential_file: Path,
        timeout_seconds: float = 30.0,
    ) -> None:
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or parsed.hostname is None:
            raise ValueError("base_url must be a credential-free HTTP(S) URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("base_url must not contain credentials, query or fragment")
        if parsed.path not in {"", "/"}:
            raise ValueError("base_url must target the ModelForge origin")
        if not _is_local_host(parsed.hostname):
            raise ValueError("base_url must target an explicitly local/private ModelForge host")
        if getattr(client, "follow_redirects", False):
            raise ValueError("ModelForge redirects must be disabled")
        if credential_file.name in {"", ".", ".."}:
            raise ValueError("credential_file must name a file")
        if not math.isfinite(timeout_seconds) or not 0.1 <= timeout_seconds <= 300:
            raise ValueError("timeout_seconds is outside the bounded range")
        self._client = client
        self._url = f"{base_url.rstrip('/')}/api/v1/capabilities/rag.reranking@1/invoke"
        self._credential_file = credential_file
        self._timeout_seconds = timeout_seconds

    async def rerank(
        self,
        query: str,
        documents: Sequence[RerankDocument],
        *,
        top_n: int = 10,
    ) -> tuple[tuple[RerankResult, ...], RerankCallEvidence]:
        items = tuple(documents)
        if not query.strip() or len(query) > 4_000:
            raise ValueError("rerank query must be bounded and non-empty")
        if not 1 <= len(items) <= MAX_RERANK_DOCUMENTS:
            raise ValueError("rerank document count is outside the bounded range")
        if not 1 <= top_n <= min(10, len(items)):
            raise ValueError("top_n is outside the bounded range")
        if len({item.id for item in items}) != len(items):
            raise ValueError("rerank document ids must be unique")
        if any(
            not item.id
            or len(item.id) > 255
            or not item.text.strip()
            or len(item.text) > MAX_DOCUMENT_CHARACTERS
            for item in items
        ):
            raise ValueError("rerank documents must contain bounded ids and text")
        if len(query) + sum(len(item.text) for item in items) > MAX_REQUEST_CHARACTERS:
            raise ValueError("rerank request exceeds the total character limit")

        credential = await asyncio.to_thread(_read_credential, self._credential_file)
        started = asyncio.get_running_loop().time()
        try:
            response = await asyncio.wait_for(
                self._client.post(
                    self._url,
                    json={
                        "query": query,
                        "documents": [{"id": item.id, "text": item.text} for item in items],
                        "top_n": top_n,
                    },
                    headers={
                        "Authorization": f"Bearer {credential}",
                        "X-Correlation-ID": f"ragcore-rerank-{uuid4()}",
                    },
                    timeout=self._timeout_seconds,
                ),
                timeout=self._timeout_seconds,
            )
        except (httpx.TimeoutException, httpx.TransportError, TimeoutError) as error:
            raise RerankProviderError("modelforge_rerank_timeout") from error
        elapsed_ms = (asyncio.get_running_loop().time() - started) * 1000
        if response.status_code in {401, 403}:
            raise RerankProviderError("modelforge_rerank_scope_rejected")
        if not 200 <= response.status_code < 300:
            raise RerankProviderError("modelforge_rerank_rejected")
        if len(response.content) > MAX_RESPONSE_BYTES:
            raise RerankProviderError("modelforge_rerank_response_too_large")
        try:
            body = response.json()
        except (TypeError, ValueError) as error:
            raise RerankProviderError("modelforge_rerank_invalid_json") from error
        return self._validate_response(body, items, top_n), RerankCallEvidence(
            gateway_round_trip_ms=elapsed_ms,
            request_id=str(body.get("request_id", "")) if isinstance(body, dict) else "",
        )

    @staticmethod
    def _validate_response(
        body: object, documents: tuple[RerankDocument, ...], top_n: int
    ) -> tuple[RerankResult, ...]:
        if not isinstance(body, dict) or body.get("capability") != "rag.reranking@1":
            raise RerankProviderError("modelforge_rerank_response_shape_invalid")
        raw = body.get("results")
        if not isinstance(raw, list) or len(raw) != top_n:
            raise RerankProviderError("modelforge_rerank_cardinality_mismatch")
        allowed = {item.id for item in documents}
        output: list[RerankResult] = []
        for expected_rank, item in enumerate(raw, 1):
            if not isinstance(item, dict):
                raise RerankProviderError("modelforge_rerank_result_invalid")
            identifier = item.get("id")
            score = item.get("score")
            rank = item.get("rank")
            if (
                not isinstance(identifier, str)
                or identifier not in allowed
                or identifier in {result.id for result in output}
                or isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(float(score))
                or rank != expected_rank
            ):
                raise RerankProviderError("modelforge_rerank_result_invalid")
            output.append(RerankResult(identifier, float(score), expected_rank))
        return tuple(output)


def _is_local_host(hostname: str) -> bool:
    normalized = hostname.lower().rstrip(".")
    if normalized in _LOCAL_HOSTS or normalized.endswith(".local"):
        return True
    try:
        address = ipaddress.ip_address(normalized)
    except ValueError:
        return False
    return address.is_private or address.is_loopback or address.is_link_local


__all__ = [
    "MAX_RERANK_DOCUMENTS",
    "ModelForgeRerankingAdapter",
    "RerankCallEvidence",
    "RerankDocument",
    "RerankResult",
]
