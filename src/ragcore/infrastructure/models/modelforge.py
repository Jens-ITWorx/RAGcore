"""Capability-first, fail-closed ModelForge embedding adapter."""

from __future__ import annotations

import asyncio
import ipaddress
import math
import os
import re
import stat
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import httpx

from ragcore.application.limits.concurrency import ConcurrencyBudget
from ragcore.application.limits.models import ConcurrencyExceededError
from ragcore.domain.models import EmbeddingProfile, EmbeddingProvider, NormalizationMode
from ragcore.platform.telemetry import TelemetryMetrics

from .ollama import EmbeddingProviderError, EmbeddingVector

MAX_TOTAL_ITEMS: Final = 4_096
MODELFORGE_EMBEDDING_V1_MAX_BATCH: Final = 8
MAX_TOTAL_CHARACTERS: Final = 4_000_000
MAX_TOTAL_SECONDS: Final = 300.0
MAX_RESPONSE_BYTES: Final = 64 * 1024 * 1024
MAX_BACKOFF_SECONDS: Final = 8.0
RETRYABLE_STATUS_CODES: Final = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
NORMALIZATION_TOLERANCE: Final = 0.02
_LOCAL_HOSTS: Final = frozenset({"localhost", "modelforge", "host.docker.internal"})
_ROUTE_KEY: Final = re.compile(r"^[a-z][a-z0-9-]{2,127}$")
Sleep = Callable[[float], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class EmbeddingCallEvidence:
    preparation_ms: float
    gateway_round_trip_ms: float
    response_validation_ms: float
    total_ms: float
    gateway_request_ids: tuple[UUID, ...] = ()


class ModelForgeEmbeddingAdapter:
    """Invoke one versioned capability and verify its semantic vector identity."""

    def __init__(
        self,
        profile: EmbeddingProfile,
        client: httpx.AsyncClient,
        *,
        base_url: str,
        credential_file: Path,
        capability: str = "rag.embedding@1",
        experiment_route: str | None = None,
        sleep: Sleep = asyncio.sleep,
        concurrency_budget: ConcurrencyBudget | None = None,
        metrics: TelemetryMetrics | None = None,
    ) -> None:
        if profile.provider is not EmbeddingProvider.MODELFORGE:
            raise ValueError("ModelForge adapter requires a ModelForge profile")
        if profile.model_identifier != capability:
            raise ValueError(
                "ModelForge profile capability does not match the configured capability"
            )
        if profile.embedding_space_id is None:
            raise ValueError("ModelForge profile has no embedding-space identity")
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or parsed.hostname is None:
            raise ValueError("base_url must be a credential-free HTTP(S) URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("base_url must not contain credentials, query or fragment")
        if parsed.path not in {"", "/"}:
            raise ValueError("base_url must target the ModelForge origin")
        if not _is_local_host(parsed.hostname):
            raise ValueError("base_url must target an explicitly local/private ModelForge host")
        if capability != "rag.embedding@1":
            raise ValueError("unsupported embedding capability")
        if getattr(client, "follow_redirects", False):
            raise ValueError("ModelForge redirects must be disabled")
        if credential_file.name in {"", ".", ".."}:
            raise ValueError("credential_file must name a file")
        self._profile = profile
        self._client = client
        self._capability = capability
        if experiment_route is not None and not _ROUTE_KEY.fullmatch(experiment_route):
            raise ValueError("experiment_route must be an opaque safe identifier")
        self._url = (
            f"{base_url.rstrip('/')}/api/v1/capability-experiments/{experiment_route}/invoke"
            if experiment_route
            else f"{base_url.rstrip('/')}/api/v1/capabilities/{capability}/invoke"
        )
        self._credential_file = credential_file
        self._sleep = sleep
        self._concurrency_budget = concurrency_budget
        self._metrics = metrics if metrics is not None else TelemetryMetrics()

    async def embed(
        self, texts: Sequence[str], *, query: bool = False
    ) -> tuple[EmbeddingVector, ...]:
        result, _evidence = await self.embed_with_evidence(texts, query=query)
        return result

    async def embed_with_evidence(
        self, texts: Sequence[str], *, query: bool = False
    ) -> tuple[tuple[EmbeddingVector, ...], EmbeddingCallEvidence]:
        started = asyncio.get_running_loop().time()
        if not texts:
            return (), EmbeddingCallEvidence(0.0, 0.0, 0.0, 0.0)
        if any(not isinstance(text, str) or not text for text in texts):
            raise ValueError("texts must contain non-empty strings")
        if len(texts) > MAX_TOTAL_ITEMS or sum(map(len, texts)) > MAX_TOTAL_CHARACTERS:
            raise ValueError("embedding request exceeds the total input limit")
        if any(len(text) > self._profile.max_input_characters for text in texts):
            raise ValueError("input exceeds the embedding profile limit")
        # Prompting is a ModelForge runtime/profile concern. RAGcore sends only the
        # capability input and never learns the concrete model's prompt syntax.
        try:
            if self._concurrency_budget is None:
                result, evidence = await self._embed_batches(texts, query=query)
            else:
                try:
                    async with self._concurrency_budget.acquire():
                        result, evidence = await self._embed_batches(texts, query=query)
                except ConcurrencyExceededError as error:
                    raise EmbeddingProviderError("embedding_concurrency_exhausted") from error
        except EmbeddingProviderError:
            self._metrics.record_provider_error(provider="modelforge-embedding")
            raise
        self._metrics.record_provider_duration(
            provider="modelforge-embedding",
            duration_seconds=asyncio.get_running_loop().time() - started,
        )
        total_ms = (asyncio.get_running_loop().time() - started) * 1000
        return result, EmbeddingCallEvidence(
            preparation_ms=evidence.preparation_ms,
            gateway_round_trip_ms=evidence.gateway_round_trip_ms,
            response_validation_ms=evidence.response_validation_ms,
            total_ms=total_ms,
            gateway_request_ids=evidence.gateway_request_ids,
        )

    async def _embed_batches(
        self, texts: Sequence[str], *, query: bool
    ) -> tuple[tuple[EmbeddingVector, ...], EmbeddingCallEvidence]:
        started = asyncio.get_running_loop().time()
        output: list[EmbeddingVector] = []
        gateway_request_ids: list[UUID] = []
        preparation_ms = 0.0
        gateway_round_trip_ms = 0.0
        response_validation_ms = 0.0
        # A stored profile may predate the gateway's versioned batch limit.
        batch_size = min(self._profile.max_batch_size, MODELFORGE_EMBEDDING_V1_MAX_BATCH)
        for offset in range(0, len(texts), batch_size):
            batch = tuple(texts[offset : offset + batch_size])
            body, prepared, round_trip = await self._request_batch(
                batch,
                input_type="query" if query else "document",
                deadline=started + MAX_TOTAL_SECONDS,
            )
            preparation_ms += prepared
            gateway_round_trip_ms += round_trip
            validation_started = asyncio.get_running_loop().time()
            output.extend(self._validate_response(body, len(batch)))
            request_id = _gateway_request_identity(body)
            if request_id in gateway_request_ids:
                raise EmbeddingProviderError("ModelForge repeated a gateway request identity")
            gateway_request_ids.append(request_id)
            response_validation_ms += (
                asyncio.get_running_loop().time() - validation_started
            ) * 1000
        total_ms = (asyncio.get_running_loop().time() - started) * 1000
        return tuple(output), EmbeddingCallEvidence(
            preparation_ms=preparation_ms,
            gateway_round_trip_ms=gateway_round_trip_ms,
            response_validation_ms=response_validation_ms,
            total_ms=total_ms,
            gateway_request_ids=tuple(gateway_request_ids),
        )

    async def _request_batch(
        self, texts: tuple[str, ...], *, input_type: str, deadline: float
    ) -> tuple[object, float, float]:
        preparation_ms = 0.0
        round_trip_ms = 0.0
        for attempt in range(self._profile.max_retries + 1):
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise EmbeddingProviderError("embedding operation exceeded its time limit")
            timeout = min(self._profile.timeout_seconds, remaining)
            try:
                preparation_started = asyncio.get_running_loop().time()
                credential = await asyncio.to_thread(_read_credential, self._credential_file)
                preparation_ms += (asyncio.get_running_loop().time() - preparation_started) * 1000
                round_trip_started = asyncio.get_running_loop().time()
                response = await asyncio.wait_for(
                    self._client.post(
                        self._url,
                        json={"input": list(texts), "input_type": input_type},
                        headers={
                            "Authorization": f"Bearer {credential}",
                            "X-Correlation-ID": f"ragcore-{uuid4()}",
                        },
                        timeout=timeout,
                    ),
                    timeout=timeout,
                )
                round_trip_ms += (asyncio.get_running_loop().time() - round_trip_started) * 1000
            except (httpx.TimeoutException, httpx.TransportError, TimeoutError) as error:
                round_trip_ms += max(
                    0.0, (asyncio.get_running_loop().time() - round_trip_started) * 1000
                )
                if attempt >= self._profile.max_retries:
                    raise EmbeddingProviderError("ModelForge request timed out") from error
                await self._backoff(attempt, deadline)
                continue
            if response.status_code in RETRYABLE_STATUS_CODES:
                if attempt >= self._profile.max_retries:
                    raise EmbeddingProviderError("ModelForge remained unavailable")
                await self._backoff(attempt, deadline)
                continue
            if response.status_code in {401, 403}:
                raise EmbeddingProviderError("ModelForge credential or capability scope rejected")
            if not 200 <= response.status_code < 300:
                raise EmbeddingProviderError("ModelForge rejected the embedding request")
            if len(response.content) > MAX_RESPONSE_BYTES:
                raise EmbeddingProviderError("ModelForge response exceeds the size limit")
            try:
                return response.json(), preparation_ms, round_trip_ms
            except (TypeError, ValueError) as error:
                raise EmbeddingProviderError("ModelForge returned invalid JSON") from error
        raise EmbeddingProviderError("ModelForge request failed")

    async def _backoff(self, attempt: int, deadline: float) -> None:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise EmbeddingProviderError("embedding operation exceeded its time limit")
        await self._sleep(min(2**attempt, MAX_BACKOFF_SECONDS, remaining))

    def _validate_response(self, body: object, expected_count: int) -> tuple[EmbeddingVector, ...]:
        if not isinstance(body, dict):
            raise EmbeddingProviderError("ModelForge response has invalid structure")
        if body.get("capability") != self._capability:
            raise EmbeddingProviderError("ModelForge response capability mismatch")
        try:
            space_id = UUID(str(body.get("embedding_space_id")))
        except (TypeError, ValueError) as error:
            raise EmbeddingProviderError(
                "ModelForge response has no embedding-space identity"
            ) from error
        if space_id != self._profile.embedding_space_id:
            raise EmbeddingProviderError("ModelForge embedding-space mismatch")
        if body.get("dimension") != self._profile.dimensions or body.get("normalized") is not True:
            raise EmbeddingProviderError("ModelForge embedding contract mismatch")
        raw = body.get("data")
        if not isinstance(raw, list) or len(raw) != expected_count:
            raise EmbeddingProviderError("ModelForge response cardinality mismatch")
        output: list[EmbeddingVector] = []
        for item in raw:
            if not isinstance(item, list) or len(item) != self._profile.dimensions:
                raise EmbeddingProviderError("ModelForge vector dimensions mismatch")
            if any(
                isinstance(value, bool) or not isinstance(value, (int, float)) for value in item
            ):
                raise EmbeddingProviderError("ModelForge vector contains a non-number")
            vector = tuple(float(value) for value in item)
            if any(not math.isfinite(value) for value in vector):
                raise EmbeddingProviderError("ModelForge vector contains a non-finite value")
            if self._profile.normalization is NormalizationMode.L2:
                norm = math.sqrt(sum(value * value for value in vector))
                # Match the M5 worker contract for normalized bfloat16 inference
                # converted to float32 at the serving boundary.
                if (
                    not math.isfinite(norm)
                    or norm <= 1e-12
                    or abs(norm - 1.0) > NORMALIZATION_TOLERANCE
                ):
                    raise EmbeddingProviderError("ModelForge vector is not normalized")
            output.append(vector)
        return tuple(output)


def _gateway_request_identity(body: object) -> UUID:
    identifier = body.get("request_id") if isinstance(body, dict) else None
    if not isinstance(identifier, str):
        raise EmbeddingProviderError("ModelForge has no valid gateway request identity")
    try:
        value = UUID(identifier)
    except ValueError as error:
        raise EmbeddingProviderError("ModelForge has no valid gateway request identity") from error
    if value.int == 0:
        raise EmbeddingProviderError("ModelForge has no valid gateway request identity")
    return value


def _is_local_host(hostname: str) -> bool:
    normalized = hostname.lower().rstrip(".")
    if normalized in _LOCAL_HOSTS or normalized.endswith(".local"):
        return True
    try:
        address = ipaddress.ip_address(normalized)
    except ValueError:
        return False
    return address.is_private or address.is_loopback or address.is_link_local


def _read_credential(path: Path) -> str:
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        raise EmbeddingProviderError("ModelForge credential file is unavailable")
    if os.name != "nt":
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & (stat.S_IRWXG | stat.S_IRWXO):
            raise EmbeddingProviderError("ModelForge credential file permissions are too broad")
    try:
        value = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as error:
        raise EmbeddingProviderError("ModelForge credential file could not be read") from error
    if not value.startswith("mf_") or len(value) < 32 or any(char.isspace() for char in value):
        raise EmbeddingProviderError("ModelForge credential file is invalid")
    return value


__all__ = ["EmbeddingCallEvidence", "ModelForgeEmbeddingAdapter"]
