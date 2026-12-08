"""Bounded async Ollama-compatible generation adapter with streaming and a breaker.

Mirrors ``OllamaEmbeddingAdapter``/``OllamaRerankAdapter``'s local-only base-URL
validation, bounded retries and sanitized provider errors exactly. Two
differences generation itself demands: (1) a streaming response must assemble
into the *same* ``GenerationResult`` shape a non-streaming call returns --
``generate()`` is implemented in terms of ``generate_stream()`` so that is true
by construction, not just convention; (2) once any bytes of a stream have been
received, a later failure is never silently retried (the caller may already
have shown partial output to a user) -- only the connection/first-byte phase
retries, matching how a partial answer must never quietly restart from empty.

Prompts and generated text are never written to any log call in this module --
only stable, content-free error codes and byte/duration counts are, matching
the "prompts/responses not logged by default" requirement directly rather
than relying solely on ``platform.logging``'s keyword-based redaction.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Final
from urllib.parse import urlsplit

import httpx

from ragcore.application.limits.concurrency import ConcurrencyBudget
from ragcore.application.limits.models import ConcurrencyExceededError
from ragcore.domain.models import GenerationProfile
from ragcore.platform.telemetry import TelemetryMetrics

_PROVIDER_NAME = "ollama-generation"
MAX_PROMPT_CHARACTERS: Final = 200_000
MAX_RESPONSE_LINE_BYTES: Final = 1024 * 1024
LOCAL_OLLAMA_HOSTS: Final = frozenset({"localhost", "127.0.0.1", "::1", "ollama"})
LOCAL_OLLAMA_PORTS: Final = frozenset({None, 11434})
MAX_BACKOFF_SECONDS: Final = 8.0
RETRYABLE_STATUS_CODES: Final = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
CIRCUIT_FAILURE_THRESHOLD: Final = 5
CIRCUIT_COOLDOWN_SECONDS: Final = 30.0

Sleep = Callable[[float], Awaitable[None]]
Clock = Callable[[], float]


class GenerationProviderError(RuntimeError):
    """Expected generation-provider failure that is safe to expose as a typed code."""

    def __init__(self, code: str) -> None:
        if not code or not code.replace("_", "").isalnum() or len(code) > 64:
            raise ValueError("generation provider error code must be a short safe identifier")
        self.code = code
        super().__init__(code)


class CircuitOpenError(GenerationProviderError):
    """Raised without attempting a call while the breaker is open."""

    def __init__(self) -> None:
        super().__init__("circuit_open")


@dataclass(frozen=True, slots=True)
class GenerationChunk:
    """One piece of a streamed generation."""

    text: str
    done: bool

    def __post_init__(self) -> None:
        if len(self.text) > MAX_RESPONSE_LINE_BYTES:
            raise GenerationProviderError("generation_response_invalid")


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """The final, assembled result -- the same shape whether streamed or not."""

    text: str
    done: bool = True


class OllamaGenerationAdapter:
    """Generate with one immutable profile; bounded, cancellable, breaker-aware."""

    def __init__(
        self,
        profile: GenerationProfile,
        client: httpx.AsyncClient,
        *,
        base_url: str,
        sleep: Sleep = asyncio.sleep,
        clock: Clock = time.monotonic,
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
            raise ValueError("generation client redirects must be disabled")
        self._profile = profile
        self._client = client
        self._url = f"{base_url.rstrip('/')}/api/generate"
        self._sleep = sleep
        self._clock = clock
        self._concurrency_budget = concurrency_budget
        self._metrics = metrics if metrics is not None else TelemetryMetrics()
        self._consecutive_failures = 0
        self._circuit_open_until: float | None = None

    async def generate(self, prompt: str) -> GenerationResult:
        """Bounded, non-streaming generation: consumes the stream to completion."""

        chunks = [chunk async for chunk in self.generate_stream(prompt)]
        return assemble(chunks)

    async def generate_stream(self, prompt: str) -> AsyncIterator[GenerationChunk]:
        """Bounded streaming generation.

        Cancelling the consumer (breaking out of the ``async for`` loop, or
        cancelling the enclosing task) closes the underlying HTTP stream:
        the ``finally`` block below runs as part of closing this async
        generator, which closes the response and its connection.
        """

        if not prompt:
            raise ValueError("generation prompt must not be empty")
        if len(prompt) > MAX_PROMPT_CHARACTERS:
            raise ValueError("generation prompt exceeds the bounded character limit")
        self._check_circuit()

        started = self._clock()
        try:
            if self._concurrency_budget is None:
                async for chunk in self._generate_stream_unbounded(prompt):
                    yield chunk
            else:
                try:
                    async with self._concurrency_budget.acquire():
                        async for chunk in self._generate_stream_unbounded(prompt):
                            yield chunk
                except ConcurrencyExceededError as error:
                    raise GenerationProviderError("generation_concurrency_exhausted") from error
        except GenerationProviderError:
            self._metrics.record_provider_error(provider=_PROVIDER_NAME)
            raise
        self._metrics.record_provider_duration(
            provider=_PROVIDER_NAME, duration_seconds=self._clock() - started
        )

    async def _generate_stream_unbounded(self, prompt: str) -> AsyncIterator[GenerationChunk]:
        payload = {
            "model": self._profile.model_identifier,
            "prompt": prompt,
            "stream": True,
            "options": {
                "temperature": self._profile.temperature,
                "num_predict": self._profile.max_output_tokens,
                "num_ctx": self._profile.context_limit,
            },
        }
        deadline = self._clock() + self._profile.timeout_seconds
        response = await self._open_stream(payload, deadline)
        received_any = False
        try:
            async for line in response.aiter_lines():
                if not line.strip():
                    continue
                remaining = deadline - self._clock()
                if remaining <= 0:
                    self._record_failure()
                    raise GenerationProviderError("generation_timeout")
                try:
                    chunk = _parse_line(line)
                except (TypeError, ValueError) as error:
                    self._record_failure()
                    raise GenerationProviderError("generation_response_invalid") from error
                received_any = True
                yield chunk
                if chunk.done:
                    self._record_success()
                    return
            # The upstream closed the stream without a final done=true line.
            self._record_failure()
            raise GenerationProviderError("generation_response_invalid")
        except GenerationProviderError:
            raise
        except httpx.TimeoutException as error:
            self._record_failure()
            raise GenerationProviderError("generation_timeout") from error
        except (httpx.RequestError, TimeoutError) as error:
            self._record_failure()
            code = "generation_timeout" if not received_any else "generation_interrupted"
            raise GenerationProviderError(code) from error
        finally:
            await response.aclose()

    async def _open_stream(self, payload: dict[str, object], deadline: float) -> httpx.Response:
        """Retry only the connection/first-response phase; never mid-stream."""

        for attempt in range(self._profile.max_retries + 1):
            remaining = deadline - self._clock()
            if remaining <= 0:
                self._record_failure()
                raise GenerationProviderError("generation_timeout")
            request = self._client.build_request(
                "POST", self._url, json=payload, timeout=remaining
            )
            try:
                response = await asyncio.wait_for(
                    self._client.send(request, stream=True), timeout=remaining
                )
            except (httpx.TimeoutException, httpx.TransportError, TimeoutError) as error:
                if attempt >= self._profile.max_retries:
                    self._record_failure()
                    raise GenerationProviderError("generation_timeout") from error
                await self._backoff(attempt, deadline)
                continue
            if response.status_code in RETRYABLE_STATUS_CODES:
                await response.aclose()
                if attempt >= self._profile.max_retries:
                    self._record_failure()
                    raise GenerationProviderError("generation_unavailable")
                await self._backoff(attempt, deadline)
                continue
            if response.status_code < 200 or response.status_code >= 300:
                await response.aclose()
                self._record_failure()
                raise GenerationProviderError("generation_rejected")
            return response
        self._record_failure()
        raise GenerationProviderError("generation_unavailable")

    async def _backoff(self, attempt: int, deadline: float) -> None:
        remaining = deadline - self._clock()
        if remaining <= 0:
            raise GenerationProviderError("generation_timeout")
        await self._sleep(min(2**attempt, MAX_BACKOFF_SECONDS, remaining))

    def _check_circuit(self) -> None:
        if self._circuit_open_until is None:
            return
        if self._clock() < self._circuit_open_until:
            raise CircuitOpenError()
        # Cooldown elapsed: half-open -- allow exactly one attempt through.
        self._circuit_open_until = None

    def _record_success(self) -> None:
        self._consecutive_failures = 0
        self._circuit_open_until = None

    def _record_failure(self) -> None:
        self._consecutive_failures += 1
        if self._consecutive_failures >= CIRCUIT_FAILURE_THRESHOLD:
            self._circuit_open_until = self._clock() + CIRCUIT_COOLDOWN_SECONDS


def assemble(chunks: Sequence[GenerationChunk]) -> GenerationResult:
    """Fold a sequence of streamed chunks into the same shape ``generate()`` returns."""

    return GenerationResult(text="".join(chunk.text for chunk in chunks))


def _parse_line(line: str) -> GenerationChunk:
    if len(line.encode("utf-8")) > MAX_RESPONSE_LINE_BYTES:
        raise ValueError("generation response line exceeds the bounded size")
    body = json.loads(line)
    if not isinstance(body, dict):
        raise ValueError("generation response line is not a JSON object")
    text = body.get("response", "")
    done = body.get("done", False)
    if not isinstance(text, str) or not isinstance(done, bool):
        raise ValueError("generation response line has an invalid shape")
    return GenerationChunk(text=text, done=done)


__all__ = [
    "CIRCUIT_COOLDOWN_SECONDS",
    "CIRCUIT_FAILURE_THRESHOLD",
    "MAX_PROMPT_CHARACTERS",
    "CircuitOpenError",
    "GenerationChunk",
    "GenerationProviderError",
    "GenerationResult",
    "OllamaGenerationAdapter",
    "assemble",
]
