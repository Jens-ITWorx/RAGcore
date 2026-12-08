"""Reusable provider resilience: an observable circuit breaker plus a bounded
concurrency/queue guard.

This is a standalone toolkit, not a refactor of the circuit breaker already
embedded in ``OllamaGenerationAdapter``/``OllamaEmbeddingAdapter``/
``OllamaRerankAdapter`` -- those adapters and their evidence stay unchanged;
future or additional provider adapters can compose :class:`ProviderResilienceGuard`
around a call instead of re-deriving the same state machine.

Two independent failure modes are guarded against:

- **Overload**: only ``max_concurrent`` calls may be in flight at once, and
  at most ``max_queued`` more may be waiting for a slot; anything beyond
  that is rejected immediately with :class:`ProviderOverloadedError` rather
  than queued without bound.
- **Sustained failure**: :class:`CircuitBreaker` opens after
  ``failure_threshold`` consecutive failures and rejects every call with
  :class:`CircuitOpenError` for ``cooldown_seconds`` without even
  attempting one, then allows exactly one half-open trial; that trial's
  outcome decides whether it closes again or reopens for another cooldown.

Every state transition is logged as a stable, structured event -- never a
continuous poll -- so "provider circuit open" (the alert
``docs/09_OPERATIONS/OBSERVABILITY.md`` documents) is a real, observable
signal rather than only an internal in-memory flag. See
``ops/alerts/provider_circuit_open.yaml``, whose ``event`` field is proven
to match the literal string this module logs by
``tests/integration/resilience/test_alert_matches_circuit_event.py``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from enum import StrEnum

logger = logging.getLogger(__name__)

CIRCUIT_OPEN_EVENT = "provider_circuit_open"
CIRCUIT_HALF_OPEN_EVENT = "provider_circuit_half_open"
CIRCUIT_CLOSED_EVENT = "provider_circuit_closed"


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(RuntimeError):
    """Raised without attempting a call while a provider's circuit is open."""

    def __init__(self, provider: str) -> None:
        super().__init__(f"circuit for provider {provider!r} is open")
        self.provider = provider


class ProviderOverloadedError(RuntimeError):
    """Raised when a provider's concurrency budget and queue are both full."""

    def __init__(self, provider: str) -> None:
        super().__init__(f"provider {provider!r} is overloaded")
        self.provider = provider


_TRANSITION_EVENTS: dict[CircuitState, str] = {
    CircuitState.OPEN: CIRCUIT_OPEN_EVENT,
    CircuitState.HALF_OPEN: CIRCUIT_HALF_OPEN_EVENT,
    CircuitState.CLOSED: CIRCUIT_CLOSED_EVENT,
}


class CircuitBreaker:
    """A named, observable consecutive-failure circuit breaker."""

    def __init__(
        self,
        *,
        provider: str,
        failure_threshold: int = 5,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not provider:
            raise ValueError("provider must be a non-empty name")
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1")
        if cooldown_seconds <= 0:
            raise ValueError("cooldown_seconds must be positive")
        self._provider = provider
        self._failure_threshold = failure_threshold
        self._cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._consecutive_failures = 0
        self._open_until: float | None = None
        self._state = CircuitState.CLOSED

    @property
    def state(self) -> CircuitState:
        return self._state

    def check(self) -> None:
        """Raise if calls are currently blocked; half-open after cooldown."""

        if self._state is not CircuitState.OPEN:
            return
        if self._clock() < (self._open_until or 0.0):
            raise CircuitOpenError(self._provider)
        self._transition(CircuitState.HALF_OPEN)

    def record_success(self) -> None:
        self._consecutive_failures = 0
        self._open_until = None
        self._transition(CircuitState.CLOSED)

    def record_failure(self) -> None:
        self._consecutive_failures += 1
        if self._state is CircuitState.HALF_OPEN or (
            self._consecutive_failures >= self._failure_threshold
        ):
            self._open_until = self._clock() + self._cooldown_seconds
            self._transition(CircuitState.OPEN)

    def _transition(self, new_state: CircuitState) -> None:
        if new_state is self._state:
            return
        old_state = self._state
        self._state = new_state
        logger.warning(
            _TRANSITION_EVENTS[new_state],
            extra={
                "provider": self._provider,
                "from_state": old_state.value,
                "to_state": new_state.value,
            },
        )


class ProviderResilienceGuard:
    """Bound concurrency and queueing, and trip a circuit breaker, around a provider."""

    def __init__(
        self,
        *,
        provider: str,
        max_concurrent: int,
        max_queued: int,
        failure_threshold: int = 5,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be at least 1")
        if max_queued < 0:
            raise ValueError("max_queued must not be negative")
        self._provider = provider
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._max_queued = max_queued
        self._waiting = 0
        self.circuit = CircuitBreaker(
            provider=provider,
            failure_threshold=failure_threshold,
            cooldown_seconds=cooldown_seconds,
            clock=clock,
        )

    @property
    def waiting(self) -> int:
        return self._waiting

    @asynccontextmanager
    async def guard(self) -> AsyncIterator[None]:
        """Admit one bounded call; record its outcome against the circuit.

        Raises :class:`CircuitOpenError` immediately (never touching the
        concurrency budget) if the circuit is open, or
        :class:`ProviderOverloadedError` if the concurrency budget and its
        queue are both already full.
        """

        self.circuit.check()
        # Only a call that must actually wait for a free slot counts against
        # the queue bound -- one that the semaphore can admit immediately
        # never queues at all, even when max_queued is 0.
        queued = self._semaphore.locked()
        if queued:
            if self._waiting >= self._max_queued:
                raise ProviderOverloadedError(self._provider)
            self._waiting += 1
        acquired = False
        try:
            await self._semaphore.acquire()
            acquired = True
            if queued:
                self._waiting -= 1
                queued = False
            try:
                yield
            except Exception:
                self.circuit.record_failure()
                raise
            else:
                self.circuit.record_success()
        finally:
            if acquired:
                self._semaphore.release()
            elif queued:
                self._waiting -= 1


__all__ = [
    "CIRCUIT_CLOSED_EVENT",
    "CIRCUIT_HALF_OPEN_EVENT",
    "CIRCUIT_OPEN_EVENT",
    "CircuitBreaker",
    "CircuitOpenError",
    "CircuitState",
    "ProviderOverloadedError",
    "ProviderResilienceGuard",
]
