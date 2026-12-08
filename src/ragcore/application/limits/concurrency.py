"""Bounded concurrency for uploads and model calls: overload is bounded, not queued forever.

A standalone primitive for this task -- not a reuse of M5-07's
``ProviderResilienceGuard`` (that class also carries a circuit breaker,
a different concern; reusing or refactoring it here would be an
architecture change beyond this task's own scope). The bounding logic
itself is intentionally the same shape: a call the semaphore can serve
immediately is never queued, even when ``max_queued`` is 0, and once both
the concurrency budget and its queue are full, further calls are rejected
immediately with :class:`ConcurrencyExceededError` rather than piling up
without bound.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from ragcore.application.limits.models import ConcurrencyExceededError


class ConcurrencyBudget:
    """Bound how many calls named ``name`` may run at once, plus a wait queue."""

    def __init__(self, *, name: str, max_concurrent: int, max_queued: int) -> None:
        if not name:
            raise ValueError("name must not be empty")
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be at least 1")
        if max_queued < 0:
            raise ValueError("max_queued must not be negative")
        self._name = name
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._max_queued = max_queued
        self._waiting = 0

    @property
    def waiting(self) -> int:
        return self._waiting

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[None]:
        """Admit one bounded call; raise if the budget and its queue are both full."""

        queued = self._semaphore.locked()
        if queued:
            if self._waiting >= self._max_queued:
                raise ConcurrencyExceededError(name=self._name)
            self._waiting += 1
        acquired = False
        try:
            await self._semaphore.acquire()
            acquired = True
            if queued:
                self._waiting -= 1
                queued = False
            yield
        finally:
            if acquired:
                self._semaphore.release()
            elif queued:
                self._waiting -= 1


__all__ = ["ConcurrencyBudget"]
