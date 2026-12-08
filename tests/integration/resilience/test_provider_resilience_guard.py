"""ProviderResilienceGuard: bounded overload, and circuit integration."""

from __future__ import annotations

import asyncio

import pytest

from ragcore.infrastructure.models.resilience import (
    CircuitOpenError,
    CircuitState,
    ProviderOverloadedError,
    ProviderResilienceGuard,
)


async def test_provider_overload_is_bounded_not_queued_without_limit() -> None:
    guard = ProviderResilienceGuard(provider="test-provider", max_concurrent=1, max_queued=1)
    release = asyncio.Event()

    async def occupy() -> None:
        async with guard.guard():
            await release.wait()

    first = asyncio.create_task(occupy())
    await asyncio.sleep(0)  # let `first` acquire the single concurrency slot

    second = asyncio.create_task(occupy())
    await asyncio.sleep(0)  # `second` should be admitted into the one queue slot
    assert guard.waiting == 1

    # A third call arrives while the budget and its queue are both full.
    with pytest.raises(ProviderOverloadedError):
        async with guard.guard():
            pass  # pragma: no cover -- must never be entered

    release.set()
    await first
    await second


async def test_guard_records_success_and_failure_against_the_circuit() -> None:
    guard = ProviderResilienceGuard(
        provider="test-provider", max_concurrent=2, max_queued=2, failure_threshold=2
    )

    async with guard.guard():
        pass
    assert guard.circuit.state is CircuitState.CLOSED

    with pytest.raises(RuntimeError, match="boom"):
        async with guard.guard():
            raise RuntimeError("boom")
    assert guard.circuit.state is CircuitState.CLOSED  # one failure, below threshold

    with pytest.raises(RuntimeError, match="boom"):
        async with guard.guard():
            raise RuntimeError("boom")
    assert guard.circuit.state is CircuitState.OPEN  # threshold reached


async def test_open_circuit_rejects_before_touching_the_concurrency_budget() -> None:
    guard = ProviderResilienceGuard(
        provider="test-provider", max_concurrent=1, max_queued=0, failure_threshold=1
    )
    with pytest.raises(RuntimeError, match="boom"):
        async with guard.guard():
            raise RuntimeError("boom")
    assert guard.circuit.state is CircuitState.OPEN

    with pytest.raises(CircuitOpenError):
        async with guard.guard():
            pass  # pragma: no cover -- must never be entered
    assert guard.waiting == 0


async def test_cancellation_while_waiting_releases_the_queue_slot() -> None:
    guard = ProviderResilienceGuard(provider="test-provider", max_concurrent=1, max_queued=1)
    release = asyncio.Event()

    async def occupy() -> None:
        async with guard.guard():
            await release.wait()

    holder = asyncio.create_task(occupy())
    await asyncio.sleep(0)

    async def waiter() -> None:
        async with guard.guard():
            pass  # pragma: no cover -- cancelled before ever acquiring

    waiting_task = asyncio.create_task(waiter())
    await asyncio.sleep(0)
    assert guard.waiting == 1

    waiting_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting_task
    assert guard.waiting == 0

    release.set()
    await holder


def test_invalid_construction_arguments_are_rejected() -> None:
    with pytest.raises(ValueError, match="max_concurrent"):
        ProviderResilienceGuard(provider="p", max_concurrent=0, max_queued=1)
    with pytest.raises(ValueError, match="max_queued"):
        ProviderResilienceGuard(provider="p", max_concurrent=1, max_queued=-1)
