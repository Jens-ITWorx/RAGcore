"""ConcurrencyBudget: overload is bounded, not silently queued forever."""

from __future__ import annotations

import asyncio

import pytest

from ragcore.application.limits import ConcurrencyBudget, ConcurrencyExceededError


async def test_overload_is_bounded_not_queued_without_limit() -> None:
    budget = ConcurrencyBudget(name="model-calls", max_concurrent=1, max_queued=1)
    release = asyncio.Event()

    async def occupy() -> None:
        async with budget.acquire():
            await release.wait()

    first = asyncio.create_task(occupy())
    await asyncio.sleep(0)

    second = asyncio.create_task(occupy())
    await asyncio.sleep(0)
    assert budget.waiting == 1

    with pytest.raises(ConcurrencyExceededError):
        async with budget.acquire():
            pass  # pragma: no cover -- must never be entered

    release.set()
    await first
    await second


async def test_a_call_the_semaphore_can_serve_immediately_is_never_queued() -> None:
    budget = ConcurrencyBudget(name="model-calls", max_concurrent=1, max_queued=0)
    async with budget.acquire():
        pass  # the only slot is free, so this must succeed even with max_queued=0
    async with budget.acquire():
        pass


async def test_cancellation_while_waiting_releases_the_queue_slot() -> None:
    budget = ConcurrencyBudget(name="model-calls", max_concurrent=1, max_queued=1)
    release = asyncio.Event()

    async def occupy() -> None:
        async with budget.acquire():
            await release.wait()

    holder = asyncio.create_task(occupy())
    await asyncio.sleep(0)

    async def waiter() -> None:
        async with budget.acquire():
            pass  # pragma: no cover -- cancelled before ever acquiring

    waiting_task = asyncio.create_task(waiter())
    await asyncio.sleep(0)
    assert budget.waiting == 1

    waiting_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting_task
    assert budget.waiting == 0

    release.set()
    await holder


def test_invalid_construction_arguments_are_rejected() -> None:
    with pytest.raises(ValueError, match="name"):
        ConcurrencyBudget(name="", max_concurrent=1, max_queued=0)
    with pytest.raises(ValueError, match="max_concurrent"):
        ConcurrencyBudget(name="x", max_concurrent=0, max_queued=0)
    with pytest.raises(ValueError, match="max_queued"):
        ConcurrencyBudget(name="x", max_concurrent=1, max_queued=-1)
