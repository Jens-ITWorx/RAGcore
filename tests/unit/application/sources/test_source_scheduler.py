"""Sources that carry an interval get synced without anyone asking.

Until now a sync ran only when an operator pressed the button. For a platform
whose promise is that an index keeps step with a folder or a repository, that
made staleness the default and freshness a chore someone had to remember.

The scheduler does not sync anything. It enqueues the same ``sync_source`` job
the Control Plane button enqueues, so every ownership, convergence and
authorization rule downstream is the one already in place.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest

from ragcore.application.sources.models import SourceRecord, SourceStatus
from ragcore.application.sources.scheduler import SourceSyncScheduler
from ragcore.domain.sources import ConnectorKind, SourceSyncState

NOW = datetime(2026, 8, 23, 12, 0, tzinfo=UTC)
WORKSPACE = uuid4()
SPACE = uuid4()


def _source(
    *,
    interval: int | None = 3600,
    last_sync_at: datetime | None = None,
    status: SourceStatus = SourceStatus.ACTIVE,
    sync_state: SourceSyncState = SourceSyncState.COMPLETED,
    kind: ConnectorKind = ConnectorKind.FOLDER,
) -> SourceRecord:
    return SourceRecord(
        id=uuid4(),
        workspace_id=WORKSPACE,
        space_id=SPACE,
        name="Runbooks",
        kind=kind,
        status=status,
        sync_state=sync_state,
        last_sync_at=last_sync_at,
        sync_interval_seconds=interval,
    )


class _Registry:
    def __init__(self, sources: list[SourceRecord]) -> None:
        self._sources = sources
        self.asked_at: list[datetime] = []

    async def list_due_for_sync(self, *, now: datetime, limit: int) -> tuple[SourceRecord, ...]:
        self.asked_at.append(now)
        return tuple(self._sources[:limit])


class _Jobs:
    def __init__(self) -> None:
        self.enqueued: list[tuple[UUID, str]] = []
        self.any_enqueued = asyncio.Event()

    async def enqueue(self, **kwargs: object) -> object:
        self.enqueued.append((kwargs["workspace_id"], str(kwargs["idempotency_key"])))  # type: ignore[arg-type]
        self.any_enqueued.set()
        return object()


@pytest.mark.asyncio
async def test_a_due_source_is_enqueued_as_an_ordinary_sync_job() -> None:
    due = _source(interval=3600, last_sync_at=NOW - timedelta(hours=2))
    jobs = _Jobs()
    scheduler = SourceSyncScheduler(_Registry([due]), jobs)  # type: ignore[arg-type]

    enqueued = await scheduler.tick(now=NOW)

    assert enqueued == 1
    assert [workspace for workspace, _ in jobs.enqueued] == [WORKSPACE]


@pytest.mark.asyncio
async def test_two_schedulers_ticking_together_produce_one_job() -> None:
    """Several worker replicas each run a scheduler. They must not each start
    the same sync -- and they do not need a lock to avoid it: the key is
    derived from when the sync came due, so both compute the same one and the
    queue's own uniqueness collapses them."""

    due = _source(interval=3600, last_sync_at=NOW - timedelta(hours=2))
    first, second = _Jobs(), _Jobs()

    await SourceSyncScheduler(_Registry([due]), first).tick(now=NOW)  # type: ignore[arg-type]
    await SourceSyncScheduler(_Registry([due]), second).tick(  # type: ignore[arg-type]
        now=NOW + timedelta(seconds=17)
    )

    assert first.enqueued and second.enqueued
    assert first.enqueued[0][1] == second.enqueued[0][1]


@pytest.mark.asyncio
async def test_a_source_that_has_never_synced_is_due_immediately() -> None:
    jobs = _Jobs()
    scheduler = SourceSyncScheduler(_Registry([_source(last_sync_at=None)]), jobs)  # type: ignore[arg-type]

    assert await scheduler.tick(now=NOW) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source",
    [
        pytest.param(_source(interval=None), id="no interval configured"),
        pytest.param(
            _source(last_sync_at=NOW - timedelta(minutes=5)), id="synced within the interval"
        ),
        pytest.param(_source(status=SourceStatus.PAUSED), id="paused"),
        pytest.param(_source(status=SourceStatus.DELETED), id="deleted"),
        pytest.param(
            _source(sync_state=SourceSyncState.SCANNING), id="a run is already in flight"
        ),
        pytest.param(
            _source(sync_state=SourceSyncState.AWAITING_INGEST),
            id="waiting on its own child ingests",
        ),
        pytest.param(_source(kind=ConnectorKind.UPLOAD), id="fed by its callers, not synced"),
    ],
)
async def test_sources_that_must_not_be_scheduled(source: SourceRecord) -> None:
    """The registry query is the first filter, but it is not the only one: the
    scheduler refuses these itself, so a widened query cannot quietly start
    syncing something that should be left alone."""

    jobs = _Jobs()
    scheduler = SourceSyncScheduler(_Registry([source]), jobs)  # type: ignore[arg-type]

    assert await scheduler.tick(now=NOW) == 0
    assert jobs.enqueued == []


class _FailingRegistry(_Registry):
    def __init__(self, sources: list[SourceRecord]) -> None:
        super().__init__(sources)
        self.calls = 0

    async def list_due_for_sync(self, *, now: datetime, limit: int) -> tuple[SourceRecord, ...]:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("the database blinked")
        return await super().list_due_for_sync(now=now, limit=limit)


@pytest.mark.asyncio
async def test_a_failing_tick_does_not_end_the_loop() -> None:
    """The scheduler shares a process with the claim loops. A transient
    database error while looking for due sources must cost one tick, not the
    worker -- the next tick finds the same sources still due."""

    registry = _FailingRegistry([_source(last_sync_at=None)])
    jobs = _Jobs()
    stop = asyncio.Event()
    scheduler = SourceSyncScheduler(registry, jobs)  # type: ignore[arg-type]

    async def until_enqueued() -> None:
        await jobs.any_enqueued.wait()
        stop.set()

    await asyncio.wait_for(
        asyncio.gather(
            scheduler.run(stop, interval_seconds=0.01),
            until_enqueued(),
        ),
        timeout=5.0,
    )

    assert registry.calls >= 2
    assert len(jobs.enqueued) >= 1
