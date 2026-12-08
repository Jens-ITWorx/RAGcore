"""Enqueue the syncs that have come due, without anyone pressing a button.

A sync used to run only when an operator asked for one. For a platform whose
whole promise is that an index keeps step with a folder or a repository, that
made staleness the default and freshness a chore someone had to remember.

This scheduler syncs nothing itself. It enqueues exactly the ``sync_source``
job the Control Plane's own "Sync now" enqueues, so ownership, convergence,
path allowlisting and every other rule downstream is the one already in place
and proven. All it decides is *when*.

Running one of these in every worker replica is safe and needs no leader
election. The idempotency key is derived from the moment the sync came due --
a value both replicas compute from the same stored record rather than from
their own clocks -- so they produce the same key and the queue's own
uniqueness on ``job_key`` collapses the duplicate. Coordination the database
already provides is not worth a second mechanism.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from ragcore.application.sources.models import SourceRecord, SourceStatus
from ragcore.application.sources.ports import SourceRegistry
from ragcore.application.sources.service import SYNC_OPERATION
from ragcore.domain.sources import SourceSyncState

logger = logging.getLogger(__name__)

_DEFAULT_BATCH = 25

_IN_FLIGHT = frozenset(
    {
        SourceSyncState.SCHEDULED,
        SourceSyncState.SCANNING,
        SourceSyncState.APPLYING,
        SourceSyncState.VALIDATING,
        SourceSyncState.AWAITING_INGEST,
    }
)
"""States that mean a run of this source has not finished.

``AWAITING_INGEST`` belongs here as much as ``SCANNING`` does: the discovery
is over but the child ingests it queued have not reported back, and starting a
second reconciliation against content that is still being applied would race
the first one's own bookkeeping.
"""


def due_at(source: SourceRecord) -> datetime | None:
    """When this source's next sync falls due, or ``None`` if it never does.

    A source that has never synced is due immediately -- the interval says how
    often it should reconcile, and "never" is not a rate.
    """

    if source.sync_interval_seconds is None:
        return None
    if source.last_sync_at is None:
        return datetime.min.replace(tzinfo=UTC)
    return source.last_sync_at + timedelta(seconds=source.sync_interval_seconds)


class SourceSyncScheduler:
    """Turn "this source is due" into one queued job, once."""

    def __init__(
        self,
        registry: SourceRegistry,
        jobs: object,
        *,
        batch_size: int = _DEFAULT_BATCH,
    ) -> None:
        self._registry = registry
        self._jobs = jobs
        self._batch_size = batch_size

    async def tick(self, *, now: datetime) -> int:
        """Enqueue every due sync the registry offers. Returns how many."""

        due = await self._registry.list_due_for_sync(now=now, limit=self._batch_size)
        enqueued = 0
        for source in due:
            if not self._should_sync(source, now=now):
                continue
            await self._enqueue(source)
            enqueued += 1
        if enqueued:
            logger.info("source_syncs_scheduled", extra={"count": enqueued})
        return enqueued

    async def run(self, stop: asyncio.Event, *, interval_seconds: float) -> None:
        """Tick until ``stop`` is set.

        A tick that raises costs that tick and nothing else. This loop shares
        a process with the claim loops, and a transient database error while
        *looking* for due sources is not a reason to stop processing jobs --
        the next tick finds the same sources still due, because nothing was
        written.
        """

        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        while not stop.is_set():
            try:
                await self.tick(now=datetime.now(UTC))
            except Exception:
                logger.exception("source_sync_scheduling_failed")
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval_seconds)
            except TimeoutError:
                continue

    def _should_sync(self, source: SourceRecord, *, now: datetime) -> bool:
        """Re-decide here, not only in SQL.

        The query is the fast filter; this is the rule. Keeping it in one
        readable place means a future widening of that query -- an index, a
        rewrite, a new caller -- cannot quietly start syncing a paused source
        or one that is still mid-run.
        """

        if source.status is not SourceStatus.ACTIVE or not source.syncable:
            return False
        if source.sync_state in _IN_FLIGHT:
            return False
        due = due_at(source)
        return due is not None and due <= now

    async def _enqueue(self, source: SourceRecord) -> None:
        due = due_at(source)
        assert due is not None  # guarded by _should_sync
        await self._jobs.enqueue(  # type: ignore[attr-defined]
            job_id=uuid4(),
            workspace_id=source.workspace_id,
            operation=SYNC_OPERATION,
            target_key=str(source.id),
            profile_version="sync-v1",
            payload={"source_id": str(source.id), "workspace_id": str(source.workspace_id)},
            # Derived from the due moment, never from this replica's clock, so
            # every scheduler looking at the same record produces the same key.
            idempotency_key=f"sync-source:{source.id}:{due:%Y%m%d%H%M}",
            available_at=datetime.now(UTC),
            trace_id=str(source.id),
        )


__all__ = ["SourceSyncScheduler", "due_at"]
