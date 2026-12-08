"""Application ports for discovery, acquisition, fingerprinting and the registry."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol
from uuid import UUID

from ragcore.application.sources.models import (
    SourceItemRecord,
    SourceItemSummary,
    SourceListFilter,
    SourceListPage,
    SourceRecord,
    SourceStatus,
    SourceSyncRunRecord,
)
from ragcore.domain.sources import (
    Acquisition,
    ScanResult,
    SourceCursor,
    SourceFingerprint,
    SourceItem,
    SourceSyncState,
)


class SourceConnector(Protocol):
    """Connector boundary; parsing and publication deliberately do not belong here."""

    async def scan(self, cursor: SourceCursor | None = None) -> ScanResult: ...

    async def acquire(self, item: SourceItem) -> Acquisition: ...

    def fingerprint(self, item: SourceItem) -> SourceFingerprint: ...


class SourceSyncPort(Protocol):
    async def scan(self, cursor: SourceCursor | None = None) -> ScanResult: ...


class SourceRegistry(Protocol):
    """Persistent registry of sources, their sync runs and remembered items."""

    async def ensure_source(self, record: SourceRecord) -> SourceRecord:
        """Ensure *this* source exists in *this* ownership scope.

        Not "make sure some row with this UUID exists": the returned record is
        guaranteed to carry the requested ``workspace_id`` and ``space_id``. An
        id already registered in another workspace -- or another space of the
        same workspace -- raises ``SourceOwnershipConflict`` instead of being
        silently reused, relinked or aliased. The ingest path calls this for
        every job, so it must stay idempotent and cheap.
        """
        ...

    async def create_source(self, record: SourceRecord) -> SourceRecord: ...

    async def update_source(self, record: SourceRecord) -> SourceRecord: ...

    async def get_source(self, source_id: UUID) -> SourceRecord | None: ...

    async def get_owned_source(
        self, source_id: UUID, *, workspace_id: UUID, space_id: UUID | None = None
    ) -> SourceRecord | None:
        """The source only when it belongs to this scope; ``None`` otherwise --
        a foreign source is indistinguishable from a missing one."""
        ...

    async def list_sources(
        self, workspace_id: UUID, filters: SourceListFilter
    ) -> SourceListPage: ...

    async def list_due_for_sync(
        self, *, now: datetime, limit: int
    ) -> tuple[SourceRecord, ...]:
        """Sources whose next scheduled sync has come due.

        Cross-workspace by design: the scheduler is platform infrastructure,
        not a principal, and there is no viewer whose scope this could be
        narrowed to. Every job it enqueues carries the source's own workspace,
        so the ownership boundary is where it always was -- on the work, not
        on the query that finds it.
        """
        ...

    async def get_sources(
        self, source_ids: tuple[UUID, ...], *, workspace_id: UUID | None = None
    ) -> dict[UUID, SourceRecord]:
        """Bulk name/metadata lookup, optionally confined to one workspace.

        Callers that resolve ids taken from job payloads (which nothing
        constrains) must pass ``workspace_id``, so a corrupted or legacy
        payload naming a foreign source resolves to nothing rather than to
        another tenant's source name.
        """
        ...

    async def set_status(
        self, source_id: UUID, status: SourceStatus, *, now: datetime
    ) -> SourceRecord | None: ...

    async def set_sync_state(
        self,
        source_id: UUID,
        state: SourceSyncState,
        *,
        now: datetime,
        error: str | None = None,
        revision: str | None = None,
        successful: bool = False,
    ) -> SourceRecord | None: ...

    async def record_sync_run(self, run: SourceSyncRunRecord) -> SourceSyncRunRecord:
        """Insert or update (by id) one sync run."""
        ...

    async def list_sync_runs(
        self, source_id: UUID, *, limit: int = 20
    ) -> tuple[SourceSyncRunRecord, ...]: ...

    async def list_items(self, source_id: UUID) -> tuple[SourceItemRecord, ...]: ...

    async def list_failed_items(
        self, source_id: UUID, *, limit: int = 20
    ) -> tuple[SourceItemRecord, ...]:
        """The items this source discovered but never made searchable, bounded.

        Separate from :meth:`list_items` because a source can remember tens of
        thousands of items and the Control Plane only ever needs the ones an
        operator has to act on.
        """
        ...

    async def upsert_items(self, items: tuple[SourceItemRecord, ...]) -> None: ...

    async def mark_items_removed(
        self, source_id: UUID, external_ids: tuple[str, ...], *, now: datetime
    ) -> None: ...

    async def mark_item_ingested(
        self,
        source_id: UUID,
        external_id: str,
        *,
        fingerprint: str,
        document_id: UUID | None,
        now: datetime,
    ) -> bool:
        """Record that a child ingestion made *this exact* fingerprint
        searchable. Only applies when the remembered discovered fingerprint
        still matches, so a stale success cannot mark newer content applied.
        Returns whether a remembered item was updated."""
        ...

    async def mark_item_failed(
        self,
        source_id: UUID,
        external_id: str,
        *,
        fingerprint: str,
        failure_code: str,
        retryable: bool,
        now: datetime,
        job_id: UUID | None = None,
    ) -> bool:
        """Record a *final* child-ingestion failure for this fingerprint."""
        ...

    async def summarize_items(self, source_id: UUID) -> SourceItemSummary:
        """How far the source has converged, counted in one query."""
        ...

    async def converge_sync_state(
        self,
        source_id: UUID,
        state: SourceSyncState,
        *,
        now: datetime,
        successful: bool = False,
    ) -> SourceRecord | None:
        """Move a source that is *waiting on its child ingestions* to its
        settled state. Never disturbs a run that is currently scanning or
        applying, so a late child job cannot overwrite a live sync."""
        ...


__all__ = ["SourceConnector", "SourceRegistry", "SourceSyncPort"]
