"""Source synchronisation: discover -> compare -> ingest new/changed ->
preserve unchanged -> retire disappeared -> persist the outcome.

Deliberately built on what already exists instead of a second pipeline:

* discovery/acquisition go through the ``SourceConnector`` port (the tested
  folder/Git connectors);
* acquired bytes go into the same content-addressed blob storage and become
  the same ``ingest_upload`` job the upload API enqueues -- so connector
  content is parsed, security-checked, chunked, embedded and published by
  the one production ingest handler, with the canonical source id and a
  stable per-item ``external_id``;
* "unchanged" is decided from the registry's remembered fingerprint, so a
  re-sync of an unchanged corpus enqueues nothing;
* "removed" is only concluded from a *complete* discovery (every page seen,
  no connector error) and retires the document through the existing
  ``mark_source_deleted`` path;
* every run is persisted as a ``SourceSyncRunRecord`` with
  discovered/new/changed/unchanged/removed/failed/pending counts.

A run therefore does not *finish* the work it describes -- it enqueues it.
Discovery is cheap and synchronous; making the discovered content searchable
happens in child ``ingest_upload`` jobs that report back long after this run
returns. Saying "completed" at that point would be a lie the Control Plane and
every operator would act on, so a run whose children are still in flight ends
``AWAITING_INGEST`` and the source is settled later by
``SourceRegistry.converge_sync_state``. Convergence is decided per item by
comparing what discovery saw (``fingerprint``) with what an ingestion proved
searchable (``applied_fingerprint``) -- never by discovery alone.
"""

from __future__ import annotations

import logging
import mimetypes
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from uuid import UUID, uuid4

from ragcore.application.documents.ports import DocumentRepository
from ragcore.application.jobs.ports import JobService
from ragcore.application.sources.models import (
    SourceItemRecord,
    SourceItemSummary,
    SourceRecord,
    SourceSyncOutcome,
    SourceSyncRunRecord,
    settled_sync_state,
)
from ragcore.application.sources.ports import SourceConnector, SourceRegistry
from ragcore.application.storage import BlobStorage
from ragcore.domain.sources import (
    ConnectorKind,
    ScanResult,
    SourceCursor,
    SourceItem,
    SourceSyncState,
)

logger = logging.getLogger(__name__)

INGEST_OPERATION = "ingest_upload"
INGEST_PROFILE_VERSION = "upload-v1"
_MAX_PAGES = 10_000
_DEFAULT_TRUST_LEVEL = "trusted_internal"
_TRUST_LEVELS = frozenset(
    {"trusted_internal", "trusted_external", "unverified", "user_uploaded", "internet"}
)


class SourceSyncError(RuntimeError):
    """A sync could not complete; ``code`` is a short, content-free identifier."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class SourceSyncReport:
    run: SourceSyncRunRecord
    enqueued_job_ids: tuple[UUID, ...]
    retired_document_ids: tuple[UUID, ...]


def item_external_id(item: SourceItem) -> str:
    """The stable per-item identity a document is keyed on. Connectors may put
    a revision into ``external_id`` (Git: ``<commit>:<path>``); the *locator*
    (the path) is what stays the same across revisions."""

    return item.locator or item.external_id


def _media_type(item: SourceItem) -> str:
    if item.media_type:
        return item.media_type.split(";", 1)[0].strip().lower()
    guessed = mimetypes.guess_type(item.name)[0]
    return guessed or "text/plain"


class SourceSyncService:
    """One reconciliation run for one connector-backed source."""

    def __init__(
        self,
        *,
        registry: SourceRegistry,
        documents: DocumentRepository,
        blob_storage: BlobStorage,
        jobs: JobService,
    ) -> None:
        self._registry = registry
        self._documents = documents
        self._blobs = blob_storage
        self._jobs = jobs

    async def run(
        self,
        source: SourceRecord,
        connector: SourceConnector,
        *,
        job_id: UUID | None = None,
        trace_id: str = "",
    ) -> SourceSyncReport:
        if source.kind not in {ConnectorKind.FOLDER, ConnectorKind.GIT}:
            raise SourceSyncError("not_syncable", "only connector-backed sources can be synced")
        started = datetime.now(UTC)
        run = SourceSyncRunRecord(
            id=uuid4(),
            source_id=source.id,
            started_at=started,
            outcome=SourceSyncOutcome.RUNNING,
            job_id=job_id,
        )
        await self._registry.record_sync_run(run)
        await self._registry.set_sync_state(source.id, SourceSyncState.SCANNING, now=started)

        try:
            items, complete = await self._discover(connector)
        except Exception as error:
            await self._finish(
                source,
                run,
                outcome=SourceSyncOutcome.FAILED,
                # A run that never got past discovery has no per-item truth
                # for the settled rule to read, so the state comes from the
                # run itself -- the one case where it may.
                state=SourceSyncState.FAILED,
                error_code="discovery_failed",
                error=type(error).__name__,
            )
            raise SourceSyncError("discovery_failed", "source discovery failed") from error

        now = datetime.now(UTC)
        await self._registry.set_sync_state(source.id, SourceSyncState.APPLYING, now=now)
        known = {item.external_id: item for item in await self._registry.list_items(source.id)}
        trust_level = str(source.config.get("trust_level") or _DEFAULT_TRUST_LEVEL)
        if trust_level not in _TRUST_LEVELS:
            trust_level = _DEFAULT_TRUST_LEVEL

        new = changed = unchanged = undiscoverable = 0
        enqueued: list[UUID] = []
        remembered: list[SourceItemRecord] = []
        revision: str | None = None
        seen: set[str] = set()
        for item in items:
            external_id = item_external_id(item)
            seen.add(external_id)
            item_revision = item.metadata.get("commit")
            revision = revision or item_revision
            try:
                fingerprint = connector.fingerprint(item).value
            except Exception:
                undiscoverable += 1
                logger.warning(
                    "source_sync_fingerprint_failed",
                    extra={"source_id": str(source.id), "external_id": external_id},
                )
                continue
            previous = known.get(external_id)
            if (
                previous is not None
                and not previous.removed
                and previous.fingerprint == fingerprint
            ):
                # Discovery found nothing new. Whether there is still work to
                # do is a *convergence* question, not a discovery one, so the
                # remembered record is carried forward whole -- including the
                # applied fingerprint. Rebuilding it field by field here is
                # what silently un-applies an item on every re-sync.
                #
                # Deliberately not re-enqueued, in either direction: the child
                # ingest job for this exact fingerprint already exists under
                # the same idempotency key, so a second enqueue collapses onto
                # it and would promise a report that will never arrive. An
                # item still pending stays pending; one that failed keeps its
                # failure until the content itself changes.
                unchanged += 1
                remembered.append(
                    replace(
                        previous,
                        locator=item.locator,
                        last_seen_at=now,
                        revision=item_revision or previous.revision,
                    )
                )
                continue
            try:
                job_identifier = await self._ingest(
                    source, connector, item, fingerprint, trust_level, item_revision, trace_id
                )
            except Exception:
                undiscoverable += 1
                logger.warning(
                    "source_sync_item_failed",
                    extra={"source_id": str(source.id), "external_id": external_id},
                )
                continue
            enqueued.append(job_identifier)
            if previous is None or previous.removed:
                new += 1
            else:
                changed += 1
            remembered.append(
                SourceItemRecord(
                    source_id=source.id,
                    external_id=external_id,
                    fingerprint=fingerprint,
                    locator=item.locator,
                    last_seen_at=now,
                    document_id=previous.document_id if previous else None,
                    removed=False,
                    revision=item_revision,
                    # Enqueuing is not applying. What was last genuinely
                    # searchable is kept, so the item keeps serving its old
                    # content and reads as *not converged* for the newly
                    # discovered fingerprint until the child job reports.
                    #
                    # Except after a retirement: there, "applied" recorded that
                    # *no* content is searchable, which stops being the desired
                    # state the moment the item comes back. Carrying it forward
                    # would report a reappeared item as converged -- and for
                    # byte-identical content the fingerprints would even match
                    # -- while its document is still retired and the
                    # reactivating ingest is still in flight.
                    applied_fingerprint=(
                        previous.applied_fingerprint
                        if previous is not None and not previous.removed
                        else None
                    ),
                    applied_at=(
                        previous.applied_at
                        if previous is not None and not previous.removed
                        else None
                    ),
                    pending_job_id=job_identifier,
                    attempts=(
                        previous.attempts + 1
                        if previous is not None and previous.fingerprint == fingerprint
                        else 1
                    ),
                    last_failure_code=None,
                    last_failure_retryable=None,
                )
            )
        await self._registry.upsert_items(tuple(remembered))

        retired: list[UUID] = []
        removed = 0
        if complete:
            vanished = tuple(
                external_id
                for external_id, record in known.items()
                if external_id not in seen and not record.removed
            )
            for external_id in vanished:
                document = await self._documents.get_document_by_source(
                    source.workspace_id, str(source.id), external_id
                )
                if document is not None and not document.source_deleted:
                    await self._documents.mark_source_deleted(document.id)
                    retired.append(document.id)
                removed += 1
            await self._registry.mark_items_removed(source.id, vanished, now=now)

        # The run's conclusion is read back out of the registry rather than
        # counted here: this run only *enqueued* ingestion, and what is
        # actually searchable includes items earlier runs left behind. A
        # discovery-time failure has no remembered item to count, so it is
        # added on top.
        summary = await self._registry.summarize_items(source.id)
        outcome = self._outcome(summary, undiscoverable)
        finished = await self._finish(
            source,
            run,
            outcome=outcome,
            state=settled_sync_state(outcome),
            discovered=len(items),
            new=new,
            changed=changed,
            unchanged=unchanged,
            removed=removed,
            failed=summary.failed + undiscoverable,
            pending=summary.pending,
            revision=revision,
            error_code=(
                "partial_failures" if (summary.failed or undiscoverable) else None
            ),
        )
        return SourceSyncReport(
            run=finished, enqueued_job_ids=tuple(enqueued), retired_document_ids=tuple(retired)
        )

    async def _discover(self, connector: SourceConnector) -> tuple[list[SourceItem], bool]:
        items: list[SourceItem] = []
        cursor: SourceCursor | None = None
        for _ in range(_MAX_PAGES):
            result: ScanResult = await connector.scan(cursor)
            items.extend(result.items)
            if result.next_cursor is None:
                # The connector reports ``complete`` only for a single-page
                # scan; a multi-page scan that reached its last page is
                # equally complete from the reconciler's point of view.
                return items, True
            cursor = result.next_cursor
        return items, False

    async def _ingest(
        self,
        source: SourceRecord,
        connector: SourceConnector,
        item: SourceItem,
        fingerprint: str,
        trust_level: str,
        revision: str | None,
        trace_id: str,
    ) -> UUID:
        acquisition = await connector.acquire(item)
        media_type = _media_type(item)
        reference = await self._blobs.put(
            acquisition.stream,
            media_type=media_type,
            original_name=item.name,
            expected_sha256=fingerprint,
        )
        external_id = item_external_id(item)
        job = await self._jobs.enqueue(
            job_id=uuid4(),
            workspace_id=source.workspace_id,
            operation=INGEST_OPERATION,
            target_key=reference.digest,
            profile_version=INGEST_PROFILE_VERSION,
            payload={
                "blob_digest": reference.digest,
                "blob_storage_key": reference.storage_key,
                "content_length": reference.size,
                "media_type": media_type,
                "original_name": item.name,
                "source_id": str(source.id),
                "external_id": external_id,
                "locale": None,
                "space_id": str(source.space_id),
                "workspace_id": str(source.workspace_id),
                "trust_level": trust_level,
                "revision": revision,
            },
            idempotency_key=f"sync:{source.id}:{external_id}:{fingerprint}",
            available_at=datetime.now(UTC),
            trace_id=trace_id,
        )
        return job.id

    @staticmethod
    def _outcome(summary: SourceItemSummary, undiscoverable: int) -> SourceSyncOutcome:
        """The registry's own conclusion, plus this run's discovery failures.

        An item whose fingerprint or acquisition failed has no remembered
        record, so ``summarize_items`` cannot see it; without this it would
        vanish from the outcome entirely and the run would claim success.
        """

        outcome = summary.outcome()
        if outcome is SourceSyncOutcome.COMPLETED and undiscoverable:
            return SourceSyncOutcome.COMPLETED_WITH_FAILURES
        return outcome

    async def _finish(
        self,
        source: SourceRecord,
        run: SourceSyncRunRecord,
        *,
        outcome: SourceSyncOutcome,
        state: SourceSyncState,
        discovered: int = 0,
        new: int = 0,
        changed: int = 0,
        unchanged: int = 0,
        removed: int = 0,
        failed: int = 0,
        pending: int = 0,
        revision: str | None = None,
        error_code: str | None = None,
        error: str | None = None,
    ) -> SourceSyncRunRecord:
        """Persist the run and move the source to the state that run reached.

        The run record is written once and never revisited: it is the history
        of *this* run, so a run that ended ``AWAITING_INGEST`` keeps saying so
        for ever. The live truth is the source's own ``sync_state``, which the
        child ingestions settle through ``converge_sync_state``.
        """

        finished_at = datetime.now(UTC)
        record = SourceSyncRunRecord(
            id=run.id,
            source_id=run.source_id,
            started_at=run.started_at,
            finished_at=finished_at,
            outcome=outcome,
            discovered=discovered,
            new=new,
            changed=changed,
            unchanged=unchanged,
            removed=removed,
            failed=failed,
            pending=pending,
            error_code=error_code,
            revision=revision,
            job_id=run.job_id,
        )
        await self._registry.record_sync_run(record)
        await self._registry.set_sync_state(
            source.id,
            state,
            now=finished_at,
            error=error or error_code,
            revision=revision,
            # Only a fully converged run advances ``last_successful_sync_at``:
            # "the last time this source was known good" must not be moved by
            # a run that is still waiting, or that ended with failures.
            successful=outcome is SourceSyncOutcome.COMPLETED,
        )
        return record


__all__ = [
    "INGEST_OPERATION",
    "SourceSyncError",
    "SourceSyncReport",
    "SourceSyncService",
    "item_external_id",
]
