"""PostgreSQL implementation of the persistent source registry."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, cast
from uuid import UUID

from sqlalchemy import func, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.sql.elements import ColumnElement

from ragcore.application.sources import (
    SourceItemRecord,
    SourceItemSummary,
    SourceListFilter,
    SourceListPage,
    SourceRecord,
    SourceStatus,
    SourceSyncOutcome,
    SourceSyncRunRecord,
    assert_same_ownership,
)
from ragcore.domain.sources import ConnectorKind, SourceSyncState
from ragcore.infrastructure.database.content.tables import (
    source_items,
    source_sync_runs,
    sources,
)


def _mapping(row: Any) -> Mapping[str, Any]:
    return cast(Mapping[str, Any], row)


_IN_FLIGHT_SYNC_STATES = (
    SourceSyncState.SCHEDULED,
    SourceSyncState.SCANNING,
    SourceSyncState.APPLYING,
    SourceSyncState.VALIDATING,
    SourceSyncState.AWAITING_INGEST,
)


def _source(row: Mapping[str, Any]) -> SourceRecord:
    return SourceRecord(
        id=row["id"],
        workspace_id=row["workspace_id"],
        space_id=row["space_id"],
        name=row["name"],
        kind=ConnectorKind(row["kind"]),
        status=SourceStatus(row["status"]),
        config=dict(row["config"] or {}),
        sync_state=SourceSyncState(row["sync_state"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        last_sync_at=row["last_sync_at"],
        last_successful_sync_at=row["last_successful_sync_at"],
        last_sync_error=row["last_sync_error"],
        last_revision=row["last_revision"],
        sync_interval_seconds=row["sync_interval_seconds"],
    )


def _run(row: Mapping[str, Any]) -> SourceSyncRunRecord:
    return SourceSyncRunRecord(
        id=row["id"],
        source_id=row["source_id"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        outcome=SourceSyncOutcome(row["outcome"]),
        discovered=row["discovered"],
        new=row["new"],
        changed=row["changed"],
        unchanged=row["unchanged"],
        removed=row["removed"],
        failed=row["failed"],
        pending=row["pending"] or 0,
        error_code=row["error_code"],
        revision=row["revision"],
        job_id=row["job_id"],
    )


def _item(row: Mapping[str, Any]) -> SourceItemRecord:
    return SourceItemRecord(
        source_id=row["source_id"],
        external_id=row["external_id"],
        fingerprint=row["fingerprint"],
        locator=row["locator"],
        last_seen_at=row["last_seen_at"],
        document_id=row["document_id"],
        removed=row["removed"],
        revision=row["revision"],
        applied_fingerprint=row["applied_fingerprint"],
        applied_at=row["applied_at"],
        pending_job_id=row["pending_job_id"],
        attempts=row["attempts"] or 0,
        last_failure_code=row["last_failure_code"],
        last_failure_retryable=row["last_failure_retryable"],
        last_failure_job_id=row["last_failure_job_id"],
    )


def _source_values(record: SourceRecord, now: datetime) -> dict[str, object]:
    return {
        "id": record.id,
        "workspace_id": record.workspace_id,
        "space_id": record.space_id,
        "name": record.name,
        "kind": record.kind.value,
        "status": record.status.value,
        "config": dict(record.config),
        "sync_state": record.sync_state.value,
        "created_at": record.created_at or now,
        "updated_at": record.updated_at or now,
        "last_sync_at": record.last_sync_at,
        "last_successful_sync_at": record.last_successful_sync_at,
        "last_sync_error": record.last_sync_error,
        "last_revision": record.last_revision,
        "sync_interval_seconds": record.sync_interval_seconds,
    }


class PostgresSourceRegistry:
    """Short transactions per call; safe to share between app and worker."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def ensure_source(self, record: SourceRecord) -> SourceRecord:
        """Insert-if-absent, then *prove* the stored row is this caller's.

        ``ON CONFLICT DO NOTHING`` on a globally unique id is what makes the
        call idempotent, but on its own it also silently hands back whatever
        row already owns that UUID -- including one belonging to a different
        tenant. Reading the row back and asserting its ownership turns "some
        source with this id exists" into "this source, in this scope, exists";
        a mismatch raises ``SourceOwnershipConflict`` and the transaction rolls
        back without having written anything.
        """

        now = datetime.now(UTC)
        async with self._session_factory() as session, session.begin():
            await session.execute(
                pg_insert(sources)
                .values(**_source_values(record, now))
                .on_conflict_do_nothing(index_elements=[sources.c.id])
            )
            row = (
                (await session.execute(select(sources).where(sources.c.id == record.id)))
                .mappings()
                .one()
            )
            return assert_same_ownership(record, _source(_mapping(row)))

    async def create_source(self, record: SourceRecord) -> SourceRecord:
        now = datetime.now(UTC)
        async with self._session_factory() as session, session.begin():
            await session.execute(pg_insert(sources).values(**_source_values(record, now)))
        return await self._get(record.id)

    async def update_source(self, record: SourceRecord) -> SourceRecord:
        """Update within the source's own scope only.

        ``workspace_id``/``space_id`` belong in the WHERE clause, never in the
        SET clause: a source's ownership is fixed when it is created, so an
        update may change what a source *is* (name, configuration, status) but
        never which tenant or knowledge space it belongs to.
        """

        now = datetime.now(UTC)
        async with self._session_factory() as session, session.begin():
            result = await session.execute(
                update(sources)
                .where(
                    sources.c.id == record.id,
                    sources.c.workspace_id == record.workspace_id,
                    sources.c.space_id == record.space_id,
                )
                .values(
                    name=record.name,
                    config=dict(record.config),
                    status=record.status.value,
                    updated_at=now,
                )
                .returning(sources.c.id)
            )
            if result.scalar_one_or_none() is None:
                stored = (
                    (await session.execute(select(sources).where(sources.c.id == record.id)))
                    .mappings()
                    .first()
                )
                if stored is None:
                    raise LookupError("source not found")
                assert_same_ownership(record, _source(_mapping(stored)))
        return await self._get(record.id)

    async def get_owned_source(
        self, source_id: UUID, *, workspace_id: UUID, space_id: UUID | None = None
    ) -> SourceRecord | None:
        """Scope-filtered read: a source owned by another workspace (or another
        space, when one is given) is simply not there for this caller."""

        conditions = [sources.c.id == source_id, sources.c.workspace_id == workspace_id]
        if space_id is not None:
            conditions.append(sources.c.space_id == space_id)
        async with self._session_factory() as session:
            row = (await session.execute(select(sources).where(*conditions))).mappings().first()
            return _source(_mapping(row)) if row is not None else None

    async def get_source(self, source_id: UUID) -> SourceRecord | None:
        async with self._session_factory() as session:
            row = (
                (await session.execute(select(sources).where(sources.c.id == source_id)))
                .mappings()
                .first()
            )
            return _source(_mapping(row)) if row is not None else None

    async def _get(self, source_id: UUID) -> SourceRecord:
        record = await self.get_source(source_id)
        if record is None:
            raise LookupError("source not found")
        return record

    async def get_sources(
        self, source_ids: tuple[UUID, ...], *, workspace_id: UUID | None = None
    ) -> dict[UUID, SourceRecord]:
        if not source_ids:
            return {}
        conditions: list[ColumnElement[bool]] = [sources.c.id.in_(list(source_ids))]
        if workspace_id is not None:
            conditions.append(sources.c.workspace_id == workspace_id)
        async with self._session_factory() as session:
            rows = (await session.execute(select(sources).where(*conditions))).mappings().all()
        return {row["id"]: _source(_mapping(row)) for row in rows}

    async def list_due_for_sync(
        self, *, now: datetime, limit: int
    ) -> tuple[SourceRecord, ...]:
        """The scheduler's query: active, connector-backed, idle, and overdue.

        A source that has never synced has ``last_sync_at IS NULL`` and is due
        at once -- an interval says how often to reconcile, and "never" is not
        a rate.

        In-flight states are excluded here as well as in the scheduler. The
        duplication is deliberate: this keeps the batch the scheduler has to
        look at small, and the scheduler keeps the rule readable in one place
        where widening this query cannot bypass it.
        """

        if limit < 1:
            raise ValueError("limit must be at least 1")
        due = or_(
            sources.c.last_sync_at.is_(None),
            sources.c.last_sync_at
            + func.make_interval(0, 0, 0, 0, 0, 0, sources.c.sync_interval_seconds)
            <= now,
        )
        query = (
            select(sources)
            .where(
                sources.c.sync_interval_seconds.is_not(None),
                sources.c.status == SourceStatus.ACTIVE.value,
                sources.c.kind.in_([ConnectorKind.FOLDER.value, ConnectorKind.GIT.value]),
                sources.c.sync_state.notin_([state.value for state in _IN_FLIGHT_SYNC_STATES]),
                due,
            )
            .order_by(sources.c.last_sync_at.asc().nulls_first())
            .limit(limit)
        )
        async with self._session_factory() as session:
            rows = (await session.execute(query)).mappings().all()
        return tuple(_source(cast(Mapping[str, Any], row)) for row in rows)

    async def list_sources(self, workspace_id: UUID, filters: SourceListFilter) -> SourceListPage:
        conditions = [sources.c.workspace_id == workspace_id]
        if filters.space_id is not None:
            conditions.append(sources.c.space_id == filters.space_id)
        if filters.kind is not None:
            conditions.append(sources.c.kind == filters.kind.value)
        if filters.status is not None:
            conditions.append(sources.c.status == filters.status.value)
        else:
            conditions.append(sources.c.status != SourceStatus.DELETED.value)
        if filters.search:
            needle = f"%{filters.search.strip()}%"
            conditions.append(or_(sources.c.name.ilike(needle)))
        async with self._session_factory() as session:
            total = (
                await session.execute(select(func.count()).select_from(sources).where(*conditions))
            ).scalar_one()
            rows = (
                (
                    await session.execute(
                        select(sources)
                        .where(*conditions)
                        .order_by(sources.c.name.asc(), sources.c.created_at.asc())
                        .limit(filters.limit)
                        .offset(filters.offset)
                    )
                )
                .mappings()
                .all()
            )
        return SourceListPage(
            items=tuple(_source(_mapping(row)) for row in rows),
            total=int(total),
            limit=filters.limit,
            offset=filters.offset,
        )

    async def set_status(
        self, source_id: UUID, status: SourceStatus, *, now: datetime
    ) -> SourceRecord | None:
        async with self._session_factory() as session, session.begin():
            result = await session.execute(
                update(sources)
                .where(sources.c.id == source_id)
                .values(status=status.value, updated_at=now)
                .returning(sources.c.id)
            )
            if result.scalar_one_or_none() is None:
                return None
        return await self.get_source(source_id)

    async def set_sync_state(
        self,
        source_id: UUID,
        state: SourceSyncState,
        *,
        now: datetime,
        error: str | None = None,
        revision: str | None = None,
        successful: bool = False,
    ) -> SourceRecord | None:
        values: dict[str, object] = {
            "sync_state": state.value,
            "updated_at": now,
            "last_sync_at": now,
            "last_sync_error": error[:256] if error else None,
        }
        if successful:
            values["last_successful_sync_at"] = now
        if revision is not None:
            values["last_revision"] = revision[:128]
        async with self._session_factory() as session, session.begin():
            result = await session.execute(
                update(sources)
                .where(sources.c.id == source_id)
                .values(**values)
                .returning(sources.c.id)
            )
            if result.scalar_one_or_none() is None:
                return None
        return await self.get_source(source_id)

    async def record_sync_run(self, run: SourceSyncRunRecord) -> SourceSyncRunRecord:
        values = {
            "id": run.id,
            "source_id": run.source_id,
            "started_at": run.started_at,
            "finished_at": run.finished_at,
            "outcome": run.outcome.value,
            "discovered": run.discovered,
            "new": run.new,
            "changed": run.changed,
            "unchanged": run.unchanged,
            "removed": run.removed,
            "failed": run.failed,
            "pending": run.pending,
            "error_code": run.error_code,
            "revision": run.revision,
            "job_id": run.job_id,
        }
        async with self._session_factory() as session, session.begin():
            await session.execute(
                pg_insert(source_sync_runs)
                .values(**values)
                .on_conflict_do_update(
                    index_elements=[source_sync_runs.c.id],
                    set_={key: value for key, value in values.items() if key != "id"},
                )
            )
        return run

    async def list_sync_runs(
        self, source_id: UUID, *, limit: int = 20
    ) -> tuple[SourceSyncRunRecord, ...]:
        bounded = max(1, min(limit, 200))
        async with self._session_factory() as session:
            rows = (
                (
                    await session.execute(
                        select(source_sync_runs)
                        .where(source_sync_runs.c.source_id == source_id)
                        .order_by(source_sync_runs.c.started_at.desc())
                        .limit(bounded)
                    )
                )
                .mappings()
                .all()
            )
        return tuple(_run(_mapping(row)) for row in rows)

    async def list_items(self, source_id: UUID) -> tuple[SourceItemRecord, ...]:
        async with self._session_factory() as session:
            rows = (
                (
                    await session.execute(
                        select(source_items)
                        .where(source_items.c.source_id == source_id)
                        .order_by(source_items.c.external_id)
                    )
                )
                .mappings()
                .all()
            )
        return tuple(_item(_mapping(row)) for row in rows)

    async def list_failed_items(
        self, source_id: UUID, *, limit: int = 20
    ) -> tuple[SourceItemRecord, ...]:
        """Present, not removed, and never converged to the discovered
        fingerprint, with a recorded failure. ``IS DISTINCT FROM`` rather than
        ``!=`` so a never-applied item (NULL) counts as unconverged."""

        if not 1 <= limit <= 200:
            raise ValueError("limit is outside the bounded range")
        async with self._session_factory() as session:
            rows = (
                (
                    await session.execute(
                        select(source_items)
                        .where(
                            source_items.c.source_id == source_id,
                            source_items.c.removed.is_(False),
                            source_items.c.last_failure_code.isnot(None),
                            source_items.c.applied_fingerprint.is_distinct_from(
                                source_items.c.fingerprint
                            ),
                        )
                        .order_by(source_items.c.last_seen_at.desc())
                        .limit(limit)
                    )
                )
                .mappings()
                .all()
            )
        return tuple(_item(_mapping(row)) for row in rows)

    async def upsert_items(self, items: tuple[SourceItemRecord, ...]) -> None:
        if not items:
            return
        async with self._session_factory() as session, session.begin():
            for item in items:
                await session.execute(
                    pg_insert(source_items)
                    .values(
                        source_id=item.source_id,
                        external_id=item.external_id,
                        fingerprint=item.fingerprint,
                        locator=item.locator,
                        document_id=item.document_id,
                        last_seen_at=item.last_seen_at,
                        removed=item.removed,
                        revision=item.revision,
                        applied_fingerprint=item.applied_fingerprint,
                        applied_at=item.applied_at,
                        pending_job_id=item.pending_job_id,
                        attempts=item.attempts,
                        last_failure_code=item.last_failure_code,
                        last_failure_retryable=item.last_failure_retryable,
                        last_failure_job_id=item.last_failure_job_id,
                    )
                    .on_conflict_do_update(
                        index_elements=[source_items.c.source_id, source_items.c.external_id],
                        set_={
                            "fingerprint": item.fingerprint,
                            "locator": item.locator,
                            "document_id": item.document_id,
                            "last_seen_at": item.last_seen_at,
                            "removed": item.removed,
                            "revision": item.revision,
                            "applied_fingerprint": item.applied_fingerprint,
                            "applied_at": item.applied_at,
                            "pending_job_id": item.pending_job_id,
                            "attempts": item.attempts,
                            "last_failure_code": item.last_failure_code,
                            "last_failure_retryable": item.last_failure_retryable,
                            "last_failure_job_id": item.last_failure_job_id,
                        },
                    )
                )

    async def mark_items_removed(
        self, source_id: UUID, external_ids: tuple[str, ...], *, now: datetime
    ) -> None:
        """Retirement *is* the applied state for an item that disappeared: the
        desired outcome (no searchable content) has been reached, so the item
        stops counting as pending or failed work."""

        if not external_ids:
            return
        async with self._session_factory() as session, session.begin():
            await session.execute(
                update(source_items)
                .where(
                    source_items.c.source_id == source_id,
                    source_items.c.external_id.in_(list(external_ids)),
                )
                .values(
                    removed=True,
                    last_seen_at=now,
                    applied_fingerprint=source_items.c.fingerprint,
                    applied_at=now,
                    pending_job_id=None,
                    last_failure_code=None,
                    last_failure_retryable=None,
                    last_failure_job_id=None,
                )
            )

    async def mark_item_ingested(
        self,
        source_id: UUID,
        external_id: str,
        *,
        fingerprint: str,
        document_id: UUID | None,
        now: datetime,
    ) -> bool:
        """Promote discovered -> applied, but only for the fingerprint that is
        still the discovered one. A success that arrives after the file changed
        again must not mark the *new* content searchable."""

        values: dict[str, object] = {
            "applied_fingerprint": fingerprint,
            "applied_at": now,
            "pending_job_id": None,
            "attempts": 0,
            "last_failure_code": None,
            "last_failure_retryable": None,
            "last_failure_job_id": None,
        }
        if document_id is not None:
            values["document_id"] = document_id
        async with self._session_factory() as session, session.begin():
            result = await session.execute(
                update(source_items)
                .where(
                    source_items.c.source_id == source_id,
                    source_items.c.external_id == external_id,
                    source_items.c.fingerprint == fingerprint,
                )
                .values(**values)
                .returning(source_items.c.external_id)
            )
            return result.scalar_one_or_none() is not None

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
        """Record a final child-ingestion failure. ``applied_fingerprint`` is
        deliberately left alone: the item keeps whatever content was last
        genuinely searchable, and stays unconverged for the discovered one."""

        async with self._session_factory() as session, session.begin():
            result = await session.execute(
                update(source_items)
                .where(
                    source_items.c.source_id == source_id,
                    source_items.c.external_id == external_id,
                    source_items.c.fingerprint == fingerprint,
                )
                .values(
                    pending_job_id=None,
                    last_seen_at=now,
                    last_failure_code=failure_code[:64],
                    last_failure_retryable=retryable,
                    last_failure_job_id=job_id,
                )
                .returning(source_items.c.external_id)
            )
            return result.scalar_one_or_none() is not None

    async def summarize_items(self, source_id: UUID) -> SourceItemSummary:
        """One grouped query, never one query per item."""

        # ``IS NOT DISTINCT FROM``, never ``=``: ``applied_fingerprint`` is NULL
        # for every item no ingestion has reported yet, and ``NULL = x`` is
        # NULL -- so a plain equality makes both the "applied" and the "not
        # applied" filter skip exactly the rows that are still outstanding,
        # and every unconverged source reports itself fully converged.
        applied = source_items.c.applied_fingerprint.is_not_distinct_from(
            source_items.c.fingerprint
        )
        not_applied = source_items.c.applied_fingerprint.is_distinct_from(
            source_items.c.fingerprint
        )
        async with self._session_factory() as session:
            row = (
                (
                    await session.execute(
                        select(
                            func.count().label("total"),
                            func.count().filter(source_items.c.removed).label("removed"),
                            func.count()
                            .filter(~source_items.c.removed, applied)
                            .label("applied"),
                            func.count()
                            .filter(
                                ~source_items.c.removed,
                                not_applied,
                                source_items.c.last_failure_code.is_not(None),
                            )
                            .label("failed"),
                            func.count()
                            .filter(
                                ~source_items.c.removed,
                                not_applied,
                                source_items.c.last_failure_code.is_(None),
                            )
                            .label("pending"),
                        ).where(source_items.c.source_id == source_id)
                    )
                )
                .mappings()
                .one()
            )
        return SourceItemSummary(
            total=int(row["total"]),
            applied=int(row["applied"]),
            pending=int(row["pending"]),
            failed=int(row["failed"]),
            removed=int(row["removed"]),
        )

    async def converge_sync_state(
        self,
        source_id: UUID,
        state: SourceSyncState,
        *,
        now: datetime,
        successful: bool = False,
    ) -> SourceRecord | None:
        """Settle a source that is waiting on child ingestions.

        Guarded by the current state so a child job that finishes while a new
        sync is already scanning cannot stamp a stale conclusion over it.
        """

        values: dict[str, object] = {"sync_state": state.value, "updated_at": now}
        if successful:
            values["last_successful_sync_at"] = now
            values["last_sync_error"] = None
        async with self._session_factory() as session, session.begin():
            result = await session.execute(
                update(sources)
                .where(
                    sources.c.id == source_id,
                    sources.c.sync_state.in_(
                        [
                            SourceSyncState.AWAITING_INGEST.value,
                            SourceSyncState.COMPLETED_WITH_FAILURES.value,
                        ]
                    ),
                )
                .values(**values)
                .returning(sources.c.id)
            )
            if result.scalar_one_or_none() is None:
                return None
        return await self.get_source(source_id)


__all__ = ["PostgresSourceRegistry"]
