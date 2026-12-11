"""Transactional PostgreSQL repository for document publication."""

from __future__ import annotations

from collections.abc import AsyncIterator, Collection, Mapping
from datetime import UTC, datetime
from typing import Any, cast
from uuid import UUID

from sqlalchemy import Select, func, insert, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.application.documents.models import (
    ArtifactRecord,
    ChunkRecord,
    DocumentDetail,
    DocumentListFilter,
    DocumentListPage,
    DocumentRecord,
    DocumentStatusRecord,
    DocumentVersionRecord,
    DocumentVersionState,
    PublishedChunkRecord,
)
from ragcore.infrastructure.database.content.tables import (
    artifacts,
    chunks,
    document_versions,
    documents,
)

_ITER_PUBLISHED_BATCH = 500


class DocumentRepositoryError(RuntimeError):
    """Raised when a content transaction cannot satisfy publication invariants."""


def _mapping(row: Any) -> Mapping[str, Any]:
    return cast(Mapping[str, Any], row)


def _document(row: Mapping[str, Any]) -> DocumentRecord:
    return DocumentRecord(
        id=row["id"],
        workspace_id=row["workspace_id"],
        space_id=row["space_id"],
        source_key=row["source_key"],
        external_id=row["external_id"],
        title=row["title"],
        source_deleted=row["source_deleted"],
        source_id=row["source_id"],
    )


def _version(row: Mapping[str, Any]) -> DocumentVersionRecord:
    return DocumentVersionRecord(
        id=row["id"],
        document_id=row["document_id"],
        source_fingerprint=row["source_fingerprint"],
        content_hash=row["content_hash"],
        parser_version=row["parser_version"],
        chunk_profile_version=row["chunk_profile_version"],
        state=DocumentVersionState(row["state"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        job_id=row.get("job_id"),
        source_revision=row.get("source_revision"),
        failure_code=row.get("failure_code"),
        failure_retryable=row.get("failure_retryable"),
        failed_at=row.get("failed_at"),
    )


def _chunk(row: Mapping[str, Any]) -> ChunkRecord:
    return ChunkRecord(
        id=row["id"],
        document_version_id=row["document_version_id"],
        structure_path=row["structure_path"],
        content_hash=row["content_hash"],
        chunk_profile_version=row["chunk_profile_version"],
        content=row["content"],
        token_count=row["token_count"],
        parent_id=row["parent_id"],
        metadata=dict(row["metadata"] or {}),
    )


def _artifact(row: Mapping[str, Any]) -> ArtifactRecord:
    return ArtifactRecord(
        id=row["id"],
        document_version_id=row["document_version_id"],
        kind=row["kind"],
        content_hash=row["content_hash"],
        storage_key=row["storage_key"],
        size_bytes=row["size_bytes"],
        metadata=dict(row["metadata"] or {}),
    )


def _latest_versions_subquery() -> Any:
    return (
        select(
            document_versions.c.document_id,
            document_versions.c.id.label("version_id"),
            document_versions.c.parser_version,
            document_versions.c.chunk_profile_version,
            document_versions.c.state,
            document_versions.c.updated_at,
            document_versions.c.failure_code,
            document_versions.c.failure_retryable,
            document_versions.c.job_id,
        )
        .distinct(document_versions.c.document_id)
        .order_by(
            document_versions.c.document_id,
            document_versions.c.created_at.desc(),
        )
        .subquery()
    )


def _status_record(row: Mapping[str, Any]) -> DocumentStatusRecord:
    return DocumentStatusRecord(
        document=_document(row),
        latest_state=(
            DocumentVersionState(row["latest_state"]) if row["latest_state"] is not None else None
        ),
        parser_version=row["parser_version"],
        chunk_profile_version=row["chunk_profile_version"],
        updated_at=row["version_updated_at"],
        failure_code=row["failure_code"],
        failure_retryable=row["failure_retryable"],
        latest_version_id=row["version_id"],
        latest_job_id=row["job_id"],
    )


class PostgresDocumentRepository:
    """Lock documents while publishing artifacts and changing active versions."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def create_document(self, document: DocumentRecord) -> DocumentRecord:
        now = datetime.now(UTC)
        async with self._session_factory() as session, session.begin():
            await session.execute(
                insert(documents).values(
                    id=document.id,
                    workspace_id=document.workspace_id,
                    space_id=document.space_id,
                    source_id=document.source_id,
                    source_key=document.source_key,
                    external_id=document.external_id,
                    title=document.title,
                    source_deleted=document.source_deleted,
                    created_at=now,
                    updated_at=now,
                )
            )
        return document

    async def create_version(self, version: DocumentVersionRecord) -> DocumentVersionRecord:
        now = datetime.now(UTC)
        async with self._session_factory() as session, session.begin():
            await session.execute(
                insert(document_versions).values(
                    id=version.id,
                    document_id=version.document_id,
                    source_fingerprint=version.source_fingerprint,
                    content_hash=version.content_hash,
                    parser_version=version.parser_version,
                    chunk_profile_version=version.chunk_profile_version,
                    state=version.state.value,
                    created_at=version.created_at or now,
                    updated_at=version.updated_at or now,
                    job_id=version.job_id,
                    source_revision=version.source_revision,
                    failure_code=version.failure_code,
                    failure_retryable=version.failure_retryable,
                    failed_at=version.failed_at,
                )
            )
        return version

    async def get_document(self, document_id: UUID) -> DocumentRecord | None:
        async with self._session_factory() as session:
            row = (
                (await session.execute(select(documents).where(documents.c.id == document_id)))
                .mappings()
                .first()
            )
            return _document(_mapping(row)) if row is not None else None

    async def get_version(self, version_id: UUID) -> DocumentVersionRecord | None:
        async with self._session_factory() as session:
            row = (
                (
                    await session.execute(
                        select(document_versions).where(document_versions.c.id == version_id)
                    )
                )
                .mappings()
                .first()
            )
            return _version(_mapping(row)) if row is not None else None

    async def publish_validated(
        self,
        version_id: UUID,
        artifacts_to_store: tuple[ArtifactRecord, ...],
        chunks_to_store: tuple[ChunkRecord, ...],
    ) -> DocumentVersionRecord:
        now = datetime.now(UTC)
        async with self._session_factory() as session, session.begin():
            target_row = (
                (
                    await session.execute(
                        select(document_versions)
                        .where(document_versions.c.id == version_id)
                        .with_for_update()
                    )
                )
                .mappings()
                .first()
            )
            if target_row is None:
                raise DocumentRepositoryError("document version was not found")
            target = _version(_mapping(target_row))
            if target.state is DocumentVersionState.PUBLISHED:
                return target
            if target.state is not DocumentVersionState.VALIDATED:
                raise DocumentRepositoryError("only validated versions can be published")
            document_row = (
                (
                    await session.execute(
                        select(documents)
                        .where(documents.c.id == target.document_id)
                        .with_for_update()
                    )
                )
                .mappings()
                .first()
            )
            if document_row is None:
                raise DocumentRepositoryError("document was not found")
            if document_row["source_deleted"]:
                raise DocumentRepositoryError("source-deleted documents cannot be published")
            for artifact in artifacts_to_store:
                await session.execute(
                    pg_insert(artifacts)
                    .values(
                        id=artifact.id,
                        document_version_id=artifact.document_version_id,
                        kind=artifact.kind,
                        content_hash=artifact.content_hash,
                        storage_key=artifact.storage_key,
                        size_bytes=artifact.size_bytes,
                        metadata=dict(artifact.metadata),
                        created_at=now,
                    )
                    .on_conflict_do_update(
                        index_elements=[
                            artifacts.c.document_version_id,
                            artifacts.c.kind,
                        ],
                        set_={
                            "content_hash": artifact.content_hash,
                            "storage_key": artifact.storage_key,
                            "size_bytes": artifact.size_bytes,
                            "metadata": dict(artifact.metadata),
                        },
                    )
                )
            for chunk in chunks_to_store:
                await session.execute(
                    pg_insert(chunks)
                    .values(
                        id=chunk.id,
                        document_version_id=chunk.document_version_id,
                        parent_id=chunk.parent_id,
                        structure_path=chunk.structure_path,
                        content_hash=chunk.content_hash,
                        chunk_profile_version=chunk.chunk_profile_version,
                        content=chunk.content,
                        token_count=chunk.token_count,
                        metadata=dict(chunk.metadata),
                    )
                    .on_conflict_do_nothing(index_elements=[chunks.c.id])
                )
            await session.execute(
                update(document_versions)
                .where(
                    document_versions.c.document_id == target.document_id,
                    document_versions.c.state == DocumentVersionState.PUBLISHED.value,
                    document_versions.c.id != version_id,
                )
                .values(state=DocumentVersionState.SUPERSEDED.value, updated_at=now)
            )
            await session.execute(
                update(document_versions)
                .where(document_versions.c.id == version_id)
                .values(state=DocumentVersionState.PUBLISHED.value, updated_at=now)
            )
            row = (
                (
                    await session.execute(
                        select(document_versions).where(document_versions.c.id == version_id)
                    )
                )
                .mappings()
                .one()
            )
            return _version(_mapping(row))

    async def mark_version_failed(
        self,
        version_id: UUID,
        *,
        failure_code: str,
        retryable: bool,
        failed_at: datetime,
    ) -> DocumentVersionRecord | None:
        async with self._session_factory() as session, session.begin():
            row = (
                (
                    await session.execute(
                        select(document_versions)
                        .where(document_versions.c.id == version_id)
                        .with_for_update()
                    )
                )
                .mappings()
                .first()
            )
            if row is None:
                return None
            current = _version(_mapping(row))
            if current.state in {
                DocumentVersionState.PUBLISHED,
                DocumentVersionState.SUPERSEDED,
                DocumentVersionState.RETIRED,
            }:
                return current
            await session.execute(
                update(document_versions)
                .where(document_versions.c.id == version_id)
                .values(
                    state=DocumentVersionState.FAILED.value,
                    failure_code=failure_code[:64],
                    failure_retryable=retryable,
                    failed_at=failed_at,
                    updated_at=failed_at,
                )
            )
            refreshed = (
                (
                    await session.execute(
                        select(document_versions).where(document_versions.c.id == version_id)
                    )
                )
                .mappings()
                .one()
            )
            return _version(_mapping(refreshed))

    async def record_failed_version(self, version: DocumentVersionRecord) -> DocumentVersionRecord:
        now = version.failed_at or datetime.now(UTC)
        async with self._session_factory() as session, session.begin():
            statement = pg_insert(document_versions).values(
                id=version.id,
                document_id=version.document_id,
                source_fingerprint=version.source_fingerprint,
                content_hash=version.content_hash,
                parser_version=version.parser_version,
                chunk_profile_version=version.chunk_profile_version,
                state=DocumentVersionState.FAILED.value,
                created_at=version.created_at or now,
                updated_at=now,
                job_id=version.job_id,
                source_revision=version.source_revision,
                failure_code=(version.failure_code or "unexpected")[:64],
                failure_retryable=version.failure_retryable,
                failed_at=now,
            )
            # The same content failing the same way again is the *same*
            # version identity: refresh its failure fields instead of
            # violating uq_content_version_identity.
            await session.execute(
                statement.on_conflict_do_update(
                    constraint="uq_content_version_identity",
                    set_={
                        "state": DocumentVersionState.FAILED.value,
                        "updated_at": now,
                        "job_id": version.job_id,
                        "failure_code": (version.failure_code or "unexpected")[:64],
                        "failure_retryable": version.failure_retryable,
                        "failed_at": now,
                    },
                    where=document_versions.c.state != DocumentVersionState.PUBLISHED.value,
                )
            )
            row = (
                (
                    await session.execute(
                        select(document_versions).where(
                            document_versions.c.document_id == version.document_id,
                            document_versions.c.source_fingerprint == version.source_fingerprint,
                            document_versions.c.content_hash == version.content_hash,
                            document_versions.c.parser_version == version.parser_version,
                            document_versions.c.chunk_profile_version
                            == version.chunk_profile_version,
                        )
                    )
                )
                .mappings()
                .one()
            )
            return _version(_mapping(row))

    async def mark_source_deleted(self, document_id: UUID) -> None:
        now = datetime.now(UTC)
        async with self._session_factory() as session, session.begin():
            document = (
                (
                    await session.execute(
                        select(documents).where(documents.c.id == document_id).with_for_update()
                    )
                )
                .mappings()
                .first()
            )
            if document is None:
                raise DocumentRepositoryError("document was not found")
            await session.execute(
                update(documents)
                .where(documents.c.id == document_id)
                .values(source_deleted=True, updated_at=now)
            )
            await session.execute(
                update(document_versions)
                .where(
                    document_versions.c.document_id == document_id,
                    document_versions.c.state.in_(
                        [
                            DocumentVersionState.PUBLISHED.value,
                            DocumentVersionState.VALIDATED.value,
                        ]
                    ),
                )
                .values(state=DocumentVersionState.RETIRED.value, updated_at=now)
            )

    async def reactivate_source(self, document_id: UUID) -> None:
        now = datetime.now(UTC)
        async with self._session_factory() as session, session.begin():
            document = (
                (await session.execute(select(documents).where(documents.c.id == document_id)))
                .mappings()
                .first()
            )
            if document is None:
                raise DocumentRepositoryError("document was not found")
            await session.execute(
                update(documents)
                .where(documents.c.id == document_id)
                .values(source_deleted=False, updated_at=now)
            )

    async def searchable_version_ids(self, version_ids: Collection[UUID]) -> frozenset[UUID]:
        """Which of these versions retrieval may cite now (M11-07).

        The same rule as ``list_searchable_versions``: published, and the
        document not source-deleted. One indexed primary-key lookup.
        """

        wanted = list(dict.fromkeys(version_ids))
        if not wanted:
            return frozenset()
        async with self._session_factory() as session:
            rows = await session.execute(
                select(document_versions.c.id)
                .join(documents, documents.c.id == document_versions.c.document_id)
                .where(
                    document_versions.c.id.in_(wanted),
                    document_versions.c.state == DocumentVersionState.PUBLISHED.value,
                    documents.c.source_deleted.is_(False),
                )
            )
            return frozenset(row[0] for row in rows)

    async def list_searchable_versions(
        self, document_id: UUID
    ) -> tuple[DocumentVersionRecord, ...]:
        async with self._session_factory() as session:
            rows = (
                (
                    await session.execute(
                        select(document_versions)
                        .join(documents, documents.c.id == document_versions.c.document_id)
                        .where(
                            document_versions.c.document_id == document_id,
                            document_versions.c.state == DocumentVersionState.PUBLISHED.value,
                            documents.c.source_deleted.is_(False),
                        )
                    )
                )
                .mappings()
                .all()
            )
            return tuple(_version(_mapping(row)) for row in rows)

    async def get_document_by_source(
        self, workspace_id: UUID, source_key: str, external_id: str
    ) -> DocumentRecord | None:
        async with self._session_factory() as session:
            row = (
                (
                    await session.execute(
                        select(documents).where(
                            documents.c.workspace_id == workspace_id,
                            documents.c.source_key == source_key,
                            documents.c.external_id == external_id,
                        )
                    )
                )
                .mappings()
                .first()
            )
            return _document(_mapping(row)) if row is not None else None

    async def list_documents_by_source(
        self, workspace_id: UUID, source_id: UUID
    ) -> tuple[DocumentRecord, ...]:
        async with self._session_factory() as session:
            rows = (
                (
                    await session.execute(
                        select(documents)
                        .where(
                            documents.c.workspace_id == workspace_id,
                            documents.c.source_id == source_id,
                        )
                        .order_by(documents.c.external_id.asc(), documents.c.created_at.asc())
                    )
                )
                .mappings()
                .all()
            )
            return tuple(_document(_mapping(row)) for row in rows)

    async def list_versions(self, document_id: UUID) -> tuple[DocumentVersionRecord, ...]:
        async with self._session_factory() as session:
            rows = (
                (
                    await session.execute(
                        select(document_versions)
                        .where(document_versions.c.document_id == document_id)
                        .order_by(document_versions.c.created_at.desc())
                    )
                )
                .mappings()
                .all()
            )
            return tuple(_version(_mapping(row)) for row in rows)

    async def list_documents_by_space(self, space_id: UUID) -> tuple[DocumentRecord, ...]:
        async with self._session_factory() as session:
            rows = (
                (
                    await session.execute(
                        select(documents)
                        .where(
                            documents.c.space_id == space_id,
                            documents.c.source_deleted.is_(False),
                        )
                        .order_by(documents.c.created_at.desc())
                    )
                )
                .mappings()
                .all()
            )
            return tuple(_document(_mapping(row)) for row in rows)

    def _status_select(self) -> tuple[Select[Any], Any]:
        latest_versions = _latest_versions_subquery()
        statement = select(
            documents,
            latest_versions.c.version_id,
            latest_versions.c.parser_version,
            latest_versions.c.chunk_profile_version,
            latest_versions.c.state.label("latest_state"),
            latest_versions.c.updated_at.label("version_updated_at"),
            latest_versions.c.failure_code,
            latest_versions.c.failure_retryable,
            latest_versions.c.job_id,
        ).select_from(
            documents.outerjoin(
                latest_versions,
                latest_versions.c.document_id == documents.c.id,
            )
        )
        return statement, latest_versions

    async def list_documents_by_space_with_status(
        self, space_id: UUID
    ) -> tuple[DocumentStatusRecord, ...]:
        statement, _ = self._status_select()
        async with self._session_factory() as session:
            rows = (
                (
                    await session.execute(
                        statement.where(
                            documents.c.space_id == space_id,
                            documents.c.source_deleted.is_(False),
                        ).order_by(documents.c.created_at.desc())
                    )
                )
                .mappings()
                .all()
            )
            return tuple(_status_record(_mapping(row)) for row in rows)

    async def list_documents(
        self, workspace_id: UUID, filters: DocumentListFilter
    ) -> DocumentListPage:
        statement, latest_versions = self._status_select()
        conditions = [documents.c.workspace_id == workspace_id]
        if not filters.include_retired:
            conditions.append(documents.c.source_deleted.is_(False))
        if filters.space_id is not None:
            conditions.append(documents.c.space_id == filters.space_id)
        if filters.source_id is not None:
            conditions.append(documents.c.source_id == filters.source_id)
        if filters.state:
            if filters.state == "retired":
                conditions.append(documents.c.source_deleted.is_(True))
            elif filters.state == "processing":
                conditions.append(
                    latest_versions.c.state.notin_(
                        [
                            DocumentVersionState.PUBLISHED.value,
                            DocumentVersionState.FAILED.value,
                            DocumentVersionState.RETIRED.value,
                            DocumentVersionState.SUPERSEDED.value,
                        ]
                    )
                )
            else:
                conditions.append(latest_versions.c.state == filters.state)
        if filters.search:
            needle = f"%{filters.search.strip()}%"
            conditions.append(
                or_(documents.c.title.ilike(needle), documents.c.external_id.ilike(needle))
            )
        async with self._session_factory() as session:
            total = (
                await session.execute(
                    select(func.count())
                    .select_from(
                        documents.outerjoin(
                            latest_versions, latest_versions.c.document_id == documents.c.id
                        )
                    )
                    .where(*conditions)
                )
            ).scalar_one()
            rows = (
                (
                    await session.execute(
                        statement.where(*conditions)
                        .order_by(documents.c.updated_at.desc(), documents.c.id)
                        .limit(filters.limit)
                        .offset(filters.offset)
                    )
                )
                .mappings()
                .all()
            )
        return DocumentListPage(
            items=tuple(_status_record(_mapping(row)) for row in rows),
            total=int(total),
            limit=filters.limit,
            offset=filters.offset,
        )

    async def get_document_detail(
        self, document_id: UUID, *, version_id: UUID | None = None
    ) -> DocumentDetail | None:
        async with self._session_factory() as session:
            document_row = (
                (await session.execute(select(documents).where(documents.c.id == document_id)))
                .mappings()
                .first()
            )
            if document_row is None:
                return None
            version_rows = (
                (
                    await session.execute(
                        select(document_versions)
                        .where(document_versions.c.document_id == document_id)
                        .order_by(document_versions.c.created_at.desc())
                    )
                )
                .mappings()
                .all()
            )
            versions = tuple(_version(_mapping(row)) for row in version_rows)
            shown = next((v for v in versions if v.id == version_id), None)
            if shown is None and version_id is None:
                shown = next(
                    (v for v in versions if v.state is DocumentVersionState.PUBLISHED),
                    versions[0] if versions else None,
                )
            chunk_records: tuple[ChunkRecord, ...] = ()
            artifact_records: tuple[ArtifactRecord, ...] = ()
            if shown is not None:
                chunk_rows = (
                    (
                        await session.execute(
                            select(chunks)
                            .where(chunks.c.document_version_id == shown.id)
                            .order_by(chunks.c.structure_path, chunks.c.id)
                        )
                    )
                    .mappings()
                    .all()
                )
                chunk_records = tuple(_chunk(_mapping(row)) for row in chunk_rows)
                artifact_rows = (
                    (
                        await session.execute(
                            select(artifacts).where(artifacts.c.document_version_id == shown.id)
                        )
                    )
                    .mappings()
                    .all()
                )
                artifact_records = tuple(_artifact(_mapping(row)) for row in artifact_rows)
        return DocumentDetail(
            document=_document(_mapping(document_row)),
            versions=versions,
            shown_version=shown,
            chunks=chunk_records,
            artifacts=artifact_records,
        )

    async def count_documents_by_source(self, source_ids: tuple[UUID, ...]) -> dict[UUID, int]:
        if not source_ids:
            return {}
        async with self._session_factory() as session:
            rows = (
                await session.execute(
                    select(documents.c.source_id, func.count())
                    .where(
                        documents.c.source_id.in_(list(source_ids)),
                        documents.c.source_deleted.is_(False),
                    )
                    .group_by(documents.c.source_id)
                )
            ).all()
        counts = dict.fromkeys(source_ids, 0)
        for source_id, count in rows:
            counts[source_id] = int(count)
        return counts

    async def iter_published_content(self) -> AsyncIterator[PublishedChunkRecord]:
        # Streamed in bounded batches ordered by a stable key: a large corpus
        # never has to fit in memory at once for an authoritative rebuild.
        last_chunk_id: UUID | None = None
        while True:
            statement = (
                select(
                    documents.c.workspace_id,
                    documents.c.space_id,
                    documents.c.source_id,
                    documents.c.id.label("document_id"),
                    document_versions.c.id.label("document_version_id"),
                    document_versions.c.parser_version,
                    chunks.c.id.label("chunk_id"),
                    chunks.c.parent_id,
                    chunks.c.structure_path,
                    chunks.c.content,
                    chunks.c.metadata,
                )
                .select_from(documents)
                .join(
                    document_versions,
                    document_versions.c.document_id == documents.c.id,
                )
                .join(chunks, chunks.c.document_version_id == document_versions.c.id)
                .where(
                    documents.c.source_deleted.is_(False),
                    document_versions.c.state == DocumentVersionState.PUBLISHED.value,
                )
                .order_by(chunks.c.id)
                .limit(_ITER_PUBLISHED_BATCH)
            )
            if last_chunk_id is not None:
                statement = statement.where(chunks.c.id > last_chunk_id)
            async with self._session_factory() as session:
                rows = (await session.execute(statement)).mappings().all()
            if not rows:
                return
            for row in rows:
                last_chunk_id = row["chunk_id"]
                yield PublishedChunkRecord(
                    workspace_id=row["workspace_id"],
                    space_id=row["space_id"],
                    source_id=row["source_id"],
                    document_id=row["document_id"],
                    document_version_id=row["document_version_id"],
                    chunk_id=row["chunk_id"],
                    parent_id=row["parent_id"],
                    structure_path=row["structure_path"],
                    content=row["content"],
                    parser_version=row["parser_version"],
                    metadata=dict(row["metadata"]),
                )
            if len(rows) < _ITER_PUBLISHED_BATCH:
                return


__all__ = ["DocumentRepositoryError", "PostgresDocumentRepository"]
