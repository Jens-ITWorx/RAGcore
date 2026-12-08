"""PostgreSQL persistence for immutable citations."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, cast
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.domain.citations import Citation
from ragcore.infrastructure.database.citations.tables import citations
from ragcore.infrastructure.database.content.tables import chunks, document_versions, documents


def _citation(row: Mapping[str, Any]) -> Citation:
    location = row["location"]
    if not isinstance(location, Mapping):
        raise TypeError("persisted citation location must be a mapping")
    return Citation(
        id=row["id"],
        workspace_id=row["workspace_id"],
        space_id=row["space_id"],
        document_id=row["document_id"],
        document_version_id=row["document_version_id"],
        chunk_id=row["chunk_id"],
        parent_chunk_id=row["parent_chunk_id"],
        location=location,
        excerpt=row["excerpt"],
        excerpt_checksum=row["excerpt_checksum"],
        source_uri=row["source_uri"],
        acquired_at=row["acquired_at"],
        retrieval_run_id=row["retrieval_run_id"],
        index_alias=row["index_alias"],
        profile_version=row["profile_version"],
    )


def _mapping(row: Any) -> Mapping[str, Any]:
    return cast(Mapping[str, Any], row)


class PostgresCitationRepository:
    """Persist immutable citation rows and scope every read by workspace/space."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def create(self, citation: Citation) -> Citation:
        now = datetime.now(UTC)
        values = {
            "id": citation.id,
            "workspace_id": citation.workspace_id,
            "space_id": citation.space_id,
            "document_id": citation.document_id,
            "document_version_id": citation.document_version_id,
            "chunk_id": citation.chunk_id,
            "parent_chunk_id": citation.parent_chunk_id,
            "location": dict(citation.location),
            "excerpt": citation.excerpt,
            "excerpt_checksum": citation.excerpt_checksum,
            "source_uri": citation.source_uri,
            "acquired_at": citation.acquired_at,
            "retrieval_run_id": citation.retrieval_run_id,
            "index_alias": citation.index_alias,
            "profile_version": citation.profile_version,
            "created_at": now,
        }
        async with self._session_factory() as session, session.begin():
            parent_chunks = chunks.alias("citation_parent_chunks")
            provenance_query = (
                select(chunks.c.id)
                .join(document_versions, document_versions.c.id == chunks.c.document_version_id)
                .join(documents, documents.c.id == document_versions.c.document_id)
                .where(
                    chunks.c.id == citation.chunk_id,
                    chunks.c.document_version_id == citation.document_version_id,
                    document_versions.c.document_id == citation.document_id,
                    documents.c.id == citation.document_id,
                    documents.c.workspace_id == citation.workspace_id,
                )
            )
            if citation.parent_chunk_id is not None:
                provenance_query = provenance_query.join(
                    parent_chunks,
                    parent_chunks.c.id == citation.parent_chunk_id,
                ).where(
                    parent_chunks.c.document_version_id == citation.document_version_id,
                )
            if (await session.execute(provenance_query)).scalar_one_or_none() is None:
                raise ValueError("citation provenance does not match persisted content")
            await session.execute(
                pg_insert(citations)
                .values(values)
                .on_conflict_do_nothing(index_elements=[citations.c.id])
            )
            row = (
                await session.execute(
                    select(citations).where(citations.c.id == citation.id)
                )
            ).mappings().one()
            return _citation(_mapping(row))

    async def get_authorized(
        self,
        citation_id: UUID,
        *,
        workspace_id: UUID,
        effective_space_ids: frozenset[UUID],
    ) -> Citation | None:
        if not effective_space_ids:
            return None
        async with self._session_factory() as session:
            row = (
                await session.execute(
                    select(citations).where(
                        citations.c.id == citation_id,
                        citations.c.workspace_id == workspace_id,
                        citations.c.space_id.in_(effective_space_ids),
                    )
                )
            ).mappings().first()
            return _citation(_mapping(row)) if row is not None else None


__all__ = ["PostgresCitationRepository"]