"""PostgreSQL-backed citation detail lookup: document title/locator, the owning
source's name and kind, and the cited version's connector revision."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.api.v1.search.presentation import CitationDetails, CitationDocumentDetail
from ragcore.infrastructure.database.content.tables import (
    document_versions,
    documents,
    sources,
)


class PostgresCitationDetailLookup:
    """Two bounded queries per response, regardless of how many citations."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def lookup(self, document_ids: set[UUID], version_ids: set[UUID]) -> CitationDetails:
        if not document_ids:
            return CitationDetails()
        async with self._session_factory() as session:
            rows = (
                await session.execute(
                    select(
                        documents.c.id,
                        documents.c.title,
                        documents.c.external_id,
                        documents.c.source_id,
                        sources.c.name.label("source_name"),
                        sources.c.kind.label("source_kind"),
                    )
                    .select_from(
                        documents.outerjoin(sources, sources.c.id == documents.c.source_id)
                    )
                    .where(documents.c.id.in_(list(document_ids)))
                )
            ).all()
            revision_rows = (
                (
                    await session.execute(
                        select(document_versions.c.id, document_versions.c.source_revision).where(
                            document_versions.c.id.in_(list(version_ids))
                        )
                    )
                ).all()
                if version_ids
                else []
            )
        return CitationDetails(
            documents={
                row.id: CitationDocumentDetail(
                    document_id=row.id,
                    title=row.title,
                    locator=row.external_id,
                    source_id=row.source_id,
                    source_name=row.source_name,
                    source_kind=row.source_kind,
                )
                for row in rows
            },
            revisions={row.id: row.source_revision for row in revision_rows},
        )

    async def titles(self, document_ids: set[UUID]) -> dict[UUID, str]:
        """The search executor's title need, served from the same table."""

        details = await self.lookup(document_ids, set())
        return {document_id: detail.title for document_id, detail in details.documents.items()}


__all__ = ["PostgresCitationDetailLookup"]
