"""PostgreSQL-backed citation detail lookup: document title/locator, the owning
source's name and kind, and the cited version's connector revision."""

from __future__ import annotations

import asyncio
import logging
import math
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.api.v1.search.presentation import (
    CitationDetailLookup,
    CitationDetails,
    CitationDocumentDetail,
)
from ragcore.infrastructure.database.content.tables import (
    document_versions,
    documents,
    sources,
)

logger = logging.getLogger(__name__)

DEFAULT_CITATION_DETAIL_TIMEOUT_SECONDS = 2.0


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


class TimeBoundedCitationDetailLookup:
    """Bound a citation detail lookup so presentation never blocks a response.

    Details are enrichment on top of a complete, already authorized result; the
    machine contract (citation id, version, excerpt, checksum, source URI) does
    not depend on them. A lookup that does not answer within ``timeout_seconds``
    -- typically an unreachable database waiting on its driver's connect
    timeout -- is cancelled and yields no enrichment, never invented values.
    """

    def __init__(
        self,
        inner: CitationDetailLookup,
        *,
        timeout_seconds: float = DEFAULT_CITATION_DETAIL_TIMEOUT_SECONDS,
    ) -> None:
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("citation detail timeout must be a positive finite number")
        self._inner = inner
        self._timeout_seconds = timeout_seconds

    async def lookup(self, document_ids: set[UUID], version_ids: set[UUID]) -> CitationDetails:
        try:
            return await asyncio.wait_for(
                self._inner.lookup(document_ids, version_ids), timeout=self._timeout_seconds
            )
        except TimeoutError:
            logger.warning(
                "citation_detail_lookup_timeout",
                extra={
                    "event": "citation_detail_lookup_timeout",
                    "timeout_ms": round(self._timeout_seconds * 1000),
                },
            )
            return CitationDetails()


__all__ = [
    "DEFAULT_CITATION_DETAIL_TIMEOUT_SECONDS",
    "PostgresCitationDetailLookup",
    "TimeBoundedCitationDetailLookup",
]
