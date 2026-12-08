"""Persistence port for immutable citations."""

from __future__ import annotations

from typing import Protocol
from uuid import UUID

from ragcore.domain.citations import Citation


class CitationRepository(Protocol):
    async def create(self, citation: Citation) -> Citation: ...

    async def get_authorized(
        self,
        citation_id: UUID,
        *,
        workspace_id: UUID,
        effective_space_ids: frozenset[UUID],
    ) -> Citation | None: ...


__all__ = ["CitationRepository"]