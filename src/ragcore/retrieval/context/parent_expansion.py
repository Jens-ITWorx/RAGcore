"""Bounded, authorized parent-chunk expansion for context candidates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Protocol
from uuid import UUID

from ragcore.application.retrieval.authorization import AuthorizedRetrievalScope
from ragcore.domain.citations import Citation

from .models import ContextCandidate, ContextContractError, TokenCounter, WordTokenCounter

DEFAULT_MAX_EXPANSION_TOKENS = 4_000


@dataclass(frozen=True, slots=True)
class ParentChunkRecord:
    """Raw, already-authorized parent-chunk content, not yet bound to a retrieval run."""

    document_id: UUID
    document_version_id: UUID
    space_id: UUID
    chunk_id: UUID
    location: Mapping[str, int | str]
    text: str
    source_uri: str
    acquired_at: datetime

    def __post_init__(self) -> None:
        if not self.text:
            raise ContextContractError("parent chunk record text must not be empty")


class ParentChunkLookup(Protocol):
    """Fail-closed lookup: returns ``None`` for a missing, inactive or unauthorized parent."""

    async def get(
        self, parent_chunk_id: UUID, *, scope: AuthorizedRetrievalScope
    ) -> ParentChunkRecord | None: ...


class ParentExpansionService:
    """Attach at most one authorized, budget-bounded parent per eligible candidate.

    Expansion never overrides authorization or the context budget:

    - a parent is only attached when the lookup port itself authorizes it
      (fail-closed on ``None`` for missing, inactive, or forbidden parents);
    - the returned parent's space is re-verified against the current
      effective scope regardless of what the port claims (defense in depth,
      matching how citation reads elsewhere in this codebase re-authorize);
    - a parent identical to its child's own text is skipped, since it adds
      nothing (context is "improved", not merely duplicated);
    - candidates that already share a parent chunk are expanded only once,
      so the same parent text is never attached twice;
    - a bounded cumulative token budget across the whole expansion pass is
      enforced; once exhausted, later candidates keep their child text only.
    """

    def __init__(
        self,
        lookup: ParentChunkLookup,
        *,
        token_counter: TokenCounter | None = None,
        max_expansion_tokens: int = DEFAULT_MAX_EXPANSION_TOKENS,
    ) -> None:
        if type(max_expansion_tokens) is not int or not 1 <= max_expansion_tokens <= 1_000_000:
            raise ValueError("max_expansion_tokens is outside the bounded range")
        self._lookup = lookup
        self._token_counter = token_counter or WordTokenCounter()
        self._max_expansion_tokens = max_expansion_tokens

    async def expand(
        self,
        candidates: Sequence[ContextCandidate],
        *,
        scope: AuthorizedRetrievalScope,
        retrieval_run_id: UUID,
        index_alias: str,
        profile_version: str,
    ) -> tuple[ContextCandidate, ...]:
        seen_parent_ids: set[UUID] = set()
        used_tokens = 0
        expanded: list[ContextCandidate] = []
        for candidate in candidates:
            parent_citation = None
            parent_text = None
            parent_chunk_id = candidate.citation.parent_chunk_id
            if parent_chunk_id is not None and parent_chunk_id not in seen_parent_ids:
                record = await self._lookup.get(parent_chunk_id, scope=scope)
                if (
                    record is not None
                    and record.chunk_id == parent_chunk_id
                    and record.space_id in scope.effective_space_ids
                    and record.space_id == candidate.citation.space_id
                    and record.document_id == candidate.citation.document_id
                    and record.document_version_id == candidate.citation.document_version_id
                    and record.text != candidate.text
                ):
                    tokens = self._token_counter.count(record.text)
                    if type(tokens) is not int or tokens < 1:
                        raise ContextContractError("token counter returned an invalid count")
                    if used_tokens + tokens <= self._max_expansion_tokens:
                        parent_citation = Citation.create(
                            workspace_id=scope.workspace_id,
                            space_id=record.space_id,
                            document_id=record.document_id,
                            document_version_id=record.document_version_id,
                            chunk_id=record.chunk_id,
                            parent_chunk_id=None,
                            location=record.location,
                            excerpt=record.text,
                            source_uri=record.source_uri,
                            acquired_at=record.acquired_at,
                            retrieval_run_id=retrieval_run_id,
                            index_alias=index_alias,
                            profile_version=profile_version,
                        )
                        parent_text = record.text
                        seen_parent_ids.add(parent_chunk_id)
                        used_tokens += tokens
            expanded.append(
                replace(candidate, parent_citation=parent_citation, parent_text=parent_text)
            )
        return tuple(expanded)


__all__ = [
    "DEFAULT_MAX_EXPANSION_TOKENS",
    "ParentChunkLookup",
    "ParentChunkRecord",
    "ParentExpansionService",
]
