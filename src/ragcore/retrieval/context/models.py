"""Typed context assembly values."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol
from uuid import UUID

from ragcore.domain.citations import Citation


class AnswerabilityStatus(StrEnum):
    ANSWERABLE = "answerable"
    PARTIALLY_ANSWERABLE = "partially_answerable"
    NOT_ANSWERABLE = "not_answerable"
    CONFLICTING_EVIDENCE = "conflicting_evidence"


class ContextContractError(ValueError):
    """Raised when context input violates authorization or provenance invariants."""


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...


class WordTokenCounter:
    """Conservative deterministic fallback bounded by UTF-8 input bytes."""

    def count(self, text: str) -> int:
        # A tokenizer cannot emit more tokens than input bytes; this is
        # intentionally conservative until a profile tokenizer is injected.
        return len(text.encode("utf-8"))


@dataclass(frozen=True, slots=True)
class ContextCandidate:
    """One authorized chunk and an optional already-authorized parent expansion."""

    citation: Citation
    text: str
    rank: int
    score: float
    parent_text: str | None = None
    parent_citation: Citation | None = None

    def __post_init__(self) -> None:
        if not self.text:
            raise ContextContractError("context candidate text must not be empty")
        if type(self.rank) is not int or self.rank < 1:
            raise ContextContractError("context candidate rank must be positive")
        if not math.isfinite(self.score):
            raise ContextContractError("context candidate score must be finite")
        if self.parent_text is not None and not self.parent_text:
            raise ContextContractError("parent text must not be empty")
        if self.parent_text is not None and self.parent_citation is None:
            raise ContextContractError("parent text requires parent citation")
        if self.parent_citation is not None and self.parent_text is None:
            raise ContextContractError("parent citation requires parent text")


@dataclass(frozen=True, slots=True)
class ContextBlock:
    text: str
    citation_ids: tuple[UUID, ...]
    token_count: int
    document_id: UUID
    chunk_id: UUID

    def __post_init__(self) -> None:
        if not self.text or not self.citation_ids:
            raise ContextContractError("context block must contain text and citations")
        if self.token_count < 1:
            raise ContextContractError("context block token count must be positive")


@dataclass(frozen=True, slots=True)
class ContextPackage:
    retrieval_run_id: UUID
    answerability: AnswerabilityStatus
    answerability_reasons: tuple[str, ...]
    blocks: tuple[ContextBlock, ...]
    citations: tuple[Citation, ...]
    token_count: int
    effective_space_ids: tuple[UUID, ...]
    degraded: bool = False
    """True when retrieval fell back from its normal path (e.g. a reranker or
    embedding provider failure) but still produced these blocks/citations
    from the safe fallback ranking -- distinct from ``answerability``, which
    is about whether the evidence is sufficient, not whether it was ranked
    by the primary provider."""
    degradation_reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.token_count < 0:
            raise ContextContractError("context token count must not be negative")
        if self.token_count != sum(block.token_count for block in self.blocks):
            raise ContextContractError("context token count does not match blocks")
        citation_ids = tuple(citation.id for citation in self.citations)
        if len(set(citation_ids)) != len(citation_ids):
            raise ContextContractError("context citations must be unique")
        referenced = {
            citation_id
            for block in self.blocks
            for citation_id in block.citation_ids
        }
        if not referenced.issubset(set(citation_ids)):
            raise ContextContractError("context block references an unknown citation")


__all__ = [
    "AnswerabilityStatus",
    "ContextBlock",
    "ContextCandidate",
    "ContextContractError",
    "ContextPackage",
    "TokenCounter",
    "WordTokenCounter",
]