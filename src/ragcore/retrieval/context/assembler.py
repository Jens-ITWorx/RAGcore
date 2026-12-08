"""Deterministic, bounded, parent-aware context assembly."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from ragcore.application.retrieval.authorization import AuthorizedRetrievalScope
from ragcore.domain.citations import Citation

from .models import (
    AnswerabilityStatus,
    ContextBlock,
    ContextCandidate,
    ContextContractError,
    ContextPackage,
    TokenCounter,
    WordTokenCounter,
)

MAX_CONTEXT_CANDIDATES = 50
DEFAULT_MAX_PER_DOCUMENT = 3
_OPEN = "[[citation:"
_CLOSE = "]]"
_END = "[[/citation:"


class ContextAssembler:
    """Assemble only authorized evidence into a deterministic token-bounded package."""

    def __init__(
        self,
        *,
        token_counter: TokenCounter | None = None,
        max_per_document: int = DEFAULT_MAX_PER_DOCUMENT,
    ) -> None:
        if type(max_per_document) is not int or not 1 <= max_per_document <= 10:
            raise ValueError("max_per_document is outside the bounded range")
        self._token_counter = token_counter or WordTokenCounter()
        self._max_per_document = max_per_document

    def assemble(
        self,
        candidates: Sequence[ContextCandidate],
        *,
        scope: AuthorizedRetrievalScope,
        retrieval_run_id: UUID,
        max_context_tokens: int,
        profile: str = "hybrid-v1",
        degraded: bool = False,
        degradation_reasons: Sequence[str] = (),
    ) -> ContextPackage:
        if type(max_context_tokens) is not int or not 1 <= max_context_tokens <= 64_000:
            raise ValueError("max_context_tokens is outside the bounded range")
        if len(candidates) > MAX_CONTEXT_CANDIDATES:
            raise ContextContractError("context candidate limit exceeded")

        ordered = sorted(candidates, key=_candidate_sort_key)
        blocks: list[ContextBlock] = []
        citations = []
        seen_citations: set[UUID] = set()
        document_counts: dict[UUID, int] = {}
        total_tokens = 0

        for candidate in ordered:
            self._validate_candidate(candidate, scope, retrieval_run_id, profile)
            document_id = candidate.citation.document_id
            if document_counts.get(document_id, 0) >= self._max_per_document:
                continue
            text, citation_ids, citation_values = _render_candidate(candidate)
            block_tokens = self._token_counter.count(text)
            if type(block_tokens) is not int or block_tokens < 1:
                raise ContextContractError("token counter returned an invalid count")
            if total_tokens + block_tokens > max_context_tokens:
                continue
            blocks.append(
                ContextBlock(
                    text=text,
                    citation_ids=citation_ids,
                    token_count=block_tokens,
                    document_id=document_id,
                    chunk_id=candidate.citation.chunk_id,
                )
            )
            total_tokens += block_tokens
            document_counts[document_id] = document_counts.get(document_id, 0) + 1
            for citation in citation_values:
                if citation.id not in seen_citations:
                    seen_citations.add(citation.id)
                    citations.append(citation)

        document_count = len({block.document_id for block in blocks})
        if document_count == 0:
            answerability = AnswerabilityStatus.NOT_ANSWERABLE
            reasons = ("no_context_blocks",)
        elif document_count == 1:
            answerability = AnswerabilityStatus.PARTIALLY_ANSWERABLE
            reasons = ("evidence_from_one_document",)
        else:
            answerability = AnswerabilityStatus.ANSWERABLE
            reasons = ("evidence_from_multiple_documents",)

        return ContextPackage(
            retrieval_run_id=retrieval_run_id,
            answerability=answerability,
            answerability_reasons=reasons,
            blocks=tuple(blocks),
            citations=tuple(citations),
            token_count=total_tokens,
            effective_space_ids=tuple(sorted(scope.effective_space_ids, key=str)),
            degraded=degraded,
            degradation_reasons=tuple(degradation_reasons),
        )

    @staticmethod
    def _validate_candidate(
        candidate: ContextCandidate,
        scope: AuthorizedRetrievalScope,
        retrieval_run_id: UUID,
        profile: str,
    ) -> None:
        citation = candidate.citation
        if (
            citation.workspace_id != scope.workspace_id
            or citation.space_id not in scope.effective_space_ids
            or citation.retrieval_run_id != retrieval_run_id
            or citation.profile_version != profile
            or citation.excerpt != candidate.text
        ):
            raise ContextContractError("candidate citation is unauthorized or mismatched")
        parent = candidate.parent_citation
        if parent is not None and (
                citation.parent_chunk_id != parent.chunk_id
                or parent.workspace_id != scope.workspace_id
                or parent.space_id not in scope.effective_space_ids
                or parent.document_id != citation.document_id
                or parent.document_version_id != citation.document_version_id
                or parent.retrieval_run_id != retrieval_run_id
                or parent.profile_version != profile
                or parent.excerpt != candidate.parent_text
        ):
            raise ContextContractError("parent expansion is unauthorized or mismatched")


def _candidate_sort_key(candidate: ContextCandidate) -> tuple[int, float, str, str, str, str]:
    citation = candidate.citation
    return (
        candidate.rank,
        -candidate.score,
        str(citation.document_id),
        str(citation.document_version_id),
        str(citation.chunk_id),
        str(citation.id),
    )


def _render_candidate(
    candidate: ContextCandidate,
) -> tuple[str, tuple[UUID, ...], tuple[Citation, ...]]:
    values = []
    parts = []
    if candidate.parent_citation is not None and candidate.parent_text is not None:
        values.append(candidate.parent_citation)
        parts.append(_delimited(candidate.parent_citation.id, candidate.parent_text))
    values.append(candidate.citation)
    parts.append(_delimited(candidate.citation.id, candidate.text))
    return "\n".join(parts), tuple(value.id for value in values), tuple(values)


def _delimited(citation_id: UUID, text: str) -> str:
    escaped_text = text.replace("[[", "[ [")
    return f"{_OPEN}{citation_id}{_CLOSE}\n{escaped_text}\n{_END}{citation_id}{_CLOSE}"

__all__ = [
    "DEFAULT_MAX_PER_DOCUMENT",
    "MAX_CONTEXT_CANDIDATES",
    "ContextAssembler",
]
