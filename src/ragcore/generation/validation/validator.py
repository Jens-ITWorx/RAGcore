"""Deterministic, source-grounded validation of a model's structured answer.

Per ``docs/10_TESTING/EVALUATION_FRAMEWORK.md``, an LLM-as-judge "may assist
but never replace deterministic/source-grounded checks" -- this module *is*
that deterministic baseline: no second model call is made or required to
decide whether an answer is acceptable.

Two independent, fail-closed checks run against the same
``ContextPackage`` (the M5-04 :class:`GroundedPromptBuilder`'s own source of
allowed evidence):

- **Citation check**: every citation id the model declares must already be
  a member of ``context.citations`` -- anything else (an id that never
  existed, or one that was authorized for a different query) is rejected
  outright.
- **Claim check**: every sentence in the answer that carries enough
  significant content to be a factual claim must share a bounded minimum
  fraction of its significant words with *some* citation's excerpt text.
  This is a deliberately conservative, word-overlap heuristic rather than a
  semantic entailment model -- it cannot prove a claim is *true*, only that
  it is not obviously fabricated from nothing in the evidence. A sentence
  that fails this check is never silently dropped or rewritten: the whole
  answer is rejected.

Malformed output (invalid JSON, a missing/mistyped field, an unknown
``status`` value, a citation id that is not even a well-formed UUID) and
both content checks above share one bounded retry loop:
``validate_with_retries`` calls the caller's ``generate`` callable up to
``max_retries`` additional times and, if every attempt is invalid, raises a
single stable :class:`~ragcore.generation.validation.models.ValidationRetriesExhaustedError`
carrying the last failure's code -- it never falls back to accepting a
partially-invalid answer.
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import replace
from uuid import UUID

from ragcore.generation.validation.models import (
    MAX_RAW_OUTPUT_CHARACTERS,
    MalformedOutputError,
    UnknownCitationError,
    UnsupportedClaimError,
    ValidatedAnswer,
    ValidationError,
    ValidationRetriesExhaustedError,
)
from ragcore.retrieval.context.models import AnswerabilityStatus, ContextPackage

DEFAULT_MIN_OVERLAP_RATIO = 0.3
_MIN_CLAIM_SIGNIFICANT_WORDS = 3
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[a-z0-9]{3,}")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "are",
        "was", "were", "been", "which", "their", "its", "into", "also",
        "such", "than", "then", "these", "those", "will", "can", "not",
        "but", "you", "your", "there", "here", "what", "when", "where",
        "does", "did", "over", "under", "about", "would", "could", "should",
    }
)


class ClaimCitationValidator:
    """Parse a model's structured answer and reject anything not grounded."""

    def __init__(self, *, min_overlap_ratio: float = DEFAULT_MIN_OVERLAP_RATIO) -> None:
        if not 0.0 < min_overlap_ratio <= 1.0:
            raise ValueError("min_overlap_ratio must be between 0 (exclusive) and 1")
        self._min_overlap_ratio = min_overlap_ratio

    def parse_and_validate(self, raw_output: str, *, context: ContextPackage) -> ValidatedAnswer:
        """Parse one candidate answer; raise a typed error on the first violation."""

        payload = _parse_json_object(raw_output)
        status = _extract_status(payload)
        answer = _extract_answer(payload)
        citation_ids = _extract_citation_ids(payload)

        allowed_ids = {citation.id for citation in context.citations}
        for citation_id in citation_ids:
            if citation_id not in allowed_ids:
                raise UnknownCitationError()

        evidence_words = _significant_words(
            " ".join(citation.excerpt for citation in context.citations)
        )
        for sentence in _split_sentences(answer):
            claim_words = _significant_words(sentence)
            if len(claim_words) < _MIN_CLAIM_SIGNIFICANT_WORDS:
                continue
            if _overlap_ratio(claim_words, evidence_words) < self._min_overlap_ratio:
                raise UnsupportedClaimError(sentence)

        return ValidatedAnswer(status=status, answer=answer, citation_ids=citation_ids)

    async def validate_with_retries(
        self,
        *,
        generate: Callable[[], Awaitable[str]],
        context: ContextPackage,
        max_retries: int = 2,
    ) -> ValidatedAnswer:
        """Call ``generate`` up to ``max_retries + 1`` times; fail stable, never silent."""

        if max_retries < 0:
            raise ValueError("max_retries must not be negative")

        last_error: ValidationError | None = None
        for attempt in range(1, max_retries + 2):
            raw_output = await generate()
            try:
                validated = self.parse_and_validate(raw_output, context=context)
            except ValidationError as error:
                last_error = error
                continue
            return replace(validated, attempt=attempt)

        assert last_error is not None
        raise ValidationRetriesExhaustedError(last_error.code)


def _parse_json_object(raw_output: str) -> dict[str, object]:
    if not raw_output or len(raw_output) > MAX_RAW_OUTPUT_CHARACTERS:
        raise MalformedOutputError()
    try:
        payload = json.loads(raw_output)
    except (TypeError, ValueError) as error:
        raise MalformedOutputError() from error
    if not isinstance(payload, dict):
        raise MalformedOutputError()
    return payload


def _extract_status(payload: dict[str, object]) -> AnswerabilityStatus:
    raw_status = payload.get("status")
    if not isinstance(raw_status, str):
        raise MalformedOutputError()
    try:
        return AnswerabilityStatus(raw_status)
    except ValueError as error:
        raise MalformedOutputError() from error


def _extract_answer(payload: dict[str, object]) -> str:
    answer = payload.get("answer")
    if not isinstance(answer, str):
        raise MalformedOutputError()
    return answer


def _extract_citation_ids(payload: dict[str, object]) -> tuple[UUID, ...]:
    raw_citations = payload.get("citations")
    if not isinstance(raw_citations, list):
        raise MalformedOutputError()
    citation_ids: list[UUID] = []
    for raw_id in raw_citations:
        if not isinstance(raw_id, str):
            raise MalformedOutputError()
        try:
            citation_ids.append(UUID(raw_id))
        except ValueError as error:
            raise MalformedOutputError() from error
    return tuple(citation_ids)


def _split_sentences(text: str) -> list[str]:
    sentences = _SENTENCE_SPLIT.split(text.strip())
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def _significant_words(text: str) -> frozenset[str]:
    return frozenset(word for word in _WORD.findall(text.lower()) if word not in _STOPWORDS)


def _overlap_ratio(claim_words: frozenset[str], evidence_words: frozenset[str]) -> float:
    if not claim_words:
        return 0.0
    return len(claim_words & evidence_words) / len(claim_words)


__all__ = ["DEFAULT_MIN_OVERLAP_RATIO", "ClaimCitationValidator"]
