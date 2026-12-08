"""Typed values and errors for structured-answer claim/citation validation."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from ragcore.retrieval.context.models import AnswerabilityStatus

MAX_RAW_OUTPUT_CHARACTERS = 200_000


class ValidationError(RuntimeError):
    """Expected structured-answer validation failure, safe as a short typed code."""

    def __init__(self, code: str) -> None:
        if not code or not code.replace("_", "").isalnum() or len(code) > 64:
            raise ValueError("validation error code must be a short safe identifier")
        self.code = code
        super().__init__(code)


class MalformedOutputError(ValidationError):
    """Raw model output is not valid JSON or does not match the required schema."""

    def __init__(self) -> None:
        super().__init__("malformed_output")


class UnknownCitationError(ValidationError):
    """A declared citation id is not a member of this answer's allowed evidence."""

    def __init__(self) -> None:
        super().__init__("unknown_citation")


class UnsupportedClaimError(ValidationError):
    """A sentence in the answer has no meaningful overlap with any allowed evidence."""

    def __init__(self, sentence: str) -> None:
        super().__init__("unsupported_claim")
        self.sentence = sentence[:200]


class ValidationRetriesExhaustedError(ValidationError):
    """Every retry produced an invalid structured answer; fails stable, never silent."""

    def __init__(self, last_code: str) -> None:
        super().__init__("validation_retries_exhausted")
        self.last_code = last_code


@dataclass(frozen=True, slots=True)
class ValidatedAnswer:
    """A structured answer that has passed schema, citation and claim checks."""

    status: AnswerabilityStatus
    answer: str
    citation_ids: tuple[UUID, ...]
    attempt: int = 1


__all__ = [
    "MAX_RAW_OUTPUT_CHARACTERS",
    "MalformedOutputError",
    "UnknownCitationError",
    "UnsupportedClaimError",
    "ValidatedAnswer",
    "ValidationError",
    "ValidationRetriesExhaustedError",
]
