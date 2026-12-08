"""Transport schemas for the versioned answers API."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from ragcore.api.v1.context.schemas import ContextRequest
from ragcore.api.v1.search.schemas import CitationResponse
from ragcore.retrieval.context import AnswerabilityStatus


class AnswerRequest(ContextRequest):
    generation_profile: str = Field(
        default="answer-local-balanced-v1", pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$"
    )
    stream: bool = False


class AnswerClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    citation_ids: list[UUID] = Field(min_length=1)


class AnswerResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer_id: UUID
    retrieval_run_id: UUID
    answerability: AnswerabilityStatus
    answer: str
    citations: list[CitationResponse]
    claims: list[AnswerClaim]
    degraded: bool = False
    degradation_reasons: list[str] = Field(default_factory=list)


__all__ = ["AnswerClaim", "AnswerRequest", "AnswerResponse"]
