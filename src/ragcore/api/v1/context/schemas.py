"""Transport schemas for the versioned context API."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from ragcore.api.v1.search.schemas import CitationResponse, SearchRequest
from ragcore.retrieval.context import AnswerabilityStatus


class ContextRequest(SearchRequest):
    max_context_tokens: int = Field(default=8000, ge=256, le=64000)


class ContextBlockResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    citation_ids: list[UUID] = Field(min_length=1)
    token_count: int = Field(ge=1)


class ContextResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    retrieval_run_id: UUID
    answerability: AnswerabilityStatus
    answerability_reasons: list[str] = Field(default_factory=list)
    blocks: list[ContextBlockResponse] = Field(default_factory=list)
    citations: list[CitationResponse] = Field(default_factory=list)
    token_count: int = Field(ge=0)
    degraded: bool = False
    degradation_reasons: list[str] = Field(default_factory=list)


__all__ = [
    "ContextBlockResponse",
    "ContextRequest",
    "ContextResponse",
]
