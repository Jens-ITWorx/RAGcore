"""Typed request/response models mirroring RAGCore's real `/v1/{search,context,answers}`
Pydantic schemas (`ragcore.api.v1.search.schemas`, `.context.schemas`, `.answers.schemas`).

Kept in lockstep with the server by hand (this SDK is handwritten, not generated) --
field names and shapes here must match those modules exactly.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class TrustLevel(StrEnum):
    TRUSTED_INTERNAL = "trusted_internal"
    TRUSTED_EXTERNAL = "trusted_external"
    UNVERIFIED = "unverified"
    USER_UPLOADED = "user_uploaded"
    INTERNET = "internet"


class AnswerabilityStatus(StrEnum):
    ANSWERABLE = "answerable"
    PARTIALLY_ANSWERABLE = "partially_answerable"
    NOT_ANSWERABLE = "not_answerable"
    CONFLICTING_EVIDENCE = "conflicting_evidence"


class SearchFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content_types: list[str] | None = None
    languages: list[str] | None = None
    source_ids: list[UUID] | None = None
    document_ids: list[UUID] | None = None
    trust_levels: list[TrustLevel] | None = None


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: UUID
    document_id: UUID
    document_version_id: UUID
    title: str
    section: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    excerpt: str
    excerpt_sha256: str
    source_uri: str
    # Provenance presentation fields (RAGCore >= 1.2.0); optional so the client
    # still parses responses from older servers.
    source_id: UUID | None = None
    source_name: str | None = None
    source_kind: str | None = None
    locator: str | None = None
    revision: str | None = None
    display: str | None = None


class SearchScores(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dense: float | None = None
    sparse: float | None = None
    fused: float | None = None
    rerank: float | None = None


class SearchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: UUID
    parent_chunk_id: UUID | None = None
    text: str
    rank: int
    scores: SearchScores
    citation: Citation


class SearchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    retrieval_run_id: UUID
    effective_space_ids: list[UUID]
    results: list[SearchResult]
    degraded: bool
    degradation_codes: list[str] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)


class ContextBlock(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    citation_ids: list[UUID]
    token_count: int


class ContextResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    retrieval_run_id: UUID
    answerability: AnswerabilityStatus
    answerability_reasons: list[str] = Field(default_factory=list)
    blocks: list[ContextBlock] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    token_count: int
    degraded: bool = False
    degradation_reasons: list[str] = Field(default_factory=list)


class AnswerClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    citation_ids: list[UUID]


class AnswerResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer_id: UUID
    retrieval_run_id: UUID
    answerability: AnswerabilityStatus
    answer: str
    citations: list[Citation]
    claims: list[AnswerClaim]
    degraded: bool = False
    degradation_reasons: list[str] = Field(default_factory=list)


class AnswerStreamEventType(StrEnum):
    RETRIEVAL_METADATA = "retrieval_metadata"
    DONE = "done"
    ERROR = "error"


class AnswerStreamEvent(BaseModel):
    """One parsed SSE frame from a streaming `/v1/answers` call.

    `data` is the raw decoded JSON payload -- its shape depends on `type`
    (see `ragcore.api.v1.answers.service._metadata_event/_done_event/_error_event`
    for the three real shapes). Use `as_done_answer()` for a typed view of a
    `done` event rather than re-parsing `data` by hand.
    """

    model_config = ConfigDict(extra="forbid")

    type: AnswerStreamEventType
    data: dict[str, Any]

    def as_done_answer(self) -> AnswerResponse | None:
        if self.type is not AnswerStreamEventType.DONE:
            return None
        return AnswerResponse.model_validate(self.data)


__all__ = [
    "AnswerClaim",
    "AnswerResponse",
    "AnswerStreamEvent",
    "AnswerStreamEventType",
    "AnswerabilityStatus",
    "Citation",
    "ContextBlock",
    "ContextResponse",
    "SearchFilter",
    "SearchResponse",
    "SearchResult",
    "SearchScores",
    "TrustLevel",
]
