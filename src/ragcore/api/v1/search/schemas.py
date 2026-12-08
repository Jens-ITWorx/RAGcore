"""Transport schemas for the versioned search API."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class TrustLevel(StrEnum):
    TRUSTED_INTERNAL = "trusted_internal"
    TRUSTED_EXTERNAL = "trusted_external"
    UNVERIFIED = "unverified"
    USER_UPLOADED = "user_uploaded"
    INTERNET = "internet"


class SearchFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content_types: list[str] | None = Field(default=None, max_length=50)
    languages: list[Annotated[str, Field(min_length=2, max_length=16)]] | None = Field(
        default=None, max_length=50
    )
    source_ids: list[UUID] | None = Field(default=None, max_length=50)
    document_ids: list[UUID] | None = Field(default=None, max_length=50)
    trust_levels: list[TrustLevel] | None = Field(default=None, max_length=50)

    @model_validator(mode="after")
    def filters_must_be_unique_and_bounded(self) -> SearchFilter:
        for name in ("content_types", "languages", "source_ids", "document_ids", "trust_levels"):
            values = getattr(self, name)
            if values is not None and (len(values) > 50 or len(set(values)) != len(values)):
                raise ValueError(f"{name} must contain at most 50 unique values")
        return self


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=8000, pattern=r".*\S.*")
    requested_space_ids: list[UUID] = Field(default_factory=list, max_length=50)
    profile: str = Field(default="hybrid-v1", pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
    max_results: int = Field(default=10, ge=1, le=50)
    filters: SearchFilter | None = None
    include_debug: bool = False

    @field_validator("query")
    @classmethod
    def query_must_contain_text(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("query must contain non-whitespace text")
        return normalized


class CitationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: UUID
    document_id: UUID
    document_version_id: UUID
    title: str
    section: str | None = None
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    line_start: int | None = Field(default=None, ge=1)
    line_end: int | None = Field(default=None, ge=1)
    excerpt: str
    excerpt_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    source_uri: str
    # Human-useful provenance resolved from the source registry (1.2.0+).
    # ``source_uri`` stays the stable machine locator; these name the source,
    # the item within it and the connector revision the cited version came
    # from, and ``display`` renders them into one line a person can read.
    source_id: UUID | None = None
    source_name: str | None = None
    source_kind: str | None = None
    locator: str | None = None
    revision: str | None = None
    display: str = ""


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
    rank: int = Field(ge=1)
    scores: SearchScores
    citation: CitationResponse


class SearchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    retrieval_run_id: UUID
    effective_space_ids: list[UUID]
    results: list[SearchResult]
    degraded: bool
    degradation_codes: list[str] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)


__all__ = [
    "CitationResponse",
    "SearchFilter",
    "SearchRequest",
    "SearchResponse",
    "SearchResult",
    "SearchScores",
    "TrustLevel",
]
