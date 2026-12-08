"""Typed, bounded Query Lab inspection values.

Every trace value is deliberately small and redaction-safe: text is always a
bounded preview (never a raw vector, never a full document), scores are
explicitly labelled as non-probabilities, and every excluded candidate keeps
a content-free reason code so an admin can see *why* a stage dropped or kept
something without re-deriving retrieval logic in the UI layer.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from uuid import UUID

MAX_QUERY_CHARS = 8000
MAX_FILTER_VALUES = 50
MAX_TRACE_CANDIDATES = 20
MAX_TEXT_PREVIEW_CHARS = 400
MAX_EXCERPT_PREVIEW_CHARS = 800
MAX_CITATIONS = 20
MAX_TIMINGS = 32

_SAFE_CODE = re.compile(r"^[a-z0-9][a-z0-9_]{0,63}$")
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
_SAFE_PROFILE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


class QueryLabApplicationError(RuntimeError):
    """Stable, content-free error safe to map at the HTTP/UI boundary."""

    def __init__(self, code: str, message: str = "query lab operation failed") -> None:
        if not _SAFE_CODE.fullmatch(code):
            raise ValueError("query lab error code must be a safe identifier")
        self.code = code
        super().__init__(message)


class CandidateBackendLabel(StrEnum):
    DENSE = "dense"
    SPARSE = "sparse"
    FUSED = "fused"
    RERANKED = "reranked"


class InclusionState(StrEnum):
    INCLUDED = "included"
    EXCLUDED = "excluded"


def _bounded_unique_strings(name: str, values: tuple[str, ...]) -> None:
    if len(values) > MAX_FILTER_VALUES or len(set(values)) != len(values):
        raise ValueError(f"{name} exceeds its uniqueness or cardinality bound")


def _bounded_unique_uuids(name: str, values: tuple[UUID, ...]) -> None:
    if len(values) > MAX_FILTER_VALUES or len(set(values)) != len(values):
        raise ValueError(f"{name} exceeds its uniqueness or cardinality bound")


def preview(text: str, limit: int) -> tuple[str, bool]:
    """Bound arbitrary retrieved text to a safe display preview."""

    if len(text) <= limit:
        return text, False
    return text[:limit], True


@dataclass(frozen=True, slots=True)
class QueryLabFilterRequest:
    """Client-requested narrowing filters; never trusted as authorization."""

    content_types: tuple[str, ...] = ()
    languages: tuple[str, ...] = ()
    source_ids: tuple[UUID, ...] = ()
    document_ids: tuple[UUID, ...] = ()
    trust_levels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _bounded_unique_strings("content_types", self.content_types)
        _bounded_unique_strings("languages", self.languages)
        _bounded_unique_uuids("source_ids", self.source_ids)
        _bounded_unique_uuids("document_ids", self.document_ids)
        _bounded_unique_strings("trust_levels", self.trust_levels)


@dataclass(frozen=True, slots=True)
class QueryLabQuery:
    """One bounded, validated Query Lab inspection request."""

    query: str
    requested_space_ids: tuple[UUID, ...] = ()
    profile: str = "hybrid-v1"
    max_results: int = 10
    filters: QueryLabFilterRequest = field(default_factory=QueryLabFilterRequest)

    def __post_init__(self) -> None:
        if not self.query.strip() or len(self.query) > MAX_QUERY_CHARS:
            raise ValueError("query is outside the bounded range")
        _bounded_unique_uuids("requested_space_ids", self.requested_space_ids)
        if not _SAFE_PROFILE.fullmatch(self.profile):
            raise ValueError("profile must be a safe identifier")
        if type(self.max_results) is not int or not 1 <= self.max_results <= 50:
            raise ValueError("max_results is outside the bounded range")


@dataclass(frozen=True, slots=True)
class EffectiveFilterTrace:
    """Requested-vs-applied authorization and filter narrowing, side by side."""

    requested_space_ids: tuple[UUID, ...]
    effective_space_ids: tuple[UUID, ...]
    denied_space_ids: tuple[UUID, ...]
    trust_required_space_ids: tuple[UUID, ...]
    requested_content_types: tuple[str, ...]
    applied_content_types: tuple[str, ...]
    requested_languages: tuple[str, ...]
    applied_languages: tuple[str, ...]
    unsupported_filter_fields: tuple[str, ...]

    def __post_init__(self) -> None:
        for uuid_field_name, uuid_values in (
            ("requested_space_ids", self.requested_space_ids),
            ("effective_space_ids", self.effective_space_ids),
            ("denied_space_ids", self.denied_space_ids),
            ("trust_required_space_ids", self.trust_required_space_ids),
        ):
            _bounded_unique_uuids(uuid_field_name, uuid_values)
        for string_field_name, string_values in (
            ("requested_content_types", self.requested_content_types),
            ("applied_content_types", self.applied_content_types),
            ("requested_languages", self.requested_languages),
            ("applied_languages", self.applied_languages),
            ("unsupported_filter_fields", self.unsupported_filter_fields),
        ):
            _bounded_unique_strings(string_field_name, string_values)


@dataclass(frozen=True, slots=True)
class CandidateTrace:
    """One redacted, bounded candidate summary for one ranking stage."""

    rank: int
    chunk_id: UUID
    document_id: UUID
    space_id: UUID
    backend: CandidateBackendLabel
    score: float
    score_label: str
    content_type: str
    trust_level: str
    language: str
    text_preview: str
    text_truncated: bool
    inclusion: InclusionState
    reason: str
    # Explainability for the fused stage: where the chunk ranked in each
    # backend, its raw backend scores, and what each backend contributed to
    # the RRF score (1 / (k + rank)); None when the chunk did not appear in
    # that backend's list. Human labels resolved from the registry when the
    # executor has a lookup; never invented.
    dense_rank: int | None = None
    dense_score: float | None = None
    sparse_rank: int | None = None
    sparse_score: float | None = None
    rrf_dense: float | None = None
    rrf_sparse: float | None = None
    document_title: str | None = None
    source_name: str | None = None
    # The immutable document version the chunk was indexed from, so a result
    # is traceable to the exact version its citation pins.
    document_version_id: UUID | None = None

    def __post_init__(self) -> None:
        if type(self.rank) is not int or self.rank < 1:
            raise ValueError("candidate trace rank must be positive")
        if not math.isfinite(self.score):
            raise ValueError("candidate trace score must be finite")
        if len(self.text_preview) > MAX_TEXT_PREVIEW_CHARS:
            raise ValueError("candidate trace preview exceeds its bound")
        if not _SAFE_CODE.fullmatch(self.reason):
            raise ValueError("candidate trace reason must be a safe identifier")
        for rank in (self.dense_rank, self.sparse_rank):
            if rank is not None and (type(rank) is not int or rank < 1):
                raise ValueError("backend ranks must be positive integers")
        for value in (self.dense_score, self.sparse_score, self.rrf_dense, self.rrf_sparse):
            if value is not None and not math.isfinite(value):
                raise ValueError("backend scores must be finite")


@dataclass(frozen=True, slots=True)
class FusionTrace:
    """Deterministic RRF fusion outcome: kept, deduped and diversity-capped.

    ``suppressed_count`` is the combined near-duplicate and per-document-cap
    suppression total; ``fuse_candidates`` applies both in one pass and does
    not report them separately, so Query Lab does not fabricate a split it
    cannot actually observe.
    """

    candidates: tuple[CandidateTrace, ...]
    suppressed_count: int

    def __post_init__(self) -> None:
        if len(self.candidates) > MAX_TRACE_CANDIDATES:
            raise ValueError("fusion trace exceeds the display bound")
        if self.suppressed_count < 0:
            raise ValueError("fusion trace suppressed_count must not be negative")


@dataclass(frozen=True, slots=True)
class RerankTrace:
    """Rerank outcome; ``degraded`` reuses fused order, never a fabricated score."""

    state: str
    degradation_code: str | None
    candidates: tuple[CandidateTrace, ...]
    elapsed_ms: float

    def __post_init__(self) -> None:
        if self.state not in {"reranked", "degraded", "skipped"}:
            raise ValueError("rerank trace state must be a recognized value")
        if len(self.candidates) > MAX_TRACE_CANDIDATES:
            raise ValueError("rerank trace exceeds the display bound")
        if not math.isfinite(self.elapsed_ms) or self.elapsed_ms < 0:
            raise ValueError("rerank trace elapsed_ms must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class ParentExpansionTrace:
    expanded_count: int
    skipped_count: int
    total_expansion_tokens: int

    def __post_init__(self) -> None:
        if self.expanded_count < 0 or self.skipped_count < 0 or self.total_expansion_tokens < 0:
            raise ValueError("parent expansion trace counts must not be negative")


@dataclass(frozen=True, slots=True)
class ContextTrace:
    token_count: int
    max_context_tokens: int
    block_count: int
    citation_ids: tuple[UUID, ...]

    def __post_init__(self) -> None:
        if self.token_count < 0 or self.max_context_tokens < 1 or self.block_count < 0:
            raise ValueError("context trace values must be within their bounds")
        _bounded_unique_uuids("citation_ids", self.citation_ids)


@dataclass(frozen=True, slots=True)
class AnswerabilityTrace:
    """A categorical classification -- never a fabricated confidence percentage."""

    status: str
    reasons: tuple[str, ...]
    evidence_count: int
    document_diversity: int
    source_independence: int
    facet_coverage_ratio: float
    thresholds_version: str

    def __post_init__(self) -> None:
        if not self.reasons:
            raise ValueError("answerability trace must include at least one reason")
        if self.evidence_count < 0 or self.document_diversity < 0 or self.source_independence < 0:
            raise ValueError("answerability trace counts must not be negative")
        if not 0.0 <= self.facet_coverage_ratio <= 1.0:
            raise ValueError("facet_coverage_ratio must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class CitationTrace:
    """One immutable, versioned citation as the final context pins it.

    ``document_version_id`` and ``excerpt_sha256`` are what make the citation
    versioned: a later document version never changes them. ``index_alias``
    and ``profile_version`` record which index and profile produced it.
    """

    id: UUID
    document_id: UUID
    document_version_id: UUID
    chunk_id: UUID
    excerpt_preview: str
    excerpt_truncated: bool
    excerpt_sha256: str
    location: Mapping[str, int | str]
    source_uri: str
    index_alias: str | None = None
    profile_version: str | None = None
    document_title: str | None = None
    source_name: str | None = None
    display: str | None = None

    def __post_init__(self) -> None:
        if len(self.excerpt_preview) > MAX_EXCERPT_PREVIEW_CHARS:
            raise ValueError("citation trace excerpt exceeds its bound")
        if not _SHA256_HEX.fullmatch(self.excerpt_sha256):
            raise ValueError("citation trace excerpt_sha256 must be a sha256 hex digest")


@dataclass(frozen=True, slots=True)
class RevisionTrace:
    """Exact model/profile/index revisions used, for reproducibility -- no secrets."""

    embedding_profile: str | None
    reranker_profile: str | None
    sparse_profile: str
    collection_alias: str | None
    answerability_thresholds_version: str


@dataclass(frozen=True, slots=True)
class QueryLabTrace:
    """The complete bounded, redacted inspection result for one query."""

    retrieval_run_id: UUID
    query: str
    profile: str
    effective_filters: EffectiveFilterTrace
    dense_candidates: tuple[CandidateTrace, ...]
    sparse_candidates: tuple[CandidateTrace, ...]
    fusion: FusionTrace
    rerank: RerankTrace
    parent_expansion: ParentExpansionTrace
    context: ContextTrace
    answerability: AnswerabilityTrace
    citations: tuple[CitationTrace, ...]
    timings_ms: Mapping[str, float]
    revisions: RevisionTrace
    degraded: bool
    degradation_codes: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.query) > MAX_QUERY_CHARS:
            raise ValueError("trace query exceeds the bounded range")
        for name, values in (
            ("dense_candidates", self.dense_candidates),
            ("sparse_candidates", self.sparse_candidates),
        ):
            if len(values) > MAX_TRACE_CANDIDATES:
                raise ValueError(f"{name} exceeds the display bound")
        if len(self.citations) > MAX_CITATIONS:
            raise ValueError("citations exceed the display bound")
        if len(self.timings_ms) > MAX_TIMINGS:
            raise ValueError("timings exceed the display bound")
        for name, value in self.timings_ms.items():
            if (
                not isinstance(name, str)
                or not _SAFE_CODE.fullmatch(name)
                or not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError("timings must be bounded non-negative numbers")
        if len(self.degradation_codes) > 16 or len(set(self.degradation_codes)) != len(
            self.degradation_codes
        ):
            raise ValueError("degradation codes exceed their bound")
        if any(not _SAFE_CODE.fullmatch(code) for code in self.degradation_codes):
            raise ValueError("degradation codes must be safe identifiers")


__all__ = [
    "MAX_CITATIONS",
    "MAX_EXCERPT_PREVIEW_CHARS",
    "MAX_FILTER_VALUES",
    "MAX_QUERY_CHARS",
    "MAX_TEXT_PREVIEW_CHARS",
    "MAX_TIMINGS",
    "MAX_TRACE_CANDIDATES",
    "AnswerabilityTrace",
    "CandidateBackendLabel",
    "CandidateTrace",
    "CitationTrace",
    "ContextTrace",
    "EffectiveFilterTrace",
    "FusionTrace",
    "InclusionState",
    "ParentExpansionTrace",
    "QueryLabApplicationError",
    "QueryLabFilterRequest",
    "QueryLabQuery",
    "QueryLabTrace",
    "RerankTrace",
    "RevisionTrace",
    "preview",
]
