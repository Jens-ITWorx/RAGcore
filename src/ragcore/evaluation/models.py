"""Versioned evaluation case/dataset schema and stored run results."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Literal
from uuid import UUID

from ragcore.retrieval.context.models import AnswerabilityStatus

MAX_CASES_PER_DATASET = 500
MAX_SPACE_IDS = 32
MAX_EXPECTED_DOCUMENT_IDS = 64
MAX_EXPECTED_CHUNK_IDS = 128
MAX_REQUIRED_FACTS = 32
MAX_FORBIDDEN_CLAIMS = 32
MAX_TAGS = 16
MAX_RETRIEVED_PER_CASE = 200
_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,127}$")
_DATASET_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_LANGUAGE = re.compile(r"^[a-z]{2}(-[A-Z]{2})?$")
_MAX_TEXT = 2000
_MAX_ITEM_TEXT = 512
ReviewStatus = Literal["unreviewed", "reviewed", "approved"]


class EvaluationDatasetError(ValueError):
    """Raised when a case or dataset violates the versioned evaluation schema."""


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    """One versioned golden-retrieval/answer test case.

    Field shape matches ``evaluation/schema/case.schema.json`` exactly, so a
    JSON file loaded by ``ragcore.evaluation.loader`` and a case built
    directly in code are validated identically.
    """

    id: str
    question: str
    language: str
    expected_answerability: AnswerabilityStatus
    requested_space_ids: tuple[UUID, ...] = ()
    expected_document_ids: tuple[UUID, ...] = ()
    expected_chunk_ids: tuple[UUID, ...] = ()
    required_facts: tuple[str, ...] = ()
    forbidden_claims: tuple[str, ...] = ()
    tags: tuple[str, ...] = field(default_factory=tuple)
    label_provenance: Mapping[str, str] = field(default_factory=dict)
    critical: bool = False
    review_status: ReviewStatus = "unreviewed"

    def __post_init__(self) -> None:
        if not _ID.fullmatch(self.id):
            raise EvaluationDatasetError("case id must be a safe identifier")
        if not self.question or len(self.question) > _MAX_TEXT:
            raise EvaluationDatasetError("case question must be bounded and non-empty")
        if not _LANGUAGE.fullmatch(self.language):
            raise EvaluationDatasetError("case language must be a bounded language tag")
        try:
            object.__setattr__(
                self,
                "expected_answerability",
                self.expected_answerability
                if isinstance(self.expected_answerability, AnswerabilityStatus)
                else AnswerabilityStatus(self.expected_answerability),
            )
        except (TypeError, ValueError) as error:
            raise EvaluationDatasetError("expected_answerability is not documented") from error
        for values, limit, name in (
            (self.requested_space_ids, MAX_SPACE_IDS, "requested_space_ids"),
            (self.expected_document_ids, MAX_EXPECTED_DOCUMENT_IDS, "expected_document_ids"),
            (self.expected_chunk_ids, MAX_EXPECTED_CHUNK_IDS, "expected_chunk_ids"),
        ):
            if len(values) > limit:
                raise EvaluationDatasetError(f"{name} exceeds the bounded limit")
            if any(not isinstance(value, UUID) or value.int == 0 for value in values):
                raise EvaluationDatasetError(f"{name} must contain non-nil UUIDs")
        for text_values, text_limit, text_name in (
            (self.required_facts, MAX_REQUIRED_FACTS, "required_facts"),
            (self.forbidden_claims, MAX_FORBIDDEN_CLAIMS, "forbidden_claims"),
        ):
            if len(text_values) > text_limit:
                raise EvaluationDatasetError(f"{text_name} exceeds the bounded limit")
            if any(not value or len(value) > _MAX_ITEM_TEXT for value in text_values):
                raise EvaluationDatasetError(f"{text_name} entries must be bounded and non-empty")
        if len(self.tags) > MAX_TAGS or any(
            not tag or len(tag) > 64 for tag in self.tags
        ):
            raise EvaluationDatasetError("tags must be bounded and non-empty")
        if len(self.label_provenance) > 16 or any(
            not isinstance(key, str)
            or not key
            or len(key) > 64
            or not isinstance(value, str)
            or not value
            or len(value) > _MAX_ITEM_TEXT
            for key, value in self.label_provenance.items()
        ):
            raise EvaluationDatasetError("label provenance must be bounded string metadata")
        object.__setattr__(self, "label_provenance", MappingProxyType(dict(self.label_provenance)))
        if self.review_status not in {"unreviewed", "reviewed", "approved"}:
            raise EvaluationDatasetError("review_status is not documented")

        needs_evidence = self.expected_answerability in (
            AnswerabilityStatus.ANSWERABLE,
            AnswerabilityStatus.PARTIALLY_ANSWERABLE,
        )
        if needs_evidence and not self.expected_document_ids:
            raise EvaluationDatasetError(
                "an answerable or partially answerable case must expect at least one document"
            )
        if needs_evidence and not self.required_facts:
            raise EvaluationDatasetError(
                "an answerable or partially answerable case must state required facts"
            )
        if (
            self.expected_answerability is AnswerabilityStatus.CONFLICTING_EVIDENCE
            and len(set(self.expected_document_ids)) < 2
        ):
            raise EvaluationDatasetError(
                "a conflicting-evidence case must expect at least two distinct documents"
            )


@dataclass(frozen=True, slots=True)
class EvaluationDataset:
    """An immutable, versioned collection of evaluation cases."""

    id: str
    version: str
    cases: tuple[EvaluationCase, ...]
    description: str = ""

    def __post_init__(self) -> None:
        if not _DATASET_ID.fullmatch(self.id):
            raise EvaluationDatasetError("dataset id must be a safe identifier")
        if not _DATASET_ID.fullmatch(self.version):
            raise EvaluationDatasetError("dataset version must be a safe identifier")
        if len(self.description) > 1000:
            raise EvaluationDatasetError("dataset description exceeds the bounded limit")
        if not 1 <= len(self.cases) <= MAX_CASES_PER_DATASET:
            raise EvaluationDatasetError("dataset must contain between 1 and 500 cases")
        case_ids = [case.id for case in self.cases]
        if len(set(case_ids)) != len(case_ids):
            raise EvaluationDatasetError("dataset case ids must be unique")


@dataclass(frozen=True, slots=True)
class RetrievalRunProfile:
    """Immutable record of exactly which profiles/model/index revisions ran."""

    embedding_profile_digest: str
    sparse_profile_version: str
    index_alias: str
    index_collection_version: str
    reranker_profile_digest: str | None = None

    def __post_init__(self) -> None:
        for value, name in (
            (self.embedding_profile_digest, "embedding_profile_digest"),
            (self.sparse_profile_version, "sparse_profile_version"),
            (self.index_alias, "index_alias"),
            (self.index_collection_version, "index_collection_version"),
        ):
            if not value or len(value) > 256:
                raise EvaluationDatasetError(f"{name} must be bounded and non-empty")
        if self.reranker_profile_digest is not None and (
            not self.reranker_profile_digest or len(self.reranker_profile_digest) > 256
        ):
            raise EvaluationDatasetError("reranker_profile_digest must be bounded when present")


@dataclass(frozen=True, slots=True)
class CaseResult:
    """One case's deterministic retrieval outcome, ready for later scoring."""

    case_id: str
    retrieved_chunk_ids: tuple[UUID, ...]
    matched_expected_ids: tuple[UUID, ...]
    missing_expected_ids: tuple[UUID, ...]
    unexpected_ids: tuple[UUID, ...]

    def __post_init__(self) -> None:
        if not _ID.fullmatch(self.case_id):
            raise EvaluationDatasetError("case_id must be a safe identifier")
        if len(self.retrieved_chunk_ids) > MAX_RETRIEVED_PER_CASE:
            raise EvaluationDatasetError("retrieved_chunk_ids exceeds the bounded limit")


@dataclass(frozen=True, slots=True)
class EvaluationRun:
    """One deterministic, storable evaluation run against one dataset version."""

    id: UUID
    dataset_id: str
    dataset_version: str
    run_profile: RetrievalRunProfile
    started_at: datetime
    case_results: tuple[CaseResult, ...]

    def __post_init__(self) -> None:
        if self.id.int == 0:
            raise EvaluationDatasetError("run id must not be nil")
        if not _DATASET_ID.fullmatch(self.dataset_id):
            raise EvaluationDatasetError("dataset_id must be a safe identifier")
        if not _DATASET_ID.fullmatch(self.dataset_version):
            raise EvaluationDatasetError("dataset_version must be a safe identifier")
        if self.started_at.tzinfo is None or self.started_at.utcoffset() is None:
            raise EvaluationDatasetError("started_at must be timezone-aware")
        object.__setattr__(self, "started_at", self.started_at.astimezone(UTC))
        if not self.case_results:
            raise EvaluationDatasetError("a run must contain at least one case result")
        result_ids = [result.case_id for result in self.case_results]
        if len(set(result_ids)) != len(result_ids):
            raise EvaluationDatasetError("run case results must have unique case ids")


__all__ = [
    "MAX_CASES_PER_DATASET",
    "MAX_EXPECTED_CHUNK_IDS",
    "MAX_EXPECTED_DOCUMENT_IDS",
    "MAX_FORBIDDEN_CLAIMS",
    "MAX_REQUIRED_FACTS",
    "MAX_RETRIEVED_PER_CASE",
    "MAX_SPACE_IDS",
    "MAX_TAGS",
    "AnswerabilityStatus",
    "CaseResult",
    "EvaluationCase",
    "EvaluationDataset",
    "EvaluationDatasetError",
    "EvaluationRun",
    "RetrievalRunProfile",
]
