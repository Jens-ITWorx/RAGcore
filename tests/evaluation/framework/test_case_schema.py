"""Versioned case/dataset schema validation."""

from __future__ import annotations

from uuid import uuid4

import pytest

from ragcore.evaluation import (
    AnswerabilityStatus,
    EvaluationCase,
    EvaluationDataset,
    EvaluationDatasetError,
    RetrievalRunProfile,
)


def make_case(**changes: object) -> EvaluationCase:
    value: dict[str, object] = {
        "id": "case-1",
        "question": "What is the default timeout?",
        "language": "en",
        "expected_answerability": AnswerabilityStatus.ANSWERABLE,
        "expected_document_ids": (uuid4(),),
        "expected_chunk_ids": (uuid4(),),
        "required_facts": ("the default timeout is 30 seconds",),
    }
    value.update(changes)
    return EvaluationCase(**value)


def test_valid_answerable_case_is_accepted() -> None:
    case = make_case()
    assert case.expected_answerability is AnswerabilityStatus.ANSWERABLE


def test_answerable_case_requires_expected_documents() -> None:
    with pytest.raises(EvaluationDatasetError, match="expect at least one document"):
        make_case(expected_document_ids=())


def test_answerable_case_requires_required_facts() -> None:
    with pytest.raises(EvaluationDatasetError, match="required facts"):
        make_case(required_facts=())


def test_not_answerable_case_may_have_no_expected_evidence() -> None:
    case = make_case(
        expected_answerability=AnswerabilityStatus.NOT_ANSWERABLE,
        expected_document_ids=(),
        expected_chunk_ids=(),
        required_facts=(),
    )
    assert case.expected_document_ids == ()


def test_conflicting_evidence_case_requires_two_distinct_documents() -> None:
    with pytest.raises(EvaluationDatasetError, match="two distinct documents"):
        make_case(
            expected_answerability=AnswerabilityStatus.CONFLICTING_EVIDENCE,
            expected_document_ids=(uuid4(),),
            required_facts=(),
        )

    case = make_case(
        expected_answerability=AnswerabilityStatus.CONFLICTING_EVIDENCE,
        expected_document_ids=(uuid4(), uuid4()),
        required_facts=(),
    )
    assert case.expected_answerability is AnswerabilityStatus.CONFLICTING_EVIDENCE


def test_case_id_and_language_are_validated() -> None:
    with pytest.raises(EvaluationDatasetError, match="identifier"):
        make_case(id="Not A Safe Id")
    with pytest.raises(EvaluationDatasetError, match="language"):
        make_case(language="english")


def test_case_forbids_unbounded_collections() -> None:
    with pytest.raises(EvaluationDatasetError, match="exceeds the bounded limit"):
        make_case(required_facts=tuple(f"fact {i}" for i in range(33)))


def test_dataset_requires_at_least_one_case() -> None:
    with pytest.raises(EvaluationDatasetError, match="between 1 and 500"):
        EvaluationDataset(id="empty", version="v1", cases=())


def test_dataset_rejects_duplicate_case_ids() -> None:
    with pytest.raises(EvaluationDatasetError, match="unique"):
        EvaluationDataset(id="dup", version="v1", cases=(make_case(), make_case()))


def test_dataset_id_and_version_are_validated() -> None:
    with pytest.raises(EvaluationDatasetError, match="identifier"):
        EvaluationDataset(id="Not Safe", version="v1", cases=(make_case(),))
    with pytest.raises(EvaluationDatasetError, match="identifier"):
        EvaluationDataset(id="dataset", version="Not Safe", cases=(make_case(),))


def test_run_profile_fields_are_bounded_and_non_empty() -> None:
    with pytest.raises(EvaluationDatasetError, match="embedding_profile_digest"):
        RetrievalRunProfile(
            embedding_profile_digest="",
            sparse_profile_version="v1",
            index_alias="rag_dense_x_active",
            index_collection_version="v1",
        )


def test_run_profile_allows_no_reranker() -> None:
    profile = RetrievalRunProfile(
        embedding_profile_digest="a" * 64,
        sparse_profile_version="v1",
        index_alias="rag_dense_x_active",
        index_collection_version="v1",
    )
    assert profile.reranker_profile_digest is None
