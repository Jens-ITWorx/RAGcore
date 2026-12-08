from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

import pytest

from ragcore.application.profiles import (
    ActivationDecision,
    AlreadyRolledBackError,
    CandidateAliasTarget,
    IncompleteEvaluationError,
    NotActivatedError,
    ProfileActivationError,
    require_complete_run,
)
from ragcore.evaluation import EvaluationCase, EvaluationDataset, EvaluationRun, RetrievalRunProfile
from ragcore.evaluation.metrics.models import GateResult, RegressionFinding, RegressionMetric
from ragcore.evaluation.models import AnswerabilityStatus, CaseResult


def _now() -> datetime:
    return datetime.now(UTC)


def _run_profile(index_version: str = "v1") -> RetrievalRunProfile:
    return RetrievalRunProfile(
        embedding_profile_digest="a" * 64,
        sparse_profile_version="technical-v1",
        index_alias="rag_dense_hybrid_active",
        index_collection_version=index_version,
    )


def _passing_gate() -> GateResult:
    return GateResult(thresholds_version="v1", passed=True, regressions=())


def _target() -> CandidateAliasTarget:
    return CandidateAliasTarget(
        alias_name="rag_dense_hybrid_active",
        collection_name="rag_dense_hybrid_v2",
        version="v2",
        model_digest="b" * 64,
    )


def _decision(**overrides: object) -> ActivationDecision:
    values: dict[str, object] = {
        "id": uuid4(),
        "created_at": _now(),
        "dataset_id": "sample",
        "dataset_version": "v1",
        "baseline_run_id": uuid4(),
        "candidate_run_id": uuid4(),
        "baseline_profile": _run_profile("v1"),
        "candidate_profile": _run_profile("v2"),
        "gate": _passing_gate(),
        "activated": True,
        "candidate_target": _target(),
        "index_operation_id": uuid4(),
        "previous_collection": "rag_dense_hybrid_v1",
    }
    values.update(overrides)
    return ActivationDecision(**values)


def test_candidate_alias_target_rejects_unsafe_identifiers() -> None:
    with pytest.raises(ProfileActivationError):
        CandidateAliasTarget(
            alias_name="not a safe id!", collection_name="c", version="v1", model_digest="d"
        )


def test_activated_decision_requires_candidate_target_and_operation_id() -> None:
    with pytest.raises(ProfileActivationError):
        _decision(candidate_target=None)
    with pytest.raises(ProfileActivationError):
        _decision(index_operation_id=None)


def test_rejected_decision_must_not_carry_activation_fields() -> None:
    with pytest.raises(ProfileActivationError):
        _decision(activated=False, gate=_failing_gate())


def _failing_gate() -> GateResult:
    return GateResult(
        thresholds_version="v1",
        passed=False,
        regressions=(
            RegressionFinding(
                metric=RegressionMetric.RECALL_AT_5,
                tag=None,
                baseline_value=0.9,
                candidate_value=0.5,
                delta=-0.4,
            ),
        ),
    )


def test_failed_gate_can_never_be_recorded_as_activated() -> None:
    with pytest.raises(ProfileActivationError):
        _decision(gate=_failing_gate(), activated=True)


def test_rollback_requires_an_activated_decision() -> None:
    rejected = _decision(
        activated=False, gate=_failing_gate(), candidate_target=None, index_operation_id=None
    )
    with pytest.raises(NotActivatedError):
        rejected.with_rollback(rolled_back_at=_now())


def test_rollback_cannot_happen_twice() -> None:
    decision = _decision()
    rolled_back = decision.with_rollback(rolled_back_at=_now())
    assert rolled_back.rolled_back is True
    with pytest.raises(AlreadyRolledBackError):
        rolled_back.with_rollback(rolled_back_at=_now())


def _dataset() -> EvaluationDataset:
    case = EvaluationCase(
        id="case-1",
        question="What restarts the payment service?",
        language="en",
        expected_answerability=AnswerabilityStatus.ANSWERABLE,
        expected_document_ids=(uuid4(),),
        expected_chunk_ids=(uuid4(),),
        required_facts=("restart via kubectl rollout restart",),
    )
    return EvaluationDataset(id="sample", version="v1", cases=(case,))


def _run(dataset: EvaluationDataset, *, cover_all: bool = True) -> EvaluationRun:
    case_results = tuple(
        CaseResult(
            case_id=case.id,
            retrieved_chunk_ids=case.expected_chunk_ids,
            matched_expected_ids=case.expected_chunk_ids,
            missing_expected_ids=(),
            unexpected_ids=(),
        )
        for case in dataset.cases
    )
    if not cover_all:
        case_results = case_results[:0]
    return EvaluationRun(
        id=uuid4(),
        dataset_id=dataset.id,
        dataset_version=dataset.version,
        run_profile=_run_profile(),
        started_at=_now(),
        case_results=case_results or (
            CaseResult(
                case_id="unrelated-case",
                retrieved_chunk_ids=(),
                matched_expected_ids=(),
                missing_expected_ids=(),
                unexpected_ids=(),
            ),
        ),
    )


def test_require_complete_run_accepts_full_coverage() -> None:
    dataset = _dataset()
    require_complete_run(dataset, _run(dataset))


def test_require_complete_run_rejects_partial_coverage() -> None:
    dataset = _dataset()
    with pytest.raises(IncompleteEvaluationError):
        require_complete_run(dataset, _run(dataset, cover_all=False))


def test_require_complete_run_rejects_wrong_dataset_version() -> None:
    dataset = _dataset()
    run = _run(dataset)
    other_dataset = EvaluationDataset(id="sample", version="v2", cases=dataset.cases)
    with pytest.raises(IncompleteEvaluationError):
        require_complete_run(other_dataset, run)
