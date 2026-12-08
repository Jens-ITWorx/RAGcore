"""Fast unit coverage for ProfileActivationService using in-memory index stores.

Reuses the real ``IndexBuildService`` (never reimplemented), backed by
in-memory fakes for ``DerivedIndexStore``/``IndexOperationStore`` instead of
real Qdrant/Postgres -- this proves ProfileActivationService's own gating,
decision-persistence and rollback-reconstruction logic quickly and
deterministically. Slower, real-infrastructure end-to-end coverage lives in
``tests/integration/profiles``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest

from ragcore.application.indexes import (
    IndexBuildService,
    IndexOperationStatus,
    MalformedIndexPoint,
    StoredIndexPoint,
)
from ragcore.application.profiles import (
    ActivationDecisionNotFoundError,
    ActivationRejectedError,
    AlreadyRolledBackError,
    CandidateAliasTarget,
    IncompleteEvaluationError,
    ProfileActivationService,
)
from ragcore.evaluation import EvaluationCase, EvaluationDataset, EvaluationRun, RetrievalRunProfile
from ragcore.evaluation.metrics.models import RegressionThresholds
from ragcore.evaluation.models import AnswerabilityStatus, CaseResult


class InMemoryDerivedIndexStore:
    def __init__(self) -> None:
        self.aliases: dict[str, str] = {}
        self.shadows: set[str] = set()
        self.build_calls = 0
        self.rollback_calls: list[tuple[str, str | None]] = []

    async def create_shadow(self, profile: object) -> None:
        self.shadows.add(profile.collection_name)  # type: ignore[attr-defined]
        self.build_calls += 1

    async def delete_shadow(self, profile: object) -> None:
        self.shadows.discard(profile.collection_name)  # type: ignore[attr-defined]

    async def upsert_points(self, profile: object, points: Sequence[object]) -> None:
        return None

    async def delete_points(self, profile: object, point_ids: Sequence[UUID]) -> None:
        return None

    async def delete_raw_points(self, profile: object, raw_ids: Sequence[str]) -> None:
        return None

    async def count_points(self, profile: object) -> int:
        return 0

    async def list_points(
        self, profile: object
    ) -> tuple[tuple[StoredIndexPoint, ...], tuple[MalformedIndexPoint, ...]]:
        return (), ()

    async def current_alias_target(self, alias_name: str) -> str | None:
        return self.aliases.get(alias_name)

    async def activate(self, profile: object) -> None:
        self.aliases[profile.alias_name] = profile.collection_name  # type: ignore[attr-defined]

    async def rollback(self, alias_name: str, previous_collection: str | None) -> None:
        self.rollback_calls.append((alias_name, previous_collection))
        if previous_collection is None:
            self.aliases.pop(alias_name, None)
        else:
            self.aliases[alias_name] = previous_collection


class InMemoryIndexOperationStore:
    def __init__(self) -> None:
        self._rows: dict[UUID, dict[str, object]] = {}

    async def begin(
        self,
        *,
        alias_name: str,
        operation: str,
        collection_name: str,
        owner_token: str,
        now: datetime,
        lease_duration: timedelta,
    ) -> UUID | None:
        for row in self._rows.values():
            in_progress = row["status"] == IndexOperationStatus.IN_PROGRESS
            if row["alias_name"] == alias_name and in_progress:
                return None
        operation_id = uuid4()
        self._rows[operation_id] = {
            "alias_name": alias_name,
            "operation": operation,
            "collection_name": collection_name,
            "owner_token": owner_token,
            "status": IndexOperationStatus.IN_PROGRESS,
            "previous_collection": None,
        }
        return operation_id

    async def set_previous_collection(
        self,
        operation_id: UUID,
        owner_token: str,
        previous_collection: str | None,
        *,
        now: datetime,
    ) -> None:
        self._rows[operation_id]["previous_collection"] = previous_collection

    async def record_step(
        self,
        operation_id: UUID,
        owner_token: str,
        step: str,
        *,
        now: datetime,
        details: Mapping[str, object] | None = None,
    ) -> None:
        return None

    async def renew_lease(
        self,
        operation_id: UUID,
        owner_token: str,
        *,
        now: datetime,
        lease_duration: timedelta,
    ) -> bool:
        return self._rows[operation_id]["status"] == IndexOperationStatus.IN_PROGRESS

    async def finish(
        self,
        operation_id: UUID,
        owner_token: str,
        status: IndexOperationStatus,
        *,
        now: datetime,
        error_code: str | None = None,
        error_details: Mapping[str, object] | None = None,
    ) -> bool:
        self._rows[operation_id]["status"] = status
        return True


class FixtureSource:
    def __init__(self) -> None:
        pass

    async def iter_points(self, profile: object) -> AsyncIterator[object]:
        return
        yield  # pragma: no cover - makes this an async generator with zero points


class PassingSmoke:
    async def run(self, profile: object) -> None:
        return None


class InMemoryActivationDecisionStore:
    def __init__(self) -> None:
        self._decisions: dict[UUID, object] = {}

    async def save(self, decision: object) -> None:
        self._decisions[decision.id] = decision  # type: ignore[attr-defined]

    async def get(self, decision_id: UUID) -> object | None:
        return self._decisions.get(decision_id)

    async def list_recent(self, limit: int = 20) -> tuple[object, ...]:
        return tuple(self._decisions.values())[:limit]

    async def mark_rolled_back(self, decision_id: UUID, *, rolled_back_at: datetime) -> None:
        decision = self._decisions[decision_id]
        self._decisions[decision_id] = decision.with_rollback(rolled_back_at=rolled_back_at)  # type: ignore[attr-defined]


def _dataset() -> EvaluationDataset:
    case = EvaluationCase(
        id="case-1",
        question="How do I restart the payment service?",
        language="en",
        expected_answerability=AnswerabilityStatus.ANSWERABLE,
        expected_document_ids=(uuid4(),),
        expected_chunk_ids=(uuid4(),),
        required_facts=("restart via kubectl rollout restart",),
    )
    return EvaluationDataset(id="sample", version="v1", cases=(case,))


def _run_profile(version: str) -> RetrievalRunProfile:
    return RetrievalRunProfile(
        embedding_profile_digest="a" * 64,
        sparse_profile_version="technical-v1",
        index_alias="rag_dense_hybrid_active",
        index_collection_version=version,
    )


def _complete_run(dataset: EvaluationDataset, *, version: str, hit: bool = True) -> EvaluationRun:
    case = dataset.cases[0]
    retrieved = case.expected_chunk_ids if hit else ()
    return EvaluationRun(
        id=uuid4(),
        dataset_id=dataset.id,
        dataset_version=dataset.version,
        run_profile=_run_profile(version),
        started_at=datetime.now(UTC),
        case_results=(
            CaseResult(
                case_id=case.id,
                retrieved_chunk_ids=retrieved,
                matched_expected_ids=retrieved,
                missing_expected_ids=() if hit else case.expected_chunk_ids,
                unexpected_ids=(),
            ),
        ),
    )


def _incomplete_run(dataset: EvaluationDataset) -> EvaluationRun:
    return EvaluationRun(
        id=uuid4(),
        dataset_id=dataset.id,
        dataset_version=dataset.version,
        run_profile=_run_profile("v2"),
        started_at=datetime.now(UTC),
        case_results=(
            CaseResult(
                case_id="a-different-case",
                retrieved_chunk_ids=(),
                matched_expected_ids=(),
                missing_expected_ids=(),
                unexpected_ids=(),
            ),
        ),
    )


def _target() -> CandidateAliasTarget:
    return CandidateAliasTarget(
        alias_name="rag_dense_hybrid_active",
        collection_name="rag_dense_hybrid_v2",
        version="v2",
        model_digest="b" * 64,
    )


_ServiceFixture = tuple[
    ProfileActivationService, InMemoryDerivedIndexStore, InMemoryActivationDecisionStore
]


def _service() -> _ServiceFixture:
    store = InMemoryDerivedIndexStore()
    builder = IndexBuildService(store, InMemoryIndexOperationStore())
    decisions = InMemoryActivationDecisionStore()
    return ProfileActivationService(index_builder=builder, decisions=decisions), store, decisions


@pytest.mark.asyncio
async def test_incomplete_candidate_run_is_rejected_before_any_qdrant_call() -> None:
    service, store, decisions = _service()
    dataset = _dataset()
    baseline = _complete_run(dataset, version="v1")
    with pytest.raises(IncompleteEvaluationError):
        await service.activate(
            dataset=dataset,
            baseline_run=baseline,
            candidate_run=_incomplete_run(dataset),
            thresholds=RegressionThresholds(version="v1"),
            candidate_profile=_target(),
            source=FixtureSource(),
            smoke=PassingSmoke(),
        )
    assert store.build_calls == 0
    assert await decisions.list_recent() == ()


@pytest.mark.asyncio
async def test_a_regressed_candidate_is_rejected_and_recorded_without_activating() -> None:
    service, store, decisions = _service()
    dataset = _dataset()
    baseline = _complete_run(dataset, version="v1", hit=True)
    candidate = _complete_run(dataset, version="v2", hit=False)
    with pytest.raises(ActivationRejectedError) as excinfo:
        await service.activate(
            dataset=dataset,
            baseline_run=baseline,
            candidate_run=candidate,
            thresholds=RegressionThresholds(version="v1"),
            candidate_profile=_target(),
            source=FixtureSource(),
            smoke=PassingSmoke(),
        )
    assert excinfo.value.gate.passed is False
    assert store.build_calls == 0
    recorded = (await decisions.list_recent())[0]
    assert recorded.activated is False
    assert recorded.candidate_target is None


@pytest.mark.asyncio
async def test_a_passing_candidate_is_activated_and_recorded() -> None:
    service, store, decisions = _service()
    dataset = _dataset()
    baseline = _complete_run(dataset, version="v1", hit=True)
    candidate = _complete_run(dataset, version="v2", hit=True)
    decision = await service.activate(
        dataset=dataset,
        baseline_run=baseline,
        candidate_run=candidate,
        thresholds=RegressionThresholds(version="v1"),
        candidate_profile=_target(),
        source=FixtureSource(),
        smoke=PassingSmoke(),
    )
    assert decision.activated is True
    assert store.aliases["rag_dense_hybrid_active"] == "rag_dense_hybrid_v2"
    stored = await decisions.get(decision.id)
    assert stored is not None
    assert stored.index_operation_id == decision.index_operation_id


@pytest.mark.asyncio
async def test_rollback_restores_the_previous_alias_and_marks_the_decision() -> None:
    service, store, _decisions = _service()
    dataset = _dataset()
    baseline = _complete_run(dataset, version="v1", hit=True)
    candidate = _complete_run(dataset, version="v2", hit=True)
    decision = await service.activate(
        dataset=dataset,
        baseline_run=baseline,
        candidate_run=candidate,
        thresholds=RegressionThresholds(version="v1"),
        candidate_profile=_target(),
        source=FixtureSource(),
        smoke=PassingSmoke(),
    )
    assert decision.previous_collection is None  # nothing was active before this test

    rolled_back = await service.rollback(decision.id)
    assert rolled_back.rolled_back is True
    assert store.rollback_calls == [("rag_dense_hybrid_active", None)]
    assert "rag_dense_hybrid_active" not in store.aliases


@pytest.mark.asyncio
async def test_rollback_twice_is_rejected() -> None:
    service, _, _ = _service()
    dataset = _dataset()
    decision = await service.activate(
        dataset=dataset,
        baseline_run=_complete_run(dataset, version="v1", hit=True),
        candidate_run=_complete_run(dataset, version="v2", hit=True),
        thresholds=RegressionThresholds(version="v1"),
        candidate_profile=_target(),
        source=FixtureSource(),
        smoke=PassingSmoke(),
    )
    await service.rollback(decision.id)
    with pytest.raises(AlreadyRolledBackError):
        await service.rollback(decision.id)


@pytest.mark.asyncio
async def test_rollback_of_unknown_decision_is_rejected() -> None:
    service, _, _ = _service()
    with pytest.raises(ActivationDecisionNotFoundError):
        await service.rollback(uuid4())
