"""Compare candidate vs. baseline evaluation runs and gate/activate/rollback.

Reuses, without reimplementing, every already-validated piece: ``aggregate_metrics``
and ``evaluate_gate`` (M4-05) score and compare two stored ``EvaluationRun``s (M4-04);
``IndexBuildService`` (M3-10) performs the actual shadow-build/validate/smoke/
activate/rollback against Qdrant, including its own PostgreSQL-backed distributed
alias lock -- so concurrent activation attempts for the same alias are already
serialized by that lock, and this service adds no locking of its own.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from uuid import UUID, uuid4

from ragcore.application.indexes import (
    AuthoritativeIndexSource,
    GoldenSmokeRunner,
    IndexBuildReport,
    IndexBuildService,
    IndexBuildState,
    IndexOperationStatus,
    IndexValidationReport,
)
from ragcore.application.indexes.models import CollectionProfileLike
from ragcore.evaluation.metrics import RegressionThresholds, aggregate_metrics, evaluate_gate
from ragcore.evaluation.models import EvaluationDataset, EvaluationRun

from .models import (
    ActivationDecision,
    ActivationDecisionNotFoundError,
    ActivationRejectedError,
    CandidateAliasTarget,
    require_complete_run,
)
from .ports import ActivationDecisionStore

_NO_VALIDATION = IndexValidationReport(
    expected_count=0,
    actual_count=0,
    expected_hash="",
    actual_hash="",
    expected_sample_hash="",
    actual_sample_hash="",
    golden_smoke_passed=True,
)


def utc_now() -> datetime:
    return datetime.now(UTC)


class ProfileActivationService:
    """Gate a candidate profile's evaluation results, then activate or reject it."""

    def __init__(
        self,
        *,
        index_builder: IndexBuildService,
        decisions: ActivationDecisionStore,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._index_builder = index_builder
        self._decisions = decisions
        self._clock = clock

    async def list_recent(self, limit: int = 20) -> tuple[ActivationDecision, ...]:
        return await self._decisions.list_recent(limit)

    async def activate(
        self,
        *,
        dataset: EvaluationDataset,
        baseline_run: EvaluationRun,
        candidate_run: EvaluationRun,
        thresholds: RegressionThresholds,
        candidate_profile: CollectionProfileLike,
        source: AuthoritativeIndexSource,
        smoke: GoldenSmokeRunner,
        document_ids: Mapping[UUID, UUID] | None = None,
    ) -> ActivationDecision:
        """Score both runs, gate the candidate, and only then build/activate it.

        Raises ``IncompleteEvaluationError`` if either run does not cover every
        case in the dataset, and ``ActivationRejectedError`` (after recording a
        rejected decision) if the gate fails -- in neither case is
        ``IndexBuildService.build`` ever called, so a real Qdrant alias flip can
        only happen once a complete, passing comparison has been persisted.
        """

        require_complete_run(dataset, baseline_run)
        require_complete_run(dataset, candidate_run)
        baseline_report = aggregate_metrics(dataset, baseline_run, document_ids=document_ids)
        candidate_report = aggregate_metrics(dataset, candidate_run, document_ids=document_ids)
        gate = evaluate_gate(baseline_report, candidate_report, thresholds)

        decision_id = uuid4()
        created_at = self._clock()
        if not gate.passed:
            decision = ActivationDecision(
                id=decision_id,
                created_at=created_at,
                dataset_id=dataset.id,
                dataset_version=dataset.version,
                baseline_run_id=baseline_run.id,
                candidate_run_id=candidate_run.id,
                baseline_profile=baseline_run.run_profile,
                candidate_profile=candidate_run.run_profile,
                gate=gate,
                activated=False,
                candidate_target=None,
                index_operation_id=None,
                previous_collection=None,
            )
            await self._decisions.save(decision)
            raise ActivationRejectedError(gate)

        report = await self._index_builder.build(candidate_profile, source, smoke)
        candidate_target = CandidateAliasTarget(
            alias_name=candidate_profile.alias_name,
            collection_name=candidate_profile.collection_name,
            version=candidate_profile.version,
            model_digest=candidate_profile.model_digest,
        )
        decision = ActivationDecision(
            id=decision_id,
            created_at=created_at,
            dataset_id=dataset.id,
            dataset_version=dataset.version,
            baseline_run_id=baseline_run.id,
            candidate_run_id=candidate_run.id,
            baseline_profile=baseline_run.run_profile,
            candidate_profile=candidate_run.run_profile,
            gate=gate,
            activated=True,
            candidate_target=candidate_target,
            index_operation_id=report.operation_id,
            previous_collection=report.previous_collection,
        )
        await self._decisions.save(decision)
        return decision

    async def rollback(self, decision_id: UUID) -> ActivationDecision:
        """Restore the previous alias/collection and record the rollback.

        Reconstructs the minimal ``IndexBuildReport`` ``IndexBuildService.rollback``
        needs (it reads only ``profile.alias_name``, ``profile.collection_name``
        and ``previous_collection``) from what was persisted at activation time --
        no original build inputs (source, smoke runner) are needed to roll back.
        """

        decision = await self._decisions.get(decision_id)
        if decision is None:
            raise ActivationDecisionNotFoundError("activation decision was not found")
        rolled_back_at = self._clock()
        updated = decision.with_rollback(rolled_back_at=rolled_back_at)
        assert decision.candidate_target is not None  # guaranteed once with_rollback succeeds
        synthetic_report = IndexBuildReport(
            profile=decision.candidate_target,
            state=IndexBuildState.ACTIVE,
            previous_collection=decision.previous_collection,
            validation=_NO_VALIDATION,
            operation_id=decision.index_operation_id,  # type: ignore[arg-type]
            operation_status=IndexOperationStatus.SUCCEEDED,
        )
        await self._index_builder.rollback(synthetic_report)
        await self._decisions.mark_rolled_back(decision_id, rolled_back_at=rolled_back_at)
        return updated


__all__ = ["ProfileActivationService"]
