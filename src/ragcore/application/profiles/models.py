"""Typed profile-comparison and activation-decision values.

An ``ActivationDecision`` is the immutable audit record of one comparison: it
always names both the baseline and candidate ``RetrievalRunProfile``, the
``GateResult`` that was computed, and -- only when the gate passed and a real
Qdrant activation happened -- enough concrete alias/collection identity to
roll that activation back later without needing the original build inputs
again.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from uuid import UUID

from ragcore.evaluation.metrics.models import GateResult
from ragcore.evaluation.models import EvaluationDataset, EvaluationRun, RetrievalRunProfile

_IDENTIFIER = re.compile(r"^[a-z0-9][a-z0-9_-]{0,127}$")


class ProfileActivationError(RuntimeError):
    """Base error for the profile comparison/activation workflow."""


class IncompleteEvaluationError(ProfileActivationError):
    """Raised when a run does not cover every case in its dataset version."""


class ActivationRejectedError(ProfileActivationError):
    """Raised when the activation gate fails; carries the computed ``GateResult``."""

    def __init__(self, gate: GateResult) -> None:
        super().__init__("candidate profile failed the activation gate")
        self.gate = gate


class ActivationDecisionNotFoundError(ProfileActivationError):
    """Raised when a rollback names a decision id that was never recorded."""


class NotActivatedError(ProfileActivationError):
    """Raised when a rollback is requested for a decision that was never activated."""


class AlreadyRolledBackError(ProfileActivationError):
    """Raised when a rollback is requested for an already-rolled-back decision."""


def require_complete_run(dataset: EvaluationDataset, run: EvaluationRun) -> None:
    """Reject a run that does not belong to, or does not fully cover, the dataset."""

    if run.dataset_id != dataset.id or run.dataset_version != dataset.version:
        raise IncompleteEvaluationError("run does not belong to the given dataset version")
    dataset_case_ids = {case.id for case in dataset.cases}
    run_case_ids = {result.case_id for result in run.case_results}
    missing = dataset_case_ids - run_case_ids
    if missing:
        raise IncompleteEvaluationError(
            f"run is missing {len(missing)} of {len(dataset_case_ids)} dataset cases"
        )


@dataclass(frozen=True, slots=True)
class CandidateAliasTarget:
    """The minimal concrete Qdrant identity needed to build, activate and roll back.

    Deliberately satisfies ``ragcore.application.indexes.models.CollectionProfileLike``
    structurally (``alias_name``/``collection_name``/``version``/``model_digest``) so
    it can be passed directly to ``IndexBuildService.build()`` -- no separate,
    duplicated profile object is needed for persistence versus for the build call.
    """

    alias_name: str
    collection_name: str
    version: str
    model_digest: str

    def __post_init__(self) -> None:
        for value, name in (
            (self.alias_name, "alias_name"),
            (self.collection_name, "collection_name"),
        ):
            if not _IDENTIFIER.fullmatch(value):
                raise ProfileActivationError(f"{name} must be a safe identifier")
        if not self.version or len(self.version) > 128:
            raise ProfileActivationError("version must be bounded and non-empty")
        if not self.model_digest or len(self.model_digest) > 128:
            raise ProfileActivationError("model_digest must be bounded and non-empty")


@dataclass(frozen=True, slots=True)
class ActivationDecision:
    """One immutable comparison/activation audit record."""

    id: UUID
    created_at: datetime
    dataset_id: str
    dataset_version: str
    baseline_run_id: UUID
    candidate_run_id: UUID
    baseline_profile: RetrievalRunProfile
    candidate_profile: RetrievalRunProfile
    gate: GateResult
    activated: bool
    candidate_target: CandidateAliasTarget | None
    index_operation_id: UUID | None
    previous_collection: str | None
    rolled_back: bool = False
    rolled_back_at: datetime | None = None

    def __post_init__(self) -> None:
        if self.id.int == 0:
            raise ProfileActivationError("decision id must not be nil")
        if self.baseline_run_id.int == 0 or self.candidate_run_id.int == 0:
            raise ProfileActivationError("run ids must not be nil")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ProfileActivationError("created_at must be timezone-aware")
        object.__setattr__(self, "created_at", self.created_at.astimezone(UTC))
        if not self.gate.passed and self.activated:
            raise ProfileActivationError("a failed gate must never be recorded as activated")
        if self.activated and self.candidate_target is None:
            raise ProfileActivationError("an activated decision must record its candidate target")
        if self.activated and self.index_operation_id is None:
            raise ProfileActivationError(
                "an activated decision must record its index operation id"
            )
        if not self.activated and (
            self.candidate_target is not None or self.index_operation_id is not None
        ):
            raise ProfileActivationError(
                "a rejected decision must not record activation-only fields"
            )
        if not self.activated and self.rolled_back:
            raise ProfileActivationError("a rejected decision cannot be rolled back")
        if self.rolled_back and self.rolled_back_at is None:
            raise ProfileActivationError("a rolled-back decision must record when")
        if self.rolled_back_at is not None:
            if self.rolled_back_at.tzinfo is None or self.rolled_back_at.utcoffset() is None:
                raise ProfileActivationError("rolled_back_at must be timezone-aware")
            object.__setattr__(self, "rolled_back_at", self.rolled_back_at.astimezone(UTC))

    def with_rollback(self, *, rolled_back_at: datetime) -> ActivationDecision:
        if not self.activated:
            raise NotActivatedError("only an activated decision can be rolled back")
        if self.rolled_back:
            raise AlreadyRolledBackError("this decision has already been rolled back")
        return replace(self, rolled_back=True, rolled_back_at=rolled_back_at)


__all__ = [
    "ActivationDecision",
    "ActivationDecisionNotFoundError",
    "ActivationRejectedError",
    "AlreadyRolledBackError",
    "CandidateAliasTarget",
    "IncompleteEvaluationError",
    "NotActivatedError",
    "ProfileActivationError",
    "require_complete_run",
]
