"""Application orchestration for comparing and activating retrieval profiles."""

from .models import (
    ActivationDecision,
    ActivationDecisionNotFoundError,
    ActivationRejectedError,
    AlreadyRolledBackError,
    CandidateAliasTarget,
    IncompleteEvaluationError,
    NotActivatedError,
    ProfileActivationError,
    require_complete_run,
)
from .ports import ActivationDecisionStore
from .service import ProfileActivationService

__all__ = [
    "ActivationDecision",
    "ActivationDecisionNotFoundError",
    "ActivationDecisionStore",
    "ActivationRejectedError",
    "AlreadyRolledBackError",
    "CandidateAliasTarget",
    "IncompleteEvaluationError",
    "NotActivatedError",
    "ProfileActivationError",
    "ProfileActivationService",
    "require_complete_run",
]
