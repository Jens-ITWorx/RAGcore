"""Application services for immutable model profiles."""

from ragcore.application.models.bootstrap import (
    EmbeddingBootstrapError,
    EmbeddingBootstrapRequest,
    ensure_embedding_profile,
)
from ragcore.application.models.generation import (
    DuplicateGenerationProfileError,
    GenerationProfileNotFoundError,
    GenerationProfileRegistry,
    GenerationProfileStore,
    GenerationRegistryError,
)
from ragcore.application.models.ports import EmbeddingProfileStore
from ragcore.application.models.registry import EmbeddingProfileRegistry
from ragcore.application.models.router import (
    FailClosedProviderRouter,
    NoCompatibleProviderError,
    PolicyForbidsGenerationError,
    ProviderCandidate,
    ProviderRoutingError,
    ProviderUnavailableError,
)
from ragcore.application.models.selection import (
    ActiveEmbeddingSelectionProvider,
    EmbeddingCutoverEvidence,
    EmbeddingCutoverRejected,
    EmbeddingRollbackEvidence,
    EmbeddingSelectionConflict,
    EmbeddingSelectionIntegrityError,
    EmbeddingSelectionNotInitialized,
    EmbeddingSelectionOperationResult,
    EmbeddingSelectionResolver,
    EmbeddingSelectionService,
    EmbeddingSelectionState,
    EmbeddingSelectionUnavailable,
    EmbeddingSelectionVerificationResult,
    ResolvedEmbeddingSelection,
)

__all__ = [
    "ActiveEmbeddingSelectionProvider",
    "DuplicateGenerationProfileError",
    "EmbeddingBootstrapError",
    "EmbeddingBootstrapRequest",
    "EmbeddingCutoverEvidence",
    "EmbeddingCutoverRejected",
    "EmbeddingProfileRegistry",
    "EmbeddingProfileStore",
    "EmbeddingRollbackEvidence",
    "EmbeddingSelectionConflict",
    "EmbeddingSelectionIntegrityError",
    "EmbeddingSelectionNotInitialized",
    "EmbeddingSelectionOperationResult",
    "EmbeddingSelectionResolver",
    "EmbeddingSelectionService",
    "EmbeddingSelectionState",
    "EmbeddingSelectionUnavailable",
    "EmbeddingSelectionVerificationResult",
    "FailClosedProviderRouter",
    "GenerationProfileNotFoundError",
    "GenerationProfileRegistry",
    "GenerationProfileStore",
    "GenerationRegistryError",
    "NoCompatibleProviderError",
    "PolicyForbidsGenerationError",
    "ProviderCandidate",
    "ProviderRoutingError",
    "ProviderUnavailableError",
    "ResolvedEmbeddingSelection",
    "ensure_embedding_profile",
]
