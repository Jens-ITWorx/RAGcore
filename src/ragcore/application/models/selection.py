"""Durable, generation-pinned selection of an embedding profile and index."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol
from uuid import UUID

from ragcore.application.models.ports import EmbeddingProfileStore
from ragcore.application.models.registry import (
    DuplicateEmbeddingProfileError,
    EmbeddingProfileRegistry,
)
from ragcore.domain.models import EmbeddingProfile, EmbeddingProvider, EmbeddingSelection


class EmbeddingSelectionError(RuntimeError):
    """Base error for durable embedding-selection resolution and mutation."""


class EmbeddingSelectionUnavailable(EmbeddingSelectionError):
    """The durable selection is missing, uninitialized, or unavailable."""


class EmbeddingSelectionNotInitialized(EmbeddingSelectionUnavailable):
    """The migrated selection sentinel exists but has not been bootstrapped."""


class EmbeddingSelectionIntegrityError(EmbeddingSelectionError):
    """Persisted selection identity no longer matches its immutable profile."""


class EmbeddingSelectionConflict(EmbeddingSelectionError):
    """A stale generation or reused operation identity conflicts with state."""


class EmbeddingCutoverRejected(EmbeddingSelectionError):
    """The requested cutover did not satisfy its evidence contract."""


@dataclass(frozen=True, slots=True)
class EmbeddingSelectionState:
    generation: int
    active: EmbeddingSelection
    previous: EmbeddingSelection | None

    def __post_init__(self) -> None:
        if self.generation < 0:
            raise ValueError("selection generation must not be negative")


@dataclass(frozen=True, slots=True)
class ResolvedEmbeddingSelection:
    """One request's immutable profile, route, collection, and generation pin."""

    generation: int
    selection: EmbeddingSelection
    profile: EmbeddingProfile


@dataclass(frozen=True, slots=True)
class EmbeddingSelectionOperationResult:
    operation_id: UUID
    generation: int
    selection: EmbeddingSelection
    replayed: bool = False
    evidence: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EmbeddingSelectionVerificationResult:
    gateway_request_ids: tuple[UUID, ...] = ()
    verified_point_count: int = 0

    def __post_init__(self) -> None:
        if self.verified_point_count < 0:
            raise ValueError("verified point count must not be negative")

    def as_dict(self) -> dict[str, object]:
        return {
            "gateway_request_ids": [str(value) for value in self.gateway_request_ids],
            "verified_point_count": self.verified_point_count,
        }


@dataclass(frozen=True, slots=True)
class EmbeddingCutoverEvidence:
    """Operator and preflight attestations required before switching selection.

    Evidence is intentionally explicit and identity-bound. The service still
    checks the target collection against Qdrant immediately before its CAS.
    """

    comparison_id: UUID
    comparison_reviewed: bool
    comparison_passed: bool
    operator_id: UUID
    approval_id: UUID
    operator_approved_impact_and_reindex: bool
    index_operation_id: UUID
    authoritative_reindex_completed: bool
    collection_identity_pins_verified: bool
    consumer_smoke_passed: bool
    candidate: EmbeddingSelection
    gateway_route_key: str | None
    gateway_embedding_space_id: UUID | None
    gateway_dimensions: int

    def validate(self, target: EmbeddingSelection) -> None:
        if any(
            value.int == 0
            for value in (
                self.comparison_id,
                self.operator_id,
                self.approval_id,
                self.index_operation_id,
            )
        ):
            raise EmbeddingCutoverRejected(
                "cutover evidence must identify comparison, operator, approval, and index"
            )
        if self.candidate != target:
            raise EmbeddingCutoverRejected("cutover evidence does not pin the candidate identity")
        if any(
            type(value) is not bool or not value
            for value in (
                self.comparison_reviewed,
                self.comparison_passed,
                self.operator_approved_impact_and_reindex,
                self.authoritative_reindex_completed,
                self.collection_identity_pins_verified,
                self.consumer_smoke_passed,
            )
        ):
            raise EmbeddingCutoverRejected("cutover evidence is incomplete or failed")
        if self.gateway_route_key != target.experiment_route_key:
            raise EmbeddingCutoverRejected("gateway route does not match the selected route pin")
        if self.gateway_embedding_space_id != target.embedding_space_id:
            raise EmbeddingCutoverRejected("gateway space does not match the selected space pin")
        if type(self.gateway_dimensions) is not int or self.gateway_dimensions != target.dimensions:
            raise EmbeddingCutoverRejected("gateway dimensions do not match the selected profile")

    def as_dict(self) -> dict[str, object]:
        return {
            "comparison_id": str(self.comparison_id),
            "comparison_reviewed": self.comparison_reviewed,
            "comparison_passed": self.comparison_passed,
            "operator_id": str(self.operator_id),
            "approval_id": str(self.approval_id),
            "operator_approved_impact_and_reindex": self.operator_approved_impact_and_reindex,
            "index_operation_id": str(self.index_operation_id),
            "authoritative_reindex_completed": self.authoritative_reindex_completed,
            "collection_identity_pins_verified": self.collection_identity_pins_verified,
            "consumer_smoke_passed": self.consumer_smoke_passed,
            "candidate": self.candidate.as_dict(),
            "gateway_route_key": self.gateway_route_key,
            "gateway_embedding_space_id": (
                str(self.gateway_embedding_space_id)
                if self.gateway_embedding_space_id is not None
                else None
            ),
            "gateway_dimensions": self.gateway_dimensions,
        }


@dataclass(frozen=True, slots=True)
class EmbeddingRollbackEvidence:
    operator_id: UUID
    approval_id: UUID
    reason: str

    def __post_init__(self) -> None:
        if self.operator_id.int == 0 or self.approval_id.int == 0:
            raise ValueError("rollback evidence must identify operator and approval")
        if not self.reason.strip() or len(self.reason) > 512:
            raise ValueError("rollback reason must be non-empty and bounded")

    def as_dict(self) -> dict[str, object]:
        return {
            "operator_id": str(self.operator_id),
            "approval_id": str(self.approval_id),
            "reason": self.reason.strip(),
        }


class EmbeddingSelectionStore(Protocol):
    async def get(self) -> EmbeddingSelectionState: ...

    async def initialize(self, selection: EmbeddingSelection) -> EmbeddingSelectionState: ...

    async def find_operation(
        self,
        operation_id: UUID,
        *,
        request_fingerprint: str,
    ) -> EmbeddingSelectionOperationResult | None: ...

    async def compare_and_swap(
        self,
        *,
        expected_generation: int,
        target: EmbeddingSelection,
        operation_id: UUID,
        action: str,
        request_fingerprint: str,
        operation_evidence: Mapping[str, object] | None = None,
    ) -> EmbeddingSelectionOperationResult: ...


class EmbeddingSelectionVerifier(Protocol):
    async def verify(
        self, selection: EmbeddingSelection, profile: EmbeddingProfile
    ) -> EmbeddingSelectionVerificationResult: ...


class ActiveEmbeddingSelectionProvider(Protocol):
    async def resolve_active(self) -> ResolvedEmbeddingSelection: ...


class EmbeddingSelectionResolver:
    """Resolve the durable selection; never fall back to the JSON active pointer."""

    def __init__(
        self,
        *,
        profiles: EmbeddingProfileStore,
        selections: EmbeddingSelectionStore,
    ) -> None:
        self._profiles = profiles
        self._selections = selections

    async def bootstrap(
        self, *, initial_experiment_route_key: str | None = None
    ) -> EmbeddingSelectionState:
        """Seed only the migration-created uninitialized sentinel, once."""

        try:
            return await self._selections.get()
        except EmbeddingSelectionNotInitialized as not_initialized:
            profile = await self._profiles.get_active()
            if profile is None:
                raise EmbeddingSelectionNotInitialized(
                    "no embedding profile is available to initialize selection"
                ) from not_initialized
            route = (
                initial_experiment_route_key
                if profile.provider is EmbeddingProvider.MODELFORGE
                else None
            )
            initial = EmbeddingSelection.from_profile(profile, experiment_route_key=route)
            return await self._selections.initialize(initial)

    async def resolve_active(self) -> ResolvedEmbeddingSelection:
        state = await self._selections.get()
        return await self.resolve_state(state)

    async def resolve_state(self, state: EmbeddingSelectionState) -> ResolvedEmbeddingSelection:
        try:
            profile = await self._profiles.get(state.active.profile_id)
        except Exception as error:
            raise EmbeddingSelectionUnavailable(
                "registered embedding profile could not be read"
            ) from error
        if profile is None:
            raise EmbeddingSelectionIntegrityError(
                "durable selection references an unregistered embedding profile"
            )
        if not state.active.matches_profile(profile):
            raise EmbeddingSelectionIntegrityError(
                "durable selection no longer matches the immutable embedding profile"
            )
        return ResolvedEmbeddingSelection(
            generation=state.generation,
            selection=state.active,
            profile=profile,
        )


class EmbeddingSelectionService(EmbeddingSelectionResolver):
    """Resolve, promote, and explicitly roll back exact profile/index pairs."""

    def __init__(
        self,
        *,
        profiles: EmbeddingProfileStore,
        selections: EmbeddingSelectionStore,
        verifier: EmbeddingSelectionVerifier,
    ) -> None:
        super().__init__(profiles=profiles, selections=selections)
        self._verifier = verifier

    async def initialize_modelforge(
        self,
        *,
        expected_generation: int,
        operation_id: UUID,
        operator_id: UUID,
        profile: EmbeddingProfile,
        experiment_route_key: str,
    ) -> EmbeddingSelectionOperationResult:
        """Register and select the first verified ModelForge profile exactly once."""

        if expected_generation != 0:
            raise EmbeddingSelectionConflict(
                "first embedding selection initialization requires generation zero"
            )
        if operation_id.int == 0 or operator_id.int == 0:
            raise ValueError("initialization operation and operator IDs must not be nil")
        if profile.provider is not EmbeddingProvider.MODELFORGE:
            raise EmbeddingCutoverRejected("first explicit selection must use ModelForge")
        if not experiment_route_key:
            raise EmbeddingCutoverRejected("an active ModelForge experiment route is required")

        target = EmbeddingSelection.from_profile(profile, experiment_route_key=experiment_route_key)
        details = {
            "operator_id": str(operator_id),
            "profile_identity": _profile_identity(profile),
        }
        request_fingerprint = selection_request_fingerprint(
            action="initialize",
            expected_generation=expected_generation,
            target=target,
            details=details,
        )

        registered = await self._profiles.get(profile.id)
        if registered is not None and registered != profile:
            raise EmbeddingSelectionIntegrityError(
                "registered embedding profile differs from the initialization request"
            )
        replay = await self._selections.find_operation(
            operation_id,
            request_fingerprint=request_fingerprint,
        )
        if replay is not None:
            if registered is None:
                raise EmbeddingSelectionIntegrityError(
                    "initialized ModelForge profile is missing from the immutable registry"
                )
            return replay

        try:
            await self._selections.get()
        except EmbeddingSelectionNotInitialized:
            pass
        else:
            raise EmbeddingSelectionConflict("durable embedding selection is already initialized")

        verification = await self._verifier.verify(target, profile)
        if not verification.gateway_request_ids:
            raise EmbeddingCutoverRejected(
                "ModelForge route probe returned no gateway request identity"
            )
        if verification.verified_point_count < 1:
            raise EmbeddingCutoverRejected(
                "RC ModelForge collection is empty or has no verified identity pins"
            )

        if registered is None:
            try:
                await EmbeddingProfileRegistry(self._profiles).register(profile)
            except (DuplicateEmbeddingProfileError, ValueError) as error:
                # Another operator process may have registered this exact immutable
                # profile between our read and write. Accept that replay only.
                registered = await self._profiles.get(profile.id)
                if registered != profile:
                    raise EmbeddingSelectionConflict(
                        "profile ID or logical revision is already registered"
                    ) from error

        return await self._selections.compare_and_swap(
            expected_generation=expected_generation,
            target=target,
            operation_id=operation_id,
            action="initialize",
            request_fingerprint=request_fingerprint,
            operation_evidence={
                **details,
                "verification": verification.as_dict(),
            },
        )

    async def promote(
        self,
        *,
        expected_generation: int,
        operation_id: UUID,
        target: EmbeddingSelection,
        evidence: EmbeddingCutoverEvidence,
    ) -> EmbeddingSelectionOperationResult:
        request_fingerprint = selection_request_fingerprint(
            action="promote",
            expected_generation=expected_generation,
            target=target,
            details=evidence.as_dict(),
        )
        replay = await self._selections.find_operation(
            operation_id,
            request_fingerprint=request_fingerprint,
        )
        if replay is not None:
            return replay
        current = await self._selections.get()
        if current.generation != expected_generation:
            raise EmbeddingSelectionConflict("embedding selection generation is stale")
        if target.provider is EmbeddingProvider.MODELFORGE and (
            current.active.provider is not EmbeddingProvider.MODELFORGE
            or current.active.experiment_route_key is None
            or target.experiment_route_key is None
            or current.active.experiment_route_key == target.experiment_route_key
        ):
            raise EmbeddingCutoverRejected(
                "ModelForge promotion requires distinct pinned current and candidate routes"
            )
        # Preserve a restorable prior identity. If the old profile has been
        # removed or changed, refuse to move the pointer and lose rollback.
        await self.resolve_state(current)
        resolved = await self.resolve_state(
            EmbeddingSelectionState(expected_generation, target, current.previous)
        )
        evidence.validate(target)
        verification = await self._verifier.verify(target, resolved.profile)
        if verification.verified_point_count < 1:
            raise EmbeddingCutoverRejected(
                "candidate collection is empty; authoritative reindex must verify "
                "at least one point"
            )
        return await self._selections.compare_and_swap(
            expected_generation=expected_generation,
            target=target,
            operation_id=operation_id,
            action="promote",
            request_fingerprint=request_fingerprint,
            operation_evidence={
                **evidence.as_dict(),
                "verification": verification.as_dict(),
            },
        )

    async def rollback(
        self,
        *,
        expected_generation: int,
        operation_id: UUID,
        evidence: EmbeddingRollbackEvidence,
    ) -> EmbeddingSelectionOperationResult:
        request_fingerprint = selection_request_fingerprint(
            action="rollback",
            expected_generation=expected_generation,
            target=None,
            details=evidence.as_dict(),
        )
        replay = await self._selections.find_operation(
            operation_id,
            request_fingerprint=request_fingerprint,
        )
        if replay is not None:
            return replay
        current = await self._selections.get()
        if current.generation != expected_generation:
            raise EmbeddingSelectionConflict("embedding selection generation is stale")
        if current.previous is None:
            raise EmbeddingCutoverRejected("there is no persisted prior selection to restore")
        previous = current.previous
        resolved = await self.resolve_state(
            EmbeddingSelectionState(expected_generation, previous, current.active)
        )
        verification = await self._verifier.verify(previous, resolved.profile)
        return await self._selections.compare_and_swap(
            expected_generation=expected_generation,
            target=previous,
            operation_id=operation_id,
            action="rollback",
            request_fingerprint=request_fingerprint,
            operation_evidence={
                **evidence.as_dict(),
                "restored_selection": previous.as_dict(),
                "verification": verification.as_dict(),
            },
        )


def selection_request_fingerprint(
    *,
    action: str,
    expected_generation: int,
    target: EmbeddingSelection | None,
    details: Mapping[str, object] | None = None,
) -> str:
    encoded = json.dumps(
        {
            "action": action,
            "expected_generation": expected_generation,
            "target": target.as_dict() if target is not None else None,
            "details": details or {},
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _profile_identity(profile: EmbeddingProfile) -> dict[str, object]:
    """Include every immutable registry field in initialization idempotency."""

    return {
        "id": str(profile.id),
        "profile": profile.profile,
        "version": profile.version,
        "provider": profile.provider.value,
        "model_identifier": profile.model_identifier,
        "model_digest": profile.model_digest,
        "dimensions": profile.dimensions,
        "context_limit": profile.context_limit,
        "tokenizer": profile.tokenizer,
        "data_policy": profile.data_policy.value,
        "timeout_seconds": profile.timeout_seconds,
        "max_batch_size": profile.max_batch_size,
        "max_retries": profile.max_retries,
        "max_input_characters": profile.max_input_characters,
        "document_prefix": profile.document_prefix,
        "query_prefix": profile.query_prefix,
        "normalization": profile.normalization.value,
        "embedding_space_id": (
            str(profile.embedding_space_id) if profile.embedding_space_id is not None else None
        ),
    }


__all__ = [
    "ActiveEmbeddingSelectionProvider",
    "EmbeddingCutoverEvidence",
    "EmbeddingCutoverRejected",
    "EmbeddingRollbackEvidence",
    "EmbeddingSelectionConflict",
    "EmbeddingSelectionError",
    "EmbeddingSelectionIntegrityError",
    "EmbeddingSelectionNotInitialized",
    "EmbeddingSelectionOperationResult",
    "EmbeddingSelectionResolver",
    "EmbeddingSelectionService",
    "EmbeddingSelectionState",
    "EmbeddingSelectionStore",
    "EmbeddingSelectionUnavailable",
    "EmbeddingSelectionVerificationResult",
    "EmbeddingSelectionVerifier",
    "ResolvedEmbeddingSelection",
]
