"""Operator-started authoritative shadow rebuild (M11-02).

A platform administrator asks for a registered embedding profile to be built
into its own, new Qdrant collection; the worker runs
``IndexBuildService.prepare`` for it. Nothing here changes what search reads:
search follows the durable embedding selection, and promoting a verified
build is a separate, explicitly approved cutover (M11-06).

Both halves re-check every precondition. The request side refuses early so an
operator gets a clear answer; the handler checks again at claim time because
the selection, the registry or Qdrant can change while the job waits.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol
from uuid import UUID, uuid4

from ragcore.application.jobs.models import (
    Job,
    JobContext,
    RetryableJobError,
    TerminalJobError,
)
from ragcore.domain.authorization import Principal
from ragcore.domain.control import Role
from ragcore.domain.models import EmbeddingProfile, EmbeddingProvider

from .models import (
    CollectionProfileLike,
    IndexBuildError,
    IndexBuildReport,
    IndexLockTimeoutError,
    IndexOperationRecord,
)
from .ports import AuthoritativeIndexSource, GoldenSmokeRunner, IndexOperationHistory

INDEX_REBUILD_OPERATION = "index_rebuild"
# A lock held by another build is the normal "try later" case; give it time.
_LOCK_BUSY_RETRY_SECONDS = 300.0
_PROVENANCE_FIELDS = (
    "embedding_profile_id",
    "profile",
    "version",
    "provider",
    "model_identifier",
    "model_digest",
    "dimensions",
    "embedding_space_id",
    "collection_name",
)


class EmbeddingProfileCatalog(Protocol):
    async def list(self) -> tuple[EmbeddingProfile, ...]: ...

    async def get(self, profile_id: UUID) -> EmbeddingProfile | None: ...


class _Selected(Protocol):
    @property
    def collection_name(self) -> str: ...


class _ResolvedSelection(Protocol):
    @property
    def selection(self) -> _Selected: ...


class ActiveSelection(Protocol):
    async def resolve_active(self) -> _ResolvedSelection: ...


class CollectionInspector(Protocol):
    async def collection_exists(self, profile: CollectionProfileLike) -> bool: ...


class RebuildJobQueue(Protocol):
    async def enqueue(
        self,
        *,
        job_id: UUID,
        workspace_id: UUID,
        operation: str,
        target_key: str,
        profile_version: str,
        payload: Mapping[str, object],
        idempotency_key: str,
        available_at: datetime,
        max_attempts: int = 3,
        trace_id: str = "",
    ) -> Job: ...


class ShadowBuilder(Protocol):
    async def prepare(
        self,
        profile: CollectionProfileLike,
        source: AuthoritativeIndexSource,
        smoke: GoldenSmokeRunner,
        *,
        provenance: Mapping[str, object] | None = None,
    ) -> IndexBuildReport: ...


CollectionFor = Callable[[EmbeddingProfile], CollectionProfileLike]
# A ModelForge candidate embeds through a pinned experiment route that only
# its shadow-migration tooling knows; the default route serves the current
# model. Until a rebuild can carry that pin, only Ollama profiles qualify.
SUPPORTED_REBUILD_PROVIDERS = frozenset({EmbeddingProvider.OLLAMA})


class IndexRebuildRefused(Exception):
    """A rebuild request that must not be queued; ``code`` is stable."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class RebuildCandidate:
    embedding_profile_id: UUID
    profile: str
    version: str
    provider: str
    model_identifier: str
    model_digest: str
    collection_name: str
    is_active: bool
    collection_exists: bool
    provider_supported: bool = True

    @property
    def can_rebuild(self) -> bool:
        return self.provider_supported and not self.is_active and not self.collection_exists


@dataclass(frozen=True, slots=True)
class RebuildOverview:
    active_collection: str | None
    candidates: tuple[RebuildCandidate, ...]
    operations: tuple[IndexOperationRecord, ...]


def rebuild_provenance(profile: EmbeddingProfile, collection_name: str) -> dict[str, object]:
    """The exact model identity a rebuild is pinned to."""

    return {
        "embedding_profile_id": str(profile.id),
        "profile": profile.profile,
        "version": profile.version,
        "provider": profile.provider.value,
        "model_identifier": profile.model_identifier,
        "model_digest": profile.model_digest,
        "dimensions": profile.dimensions,
        "embedding_space_id": (
            str(profile.embedding_space_id) if profile.embedding_space_id is not None else None
        ),
        "collection_name": collection_name,
    }


def _require_platform_admin(principal: Principal) -> None:
    if Role.PLATFORM_ADMIN not in principal.roles:
        raise IndexRebuildRefused(
            "forbidden", "Only platform administrators may build or inspect index rebuilds."
        )


class IndexRebuildService:
    """App-side use cases: show rebuild candidates and queue one rebuild."""

    def __init__(
        self,
        *,
        profiles: EmbeddingProfileCatalog,
        selection: ActiveSelection,
        collections: CollectionInspector,
        history: IndexOperationHistory,
        jobs: RebuildJobQueue,
        collection_for: CollectionFor,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._profiles = profiles
        self._selection = selection
        self._collections = collections
        self._history = history
        self._jobs = jobs
        self._collection_for = collection_for
        self._clock = clock

    async def overview(self, principal: Principal, *, limit: int = 20) -> RebuildOverview:
        _require_platform_admin(principal)
        active = await self._active_collection(required=False)
        candidates = []
        for profile in await self._profiles.list():
            collection = self._collection_for(profile)
            candidates.append(
                RebuildCandidate(
                    embedding_profile_id=profile.id,
                    profile=profile.profile,
                    version=profile.version,
                    provider=profile.provider.value,
                    model_identifier=profile.model_identifier,
                    model_digest=profile.model_digest,
                    collection_name=collection.collection_name,
                    is_active=collection.collection_name == active,
                    provider_supported=profile.provider in SUPPORTED_REBUILD_PROVIDERS,
                    collection_exists=await self._collections.collection_exists(collection),
                )
            )
        candidates.sort(key=lambda item: (item.profile, item.version))
        return RebuildOverview(
            active_collection=active,
            candidates=tuple(candidates),
            operations=await self._history.list_recent(limit),
        )

    async def request(
        self, principal: Principal, *, embedding_profile_id: UUID, request_id: UUID
    ) -> Job:
        _require_platform_admin(principal)
        profile = await self._profiles.get(embedding_profile_id)
        if profile is None:
            raise IndexRebuildRefused(
                "profile_not_found", "That embedding profile is not registered."
            )
        if profile.provider not in SUPPORTED_REBUILD_PROVIDERS:
            raise IndexRebuildRefused(
                "provider_not_supported",
                "Only Ollama profiles can be rebuilt here; ModelForge candidates use the "
                "shadow-migration tooling, which pins their experiment route.",
            )
        collection = self._collection_for(profile)
        active = await self._active_collection(required=True)
        if collection.collection_name == active:
            raise IndexRebuildRefused(
                "target_is_active",
                "This profile's collection is the one search reads; it is never rebuilt in place.",
            )
        if await self._history.in_progress(collection.alias_name, now=self._clock()) is not None:
            raise IndexRebuildRefused(
                "rebuild_in_progress",
                "Another index operation on this profile family is still running.",
            )
        if await self._collections.collection_exists(collection):
            raise IndexRebuildRefused(
                "target_collection_exists",
                "A collection for this profile version already exists. "
                "Register a new profile version to build again.",
            )
        payload = {
            **rebuild_provenance(profile, collection.collection_name),
            "requested_by": str(principal.id),
            "request_id": str(request_id),
        }
        # The workspace that owns the job is the operator's own: the queue has
        # no platform-global scope, and the rebuild itself is platform-wide.
        return await self._jobs.enqueue(
            job_id=uuid4(),
            workspace_id=principal.workspace_id,
            operation=INDEX_REBUILD_OPERATION,
            target_key=collection.collection_name,
            profile_version=profile.version,
            payload=payload,
            # One key per submitted form: a double click queues one job, a
            # fresh page can ask again after a failure was understood.
            idempotency_key=f"{INDEX_REBUILD_OPERATION}:{profile.id}:{request_id}",
            available_at=self._clock(),
            max_attempts=3,
        )

    async def _active_collection(self, *, required: bool) -> str | None:
        try:
            resolved = await self._selection.resolve_active()
        except Exception as error:
            if not required:
                return None
            raise IndexRebuildRefused(
                "selection_unavailable",
                "The active embedding selection could not be resolved; nothing was queued.",
            ) from error
        return resolved.selection.collection_name


class IndexRebuildJobHandler:
    """Worker handler for ``index_rebuild`` jobs."""

    def __init__(
        self,
        *,
        profiles: EmbeddingProfileCatalog,
        selection: ActiveSelection,
        builder: ShadowBuilder,
        source_for: Callable[[EmbeddingProfile], AuthoritativeIndexSource],
        smoke: GoldenSmokeRunner,
        collection_for: CollectionFor,
    ) -> None:
        self._profiles = profiles
        self._selection = selection
        self._builder = builder
        self._source_for = source_for
        self._smoke = smoke
        self._collection_for = collection_for

    async def __call__(self, context: JobContext) -> None:
        payload = context.job.payload
        try:
            profile_id = UUID(str(payload["embedding_profile_id"]))
        except (KeyError, ValueError) as error:
            raise TerminalJobError("index rebuild payload is malformed") from error
        profile = await self._profiles.get(profile_id)
        if profile is None:
            raise TerminalJobError("the requested embedding profile is no longer registered")
        if profile.provider not in SUPPORTED_REBUILD_PROVIDERS:
            raise TerminalJobError("this embedding provider cannot be rebuilt by this job")
        collection = self._collection_for(profile)
        expected = rebuild_provenance(profile, collection.collection_name)
        if any(payload.get(name) != expected[name] for name in _PROVENANCE_FIELDS):
            # Never build a different model than the operator approved.
            raise TerminalJobError("the embedding profile changed since the rebuild was requested")
        try:
            resolved = await self._selection.resolve_active()
        except Exception as error:
            raise RetryableJobError(
                "the active embedding selection is unavailable",
                retry_after_seconds=_LOCK_BUSY_RETRY_SECONDS,
            ) from error
        if resolved.selection.collection_name == collection.collection_name:
            raise TerminalJobError("the requested collection is now the active selection")
        provenance = {
            **expected,
            "requested_by": payload.get("requested_by"),
            "request_id": payload.get("request_id"),
            "job_id": str(context.job.id),
            "attempt": context.attempt_number,
        }
        try:
            source = self._source_for(profile)
        except Exception as error:
            # A profile its own adapter rejects will be rejected every time.
            raise TerminalJobError("no embedding adapter accepts this profile") from error
        try:
            await self._builder.prepare(collection, source, self._smoke, provenance=provenance)
        except IndexLockTimeoutError as error:
            raise RetryableJobError(
                "another index operation holds the alias lock",
                retry_after_seconds=_LOCK_BUSY_RETRY_SECONDS,
            ) from error
        except IndexBuildError as error:
            # Already compensated and recorded in the operation log; repeating
            # the same build would fail the same way.
            raise TerminalJobError(str(error)) from error


__all__ = [
    "INDEX_REBUILD_OPERATION",
    "SUPPORTED_REBUILD_PROVIDERS",
    "ActiveSelection",
    "CollectionInspector",
    "EmbeddingProfileCatalog",
    "IndexRebuildJobHandler",
    "IndexRebuildRefused",
    "IndexRebuildService",
    "RebuildCandidate",
    "RebuildJobQueue",
    "RebuildOverview",
    "rebuild_provenance",
]
