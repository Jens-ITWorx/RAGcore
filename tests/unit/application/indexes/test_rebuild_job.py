"""Operator-started authoritative rebuild: request validation and the worker job.

The request side runs in the app (a platform administrator presses "Build");
the handler runs in the worker. Both re-check every precondition, because the
world can change between the click and the claim: the selected profile can be
switched, a collection can appear, a profile can be re-registered.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest

from ragcore.application.indexes import (
    IndexBuildError,
    IndexBuildReport,
    IndexBuildState,
    IndexLockTimeoutError,
    IndexOperationRecord,
    IndexOperationStatus,
    IndexValidationReport,
)
from ragcore.application.indexes.rebuild_job import (
    INDEX_REBUILD_OPERATION,
    IndexRebuildJobHandler,
    IndexRebuildRefused,
    IndexRebuildService,
)
from ragcore.application.jobs.models import (
    Job,
    JobContext,
    RetryableJobError,
    TerminalJobError,
)
from ragcore.domain.authorization import Principal, PrincipalType
from ragcore.domain.control import DataPolicy, Role
from ragcore.domain.models import EmbeddingProfile, EmbeddingProvider

WORKSPACE_ID = uuid4()
NOW = datetime(2026, 10, 22, 12, tzinfo=UTC)


def _profile(version: str, digest: str = "a") -> EmbeddingProfile:
    return EmbeddingProfile(
        id=uuid4(),
        profile="hybrid",
        version=version,
        provider=EmbeddingProvider.OLLAMA,
        model_identifier="nomic-embed-text:v1.5",
        model_digest=digest * 64,
        dimensions=4,
        context_limit=2048,
        tokenizer="cl100k",
        data_policy=DataPolicy.LOCAL_ONLY,
    )


ACTIVE = _profile("v1")
CANDIDATE = _profile("v2", "b")


def _principal(role: Role = Role.PLATFORM_ADMIN) -> Principal:
    return Principal(uuid4(), WORKSPACE_ID, PrincipalType.HUMAN, frozenset({role}))


@dataclass(frozen=True)
class Collection:
    collection_name: str
    alias_name: str
    version: str
    model_digest: str
    embedding_space_id: UUID | None = None


def _collection(profile: EmbeddingProfile) -> Collection:
    return Collection(
        collection_name=f"rag_dense_{profile.profile}_{profile.version}",
        alias_name=f"rag_dense_{profile.profile}_active",
        version=profile.version,
        model_digest=profile.model_digest,
    )


class Profiles:
    def __init__(self, *profiles: EmbeddingProfile) -> None:
        self.items = {profile.id: profile for profile in profiles}

    async def list(self) -> tuple[EmbeddingProfile, ...]:
        return tuple(self.items.values())

    async def get(self, profile_id: UUID) -> EmbeddingProfile | None:
        return self.items.get(profile_id)


@dataclass(frozen=True)
class _Selection:
    collection_name: str


@dataclass(frozen=True)
class _Resolved:
    selection: _Selection
    profile: EmbeddingProfile
    generation: int = 1


class Selection:
    def __init__(self, active: EmbeddingProfile | None = ACTIVE) -> None:
        self.active = active

    async def resolve_active(self) -> _Resolved:
        if self.active is None:
            raise RuntimeError("no durable selection")
        return _Resolved(_Selection(_collection(self.active).collection_name), self.active)


class Collections:
    def __init__(self, *existing: str) -> None:
        self.existing = set(existing)

    async def collection_exists(self, profile: Collection) -> bool:
        return profile.collection_name in self.existing


class History:
    def __init__(self, *records: IndexOperationRecord) -> None:
        self.records = records

    async def list_recent(self, limit: int = 20) -> tuple[IndexOperationRecord, ...]:
        return self.records[:limit]

    async def in_progress(self, alias_name: str, *, now: datetime) -> IndexOperationRecord | None:
        for record in self.records:
            if (
                record.alias_name == alias_name
                and record.status is IndexOperationStatus.IN_PROGRESS
            ):
                return record
        return None


class Jobs:
    def __init__(self) -> None:
        self.enqueued: list[dict[str, object]] = []

    async def enqueue(self, **values: object) -> Job:
        self.enqueued.append(values)
        return Job(
            id=values["job_id"],  # type: ignore[arg-type]
            workspace_id=values["workspace_id"],  # type: ignore[arg-type]
            job_key=values["idempotency_key"],  # type: ignore[arg-type]
            operation=values["operation"],  # type: ignore[arg-type]
            target_key=values["target_key"],  # type: ignore[arg-type]
            profile_version=values["profile_version"],  # type: ignore[arg-type]
            payload=values["payload"],  # type: ignore[arg-type]
            available_at=values["available_at"],  # type: ignore[arg-type]
        )


def _record(status: IndexOperationStatus, collection: str = "rag_dense_hybrid_v2"):
    return IndexOperationRecord(
        id=uuid4(),
        alias_name="rag_dense_hybrid_active",
        operation="prepare",
        collection_name=collection,
        status=status,
        previous_collection="rag_dense_hybrid_v1",
        steps=(),
        started_at=NOW,
        finished_at=None,
        error_code=None,
    )


def _service(
    *,
    profiles: Profiles | None = None,
    selection: Selection | None = None,
    collections: Collections | None = None,
    history: History | None = None,
    jobs: Jobs | None = None,
) -> tuple[IndexRebuildService, Jobs]:
    jobs = jobs or Jobs()
    service = IndexRebuildService(
        profiles=profiles or Profiles(ACTIVE, CANDIDATE),
        selection=selection or Selection(),
        collections=collections or Collections(_collection(ACTIVE).collection_name),
        history=history or History(),
        jobs=jobs,  # type: ignore[arg-type]
        collection_for=_collection,
        clock=lambda: NOW,
    )
    return service, jobs


# --- request ---------------------------------------------------------------------


async def test_platform_admin_queues_one_rebuild_with_exact_provenance() -> None:
    service, jobs = _service()
    principal = _principal()
    request_id = uuid4()
    job = await service.request(principal, embedding_profile_id=CANDIDATE.id, request_id=request_id)

    assert job.operation == INDEX_REBUILD_OPERATION
    [values] = jobs.enqueued
    assert values["workspace_id"] == WORKSPACE_ID
    assert values["target_key"] == "rag_dense_hybrid_v2"
    assert values["profile_version"] == "v2"
    assert values["idempotency_key"] == f"index_rebuild:{CANDIDATE.id}:{request_id}"
    assert values["max_attempts"] == 3
    assert values["payload"] == {
        "embedding_profile_id": str(CANDIDATE.id),
        "profile": "hybrid",
        "version": "v2",
        "provider": "ollama",
        "model_identifier": "nomic-embed-text:v1.5",
        "model_digest": "b" * 64,
        "dimensions": 4,
        "embedding_space_id": None,
        "collection_name": "rag_dense_hybrid_v2",
        "requested_by": str(principal.id),
        "request_id": str(request_id),
    }


@pytest.mark.parametrize("role", [Role.WORKSPACE_ADMIN, Role.SPACE_MANAGER, Role.VIEWER])
async def test_only_platform_administrators_may_request_a_rebuild(role: Role) -> None:
    service, jobs = _service()
    with pytest.raises(IndexRebuildRefused) as refused:
        await service.request(
            _principal(role), embedding_profile_id=CANDIDATE.id, request_id=uuid4()
        )
    assert refused.value.code == "forbidden"
    assert jobs.enqueued == []
    with pytest.raises(IndexRebuildRefused):
        await service.overview(_principal(role))


async def test_an_unknown_profile_is_refused() -> None:
    service, jobs = _service()
    with pytest.raises(IndexRebuildRefused) as refused:
        await service.request(_principal(), embedding_profile_id=uuid4(), request_id=uuid4())
    assert refused.value.code == "profile_not_found"
    assert jobs.enqueued == []


async def test_the_collection_search_reads_is_never_rebuilt() -> None:
    service, jobs = _service(collections=Collections())
    with pytest.raises(IndexRebuildRefused) as refused:
        await service.request(_principal(), embedding_profile_id=ACTIVE.id, request_id=uuid4())
    assert refused.value.code == "target_is_active"
    assert jobs.enqueued == []


async def test_an_existing_target_collection_is_refused() -> None:
    service, jobs = _service(collections=Collections("rag_dense_hybrid_v1", "rag_dense_hybrid_v2"))
    with pytest.raises(IndexRebuildRefused) as refused:
        await service.request(_principal(), embedding_profile_id=CANDIDATE.id, request_id=uuid4())
    assert refused.value.code == "target_collection_exists"
    assert jobs.enqueued == []


async def test_a_running_operation_on_the_alias_is_a_conflict() -> None:
    service, jobs = _service(history=History(_record(IndexOperationStatus.IN_PROGRESS, "x")))
    with pytest.raises(IndexRebuildRefused) as refused:
        await service.request(_principal(), embedding_profile_id=CANDIDATE.id, request_id=uuid4())
    assert refused.value.code == "rebuild_in_progress"
    assert jobs.enqueued == []


async def test_without_a_durable_selection_nothing_is_queued() -> None:
    service, jobs = _service(selection=Selection(active=None))
    with pytest.raises(IndexRebuildRefused) as refused:
        await service.request(_principal(), embedding_profile_id=CANDIDATE.id, request_id=uuid4())
    assert refused.value.code == "selection_unavailable"
    assert jobs.enqueued == []


async def test_overview_marks_the_active_profile_and_existing_collections() -> None:
    history = History(_record(IndexOperationStatus.FAILED_COMPENSATED))
    service, _ = _service(history=history)
    overview = await service.overview(_principal())
    assert overview.active_collection == "rag_dense_hybrid_v1"
    by_version = {candidate.version: candidate for candidate in overview.candidates}
    assert by_version["v1"].is_active and not by_version["v1"].can_rebuild
    assert by_version["v2"].can_rebuild and not by_version["v2"].collection_exists
    assert overview.operations == history.records


# --- worker handler ---------------------------------------------------------------


class Builder:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[object, object, dict[str, object]]] = []

    async def prepare(self, profile, source, smoke, *, provenance=None) -> IndexBuildReport:
        self.calls.append((profile, source, dict(provenance or {})))
        if self.error is not None:
            raise self.error
        return IndexBuildReport(
            profile=profile,
            state=IndexBuildState.READY,
            previous_collection="rag_dense_hybrid_v1",
            validation=IndexValidationReport(
                expected_count=1,
                actual_count=1,
                expected_hash="h",
                actual_hash="h",
                expected_sample_hash="s",
                actual_sample_hash="s",
                golden_smoke_passed=True,
            ),
            operation_id=uuid4(),
            operation_status=IndexOperationStatus.SUCCEEDED,
        )


async def _context(payload: dict[str, object]) -> JobContext:
    job = Job(
        id=uuid4(),
        workspace_id=WORKSPACE_ID,
        job_key="k",
        operation=INDEX_REBUILD_OPERATION,
        target_key="demo",
        profile_version="v2",
        payload=payload,
        available_at=NOW,
    )
    return JobContext(job=job, attempt_number=1, idempotency_key="k", cancellation=asyncio.Event())


async def _queued_payload() -> dict[str, object]:
    service, jobs = _service()
    await service.request(_principal(), embedding_profile_id=CANDIDATE.id, request_id=uuid4())
    return dict(jobs.enqueued[0]["payload"])  # type: ignore[arg-type]


def _handler(
    builder: Builder,
    *,
    profiles: Profiles | None = None,
    selection: Selection | None = None,
) -> tuple[IndexRebuildJobHandler, list[EmbeddingProfile]]:
    sources: list[EmbeddingProfile] = []

    def source_for(profile: EmbeddingProfile) -> object:
        sources.append(profile)
        return object()

    return (
        IndexRebuildJobHandler(
            profiles=profiles or Profiles(ACTIVE, CANDIDATE),
            selection=selection or Selection(),
            builder=builder,  # type: ignore[arg-type]
            source_for=source_for,  # type: ignore[arg-type]
            smoke=object(),  # type: ignore[arg-type]
            collection_for=_collection,
        ),
        sources,
    )


async def test_handler_builds_the_requested_profile_with_provenance() -> None:
    builder = Builder()
    handler, sources = _handler(builder)
    payload = await _queued_payload()
    await handler(await _context(payload))
    [(collection, _, provenance)] = builder.calls
    assert collection.collection_name == "rag_dense_hybrid_v2"  # type: ignore[attr-defined]
    assert sources == [CANDIDATE]
    assert provenance["embedding_profile_id"] == str(CANDIDATE.id)
    assert provenance["model_digest"] == "b" * 64
    assert provenance["requested_by"] == payload["requested_by"]
    assert provenance["job_id"]


async def test_handler_refuses_a_profile_that_changed_since_the_request() -> None:
    payload = await _queued_payload()
    changed = replace(CANDIDATE, model_digest="c" * 64)
    builder = Builder()
    handler, _ = _handler(builder, profiles=Profiles(ACTIVE, changed))
    with pytest.raises(TerminalJobError):
        await handler(await _context(payload))
    assert builder.calls == []


async def test_handler_refuses_a_target_that_became_active() -> None:
    payload = await _queued_payload()
    builder = Builder()
    handler, _ = _handler(builder, selection=Selection(active=CANDIDATE))
    with pytest.raises(TerminalJobError):
        await handler(await _context(payload))
    assert builder.calls == []


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"embedding_profile_id": "not-a-uuid"},
        {"embedding_profile_id": str(uuid4()), "model_digest": "b" * 64},
    ],
)
async def test_handler_rejects_a_malformed_or_unknown_payload(payload: dict[str, object]) -> None:
    builder = Builder()
    handler, _ = _handler(builder)
    with pytest.raises(TerminalJobError):
        await handler(await _context(payload))
    assert builder.calls == []


async def test_a_busy_alias_lock_is_retried_later() -> None:
    handler, _ = _handler(Builder(IndexLockTimeoutError("busy")))
    with pytest.raises(RetryableJobError):
        await handler(await _context(await _queued_payload()))


async def test_a_failed_build_is_terminal() -> None:
    handler, _ = _handler(Builder(IndexBuildError("shadow collection validation failed")))
    with pytest.raises(TerminalJobError):
        await handler(await _context(await _queued_payload()))


async def test_modelforge_profiles_are_refused_until_their_route_can_be_pinned() -> None:
    modelforge = replace(
        CANDIDATE, provider=EmbeddingProvider.MODELFORGE, embedding_space_id=uuid4()
    )
    service, jobs = _service(profiles=Profiles(ACTIVE, modelforge))
    with pytest.raises(IndexRebuildRefused) as refused:
        await service.request(_principal(), embedding_profile_id=modelforge.id, request_id=uuid4())
    assert refused.value.code == "provider_not_supported"
    assert jobs.enqueued == []
    overview = await service.overview(_principal())
    assert not {c.version: c for c in overview.candidates}["v2"].can_rebuild


async def test_handler_refuses_a_modelforge_profile() -> None:
    payload = await _queued_payload()
    modelforge = replace(
        CANDIDATE, provider=EmbeddingProvider.MODELFORGE, embedding_space_id=uuid4()
    )
    builder = Builder()
    handler, _ = _handler(builder, profiles=Profiles(ACTIVE, modelforge))
    with pytest.raises(TerminalJobError):
        await handler(await _context(payload))
    assert builder.calls == []


async def test_an_adapter_that_rejects_the_profile_is_terminal() -> None:
    builder = Builder()

    def broken(profile: EmbeddingProfile) -> object:
        raise ValueError("capability mismatch")

    handler = IndexRebuildJobHandler(
        profiles=Profiles(ACTIVE, CANDIDATE),
        selection=Selection(),
        builder=builder,  # type: ignore[arg-type]
        source_for=broken,  # type: ignore[arg-type]
        smoke=object(),  # type: ignore[arg-type]
        collection_for=_collection,
    )
    with pytest.raises(TerminalJobError):
        await handler(await _context(await _queued_payload()))
    assert builder.calls == []
