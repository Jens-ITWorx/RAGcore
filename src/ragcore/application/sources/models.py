"""Persistent source registry records.

A ``SourceRecord`` is the registry's view of one source: identity, the
knowledge space it feeds, its connector kind, operator status, a secret-free
configuration mapping, and sync bookkeeping. Domain ``Source``/``*SourceConfig``
value objects remain the typed connector contracts; the registry stores the
JSON-safe projection of them so the Control Plane and the worker share one
persisted truth about which sources exist and how their last sync went.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import StrEnum
from uuid import UUID

from ragcore.domain.sources import ConnectorKind, SourceSyncState, upload_source_id

_SECRET_KEY = re.compile(
    r"(?:secret|token|password|passwd|api[_-]?key|authorization|credential)", re.I
)
_NAME_MAX = 120
# Five minutes is the floor: a connector scan walks a whole tree or a whole
# repository, and anything tighter would spend the worker on rediscovering
# content that has not changed. Thirty days is the ceiling -- past that, "it
# syncs periodically" stops being a true description of the source.
_MIN_SYNC_INTERVAL_SECONDS = 300
_MAX_SYNC_INTERVAL_SECONDS = 30 * 24 * 3600
UPLOADS_SOURCE_NAME = "Uploads"


class SourceStatus(StrEnum):
    ACTIVE = "active"
    PAUSED = "paused"
    DELETED = "deleted"


class SourceSyncOutcome(StrEnum):
    """What one reconciliation run actually achieved.

    Discovery finishing is not the same thing as the discovered content being
    searchable: ingestion happens in child jobs the run only *enqueues*. A run
    therefore ends ``AWAITING_INGEST`` while any item it wants applied is still
    in flight, ``COMPLETED_WITH_FAILURES`` when ingestion of some item ended
    badly, and ``COMPLETED`` only when every discovered item is really applied.
    """

    RUNNING = "running"
    AWAITING_INGEST = "awaiting_ingest"
    COMPLETED = "completed"
    COMPLETED_WITH_FAILURES = "completed_with_failures"
    FAILED = "failed"


class SourceItemState(StrEnum):
    """The reconciliation state of one remembered source item.

    ``APPLIED`` is the only state that means "this exact discovered content is
    searchable"; it is set from the *outcome* of the child ingestion, never
    from discovery.
    """

    PENDING = "pending"
    APPLIED = "applied"
    FAILED = "failed"
    REMOVED = "removed"


class SourceRegistryError(ValueError):
    """Raised for invalid registry input (bad name, secret in config, ...)."""


# The three states a *settled* source can be in. Deliberately not a full
# outcome -> state map: RUNNING and FAILED describe the run itself, and only
# the reconciler that owns the run is ever in a position to conclude them.
_SETTLED_STATES: dict[SourceSyncOutcome, SourceSyncState] = {
    SourceSyncOutcome.AWAITING_INGEST: SourceSyncState.AWAITING_INGEST,
    SourceSyncOutcome.COMPLETED: SourceSyncState.COMPLETED,
    SourceSyncOutcome.COMPLETED_WITH_FAILURES: SourceSyncState.COMPLETED_WITH_FAILURES,
}


def settled_sync_state(outcome: SourceSyncOutcome) -> SourceSyncState:
    """The source state a *settled* outcome puts the source in.

    One rule, two callers: the reconciler settles a run with it and each child
    ingestion re-evaluates it as it reports back, so neither can conclude
    something the other would not. ``RUNNING`` and ``FAILED`` are not settled
    outcomes and have no state here -- they belong to the run, not the
    convergence of its items.
    """

    try:
        return _SETTLED_STATES[outcome]
    except KeyError:
        raise SourceRegistryError(f"{outcome} is not a settled sync outcome") from None


class SourceOwnershipConflict(SourceRegistryError):
    """A source id was presented in an ownership scope that is not its own.

    Source ids are globally unique UUIDs but are **owned** by exactly one
    workspace/space pair. A caller that supplies an id already registered in
    another workspace (or another space of the same workspace) is not
    identifying "their" source: silently reusing the stored record would let
    one tenant attach documents to another tenant's source, and silently
    minting a different id would hand the caller back content under an
    identity they never asked for. Both are refused; the caller is told.
    """

    code = "SOURCE_OWNERSHIP_CONFLICT"

    def __init__(
        self,
        source_id: UUID,
        *,
        requested_workspace_id: UUID,
        requested_space_id: UUID,
        owning_workspace_id: UUID,
        owning_space_id: UUID,
    ) -> None:
        scope = (
            "another workspace"
            if owning_workspace_id != requested_workspace_id
            else "another knowledge space"
        )
        super().__init__(f"source {source_id} is already registered in {scope}")
        self.source_id = source_id
        self.requested_workspace_id = requested_workspace_id
        self.requested_space_id = requested_space_id
        self.owning_workspace_id = owning_workspace_id
        self.owning_space_id = owning_space_id

    @property
    def cross_workspace(self) -> bool:
        return self.owning_workspace_id != self.requested_workspace_id

    def audit_details(self) -> dict[str, str]:
        """Identifier-only detail for the security audit trail: which id was
        claimed and which boundary it crossed -- never names or content."""

        return {
            "reason": "source_ownership_conflict",
            "source_id": str(self.source_id),
            "boundary": "workspace" if self.cross_workspace else "space",
            "requested_workspace_id": str(self.requested_workspace_id),
            "requested_space_id": str(self.requested_space_id),
        }


def assert_same_ownership(requested: SourceRecord, stored: SourceRecord) -> SourceRecord:
    """The canonical source-identity invariant.

    A canonical ``source_id`` may only be used for content whose workspace
    *and* knowledge space are the ones the source is registered under. There
    is no safe cross-space source in this model: a space is the unit that
    grants and policies are attached to, so a source shared between two spaces
    would make one space's retrieval filter answer for content another space
    owns. Both boundaries therefore reject.
    """

    if (
        stored.workspace_id != requested.workspace_id
        or stored.space_id != requested.space_id
    ):
        raise SourceOwnershipConflict(
            requested.id,
            requested_workspace_id=requested.workspace_id,
            requested_space_id=requested.space_id,
            owning_workspace_id=stored.workspace_id,
            owning_space_id=stored.space_id,
        )
    return stored


def _assert_secret_free(config: Mapping[str, object]) -> None:
    for key, value in config.items():
        if _SECRET_KEY.search(str(key)):
            raise SourceRegistryError("source configuration must not contain secret material")
        if isinstance(value, Mapping):
            _assert_secret_free(value)


@dataclass(frozen=True, slots=True)
class SourceRecord:
    id: UUID
    workspace_id: UUID
    space_id: UUID
    name: str
    kind: ConnectorKind
    status: SourceStatus = SourceStatus.ACTIVE
    config: Mapping[str, object] = field(default_factory=dict)
    sync_state: SourceSyncState = SourceSyncState.IDLE
    created_at: datetime | None = None
    updated_at: datetime | None = None
    last_sync_at: datetime | None = None
    last_successful_sync_at: datetime | None = None
    last_sync_error: str | None = None
    last_revision: str | None = None
    sync_interval_seconds: int | None = None
    """How often this source should reconcile itself, in seconds.

    ``None`` means *only when asked*, which is what every source did before
    there was a scheduler and what every source keeps doing until an operator
    sets an interval. There is deliberately no implicit default: periodic
    reads of someone's filesystem or repository are a decision, not something
    an upgrade should start doing on its own.
    """

    def __post_init__(self) -> None:
        if not isinstance(self.id, UUID) or not isinstance(self.workspace_id, UUID):
            raise SourceRegistryError("source ids must be UUIDs")
        if not isinstance(self.space_id, UUID):
            raise SourceRegistryError("space_id must be a UUID")
        name = self.name.strip() if isinstance(self.name, str) else ""
        if not name or len(name) > _NAME_MAX or "\x00" in name:
            raise SourceRegistryError("source name must be non-empty and bounded")
        object.__setattr__(self, "name", name)
        if not isinstance(self.config, Mapping):
            raise SourceRegistryError("config must be a mapping")
        _assert_secret_free(self.config)
        if self.last_sync_error is not None and len(self.last_sync_error) > 256:
            object.__setattr__(self, "last_sync_error", self.last_sync_error[:256])
        if self.sync_interval_seconds is not None and not (
            _MIN_SYNC_INTERVAL_SECONDS <= self.sync_interval_seconds <= _MAX_SYNC_INTERVAL_SECONDS
        ):
            raise SourceRegistryError(
                "sync_interval_seconds must be between "
                f"{_MIN_SYNC_INTERVAL_SECONDS} and {_MAX_SYNC_INTERVAL_SECONDS}"
            )

    @property
    def is_builtin_uploads(self) -> bool:
        return self.id == upload_source_id(self.space_id)

    @property
    def syncable(self) -> bool:
        """Only connector-backed sources can be synced by the worker; upload
        sources are fed by their callers."""

        return self.kind in {ConnectorKind.FOLDER, ConnectorKind.GIT}

    def with_status(self, status: SourceStatus, *, now: datetime) -> SourceRecord:
        return replace(self, status=status, updated_at=now)


def uploads_source_record(*, workspace_id: UUID, space_id: UUID) -> SourceRecord:
    """The built-in per-space Uploads source every ad hoc upload belongs to."""

    return SourceRecord(
        id=upload_source_id(space_id),
        workspace_id=workspace_id,
        space_id=space_id,
        name=UPLOADS_SOURCE_NAME,
        kind=ConnectorKind.UPLOAD,
        config={"builtin": True},
    )


def api_upload_source_record(
    *, source_id: UUID, workspace_id: UUID, space_id: UUID, name: str | None = None
) -> SourceRecord:
    """A caller-identified upload/sync source seen for the first time through
    the upload API (a wiki sync client, n8n flow, ...)."""

    return SourceRecord(
        id=source_id,
        workspace_id=workspace_id,
        space_id=space_id,
        name=name or f"Sync source {str(source_id)[:8]}",
        kind=ConnectorKind.UPLOAD,
        config={"origin": "api"},
    )


def implicit_source_record(*, source_id: UUID, workspace_id: UUID, space_id: UUID) -> SourceRecord:
    """The registry row an ingest implies when it only knows the canonical
    source id: the built-in Uploads source for the space's upload identity,
    otherwise a caller-identified API upload source."""

    if source_id == upload_source_id(space_id):
        return uploads_source_record(workspace_id=workspace_id, space_id=space_id)
    return api_upload_source_record(
        source_id=source_id, workspace_id=workspace_id, space_id=space_id
    )


@dataclass(frozen=True, slots=True)
class SourceSyncRunRecord:
    """One reconciliation run of a connector-backed source."""

    id: UUID
    source_id: UUID
    started_at: datetime
    outcome: SourceSyncOutcome
    finished_at: datetime | None = None
    discovered: int = 0
    new: int = 0
    changed: int = 0
    unchanged: int = 0
    removed: int = 0
    failed: int = 0
    pending: int = 0
    error_code: str | None = None
    revision: str | None = None
    job_id: UUID | None = None

    def __post_init__(self) -> None:
        for name in (
            "discovered",
            "new",
            "changed",
            "unchanged",
            "removed",
            "failed",
            "pending",
        ):
            if getattr(self, name) < 0:
                raise SourceRegistryError(f"{name} must not be negative")


@dataclass(frozen=True, slots=True)
class SourceItemRecord:
    """The registry's memory of one item a connector presented.

    Two fingerprints, deliberately: ``fingerprint`` is what discovery *saw*
    (the desired state) and ``applied_fingerprint`` is what a child ingestion
    proved it made searchable. They differ for exactly as long as the content
    has not converged, which is what makes an unchanged-but-never-ingested item
    impossible to mistake for a synchronised one.
    """

    source_id: UUID
    external_id: str
    fingerprint: str
    locator: str
    last_seen_at: datetime
    document_id: UUID | None = None
    removed: bool = False
    revision: str | None = None
    applied_fingerprint: str | None = None
    applied_at: datetime | None = None
    pending_job_id: UUID | None = None
    attempts: int = 0
    last_failure_code: str | None = None
    last_failure_retryable: bool | None = None
    last_failure_job_id: UUID | None = None
    """The child ingest job whose failure left this item unconverged.

    Recovery for a terminally failed item is retrying that job, not syncing
    again: an unchanged fingerprint means the next sync has nothing new to
    enqueue. Without this the Control Plane could report *that* an item failed
    but not what an operator is supposed to retry.
    """

    def __post_init__(self) -> None:
        if self.attempts < 0:
            raise SourceRegistryError("attempts must not be negative")

    @property
    def applied(self) -> bool:
        """True only when the *currently discovered* content is searchable."""

        return self.applied_fingerprint == self.fingerprint

    @property
    def failed(self) -> bool:
        return not self.applied and self.last_failure_code is not None

    @property
    def state(self) -> SourceItemState:
        if self.removed:
            return SourceItemState.REMOVED
        if self.applied:
            return SourceItemState.APPLIED
        if self.last_failure_code is not None:
            return SourceItemState.FAILED
        return SourceItemState.PENDING


@dataclass(frozen=True, slots=True)
class SourceItemSummary:
    """How far one source has converged, counted in the registry."""

    total: int = 0
    applied: int = 0
    pending: int = 0
    failed: int = 0
    removed: int = 0

    @property
    def converged(self) -> bool:
        """Everything discovered is applied (or reconciled away)."""

        return self.pending == 0 and self.failed == 0

    def outcome(self) -> SourceSyncOutcome:
        """Anything still in flight outranks anything already failed: a source
        with both is not settled yet, and the child jobs still to report decide
        which of the two settled outcomes it reaches."""

        if self.pending:
            return SourceSyncOutcome.AWAITING_INGEST
        if self.failed:
            return SourceSyncOutcome.COMPLETED_WITH_FAILURES
        return SourceSyncOutcome.COMPLETED

    def sync_state(self) -> SourceSyncState:
        """The same conclusion in the source's own vocabulary.

        One rule, two callers: the reconciler settles a run with it and each
        child ingestion re-evaluates it as it reports back, so neither can
        conclude something the other would not.
        """

        return settled_sync_state(self.outcome())

    @property
    def successful(self) -> bool:
        """Whether this conclusion may advance ``last_successful_sync_at``:
        only a fully converged source was ever "known good"."""

        return self.outcome() is SourceSyncOutcome.COMPLETED


@dataclass(frozen=True, slots=True)
class SourceListFilter:
    space_id: UUID | None = None
    kind: ConnectorKind | None = None
    status: SourceStatus | None = None
    search: str | None = None
    limit: int = 50
    offset: int = 0

    def __post_init__(self) -> None:
        if not 1 <= self.limit <= 500 or self.offset < 0:
            raise SourceRegistryError("source listing bounds are outside the allowed range")
        if self.search is not None and len(self.search) > 200:
            raise SourceRegistryError("source search text is too long")


@dataclass(frozen=True, slots=True)
class SourceListPage:
    items: tuple[SourceRecord, ...]
    total: int
    limit: int
    offset: int


__all__ = [
    "UPLOADS_SOURCE_NAME",
    "SourceItemRecord",
    "SourceItemState",
    "SourceItemSummary",
    "SourceListFilter",
    "SourceListPage",
    "SourceOwnershipConflict",
    "SourceRecord",
    "SourceRegistryError",
    "SourceStatus",
    "SourceSyncOutcome",
    "SourceSyncRunRecord",
    "api_upload_source_record",
    "assert_same_ownership",
    "implicit_source_record",
    "settled_sync_state",
    "uploads_source_record",
]
