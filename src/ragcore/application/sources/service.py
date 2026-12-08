"""Source management use cases: authorize, validate, persist, audit.

The registry is workspace-scoped through the principal (every read filters on
``principal.workspace_id``; every mutation re-checks the record's workspace),
mutations require ``SOURCE_MANAGE`` and are recorded as ``SOURCE_CHANGED``
audit events, and a source can only be created for a knowledge space that
exists in the caller's workspace. Connector configuration is validated by the
typed domain configs before it is stored -- so a secret never reaches the
registry and a relative or traversing path is rejected up front.

A well-formed path is still not an *allowed* one: filesystem-backed sources
must additionally name a path inside the deployment's configured
``source_roots``, checked lexically here and against the real filesystem in
the worker. With no roots configured, no filesystem-backed source can be
created at all -- there is deliberately no implicit default.

And an allowed path is still not one *this caller* may choose. Configuring a
Folder source, or a Git source's local checkout root, hands the worker a
server-side read primitive: whatever is under that path becomes retrievable
content. ``SOURCE_MANAGE`` is the permission to curate a tenant's content, and
Editors and Space Managers hold it; choosing which of the host's directories
the worker reads is a different and larger decision, so it needs
``FILESYSTEM_SOURCE_MANAGE`` *in addition*, which only a platform
administrator holds.

Why the platform administrator and not the workspace administrator: the
allowed roots are one deployment-wide list. Nothing in it is per-tenant, so a
path inside the allowlist may perfectly well be another workspace's corpus,
and a workspace administrator granted this could read it by pointing a source
at it. Per-workspace roots would change that answer; until they exist, the
role that owns the deployment owns the paths. Authorization and the root
allowlist are independent gates and both always apply -- neither is a
substitute for the other, and a path outside the roots is refused for a
platform administrator exactly as it is for anyone else.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from ragcore.application.audit import AuditEventService
from ragcore.application.authorization import AuthorizationService
from ragcore.application.control.api import ControlRepository
from ragcore.application.documents import DocumentListFilter, DocumentListPage
from ragcore.application.documents.ports import DocumentRepository
from ragcore.application.jobs import Job
from ragcore.application.jobs.ports import JobService
from ragcore.application.sources.models import (
    SourceItemRecord,
    SourceListFilter,
    SourceListPage,
    SourceRecord,
    SourceRegistryError,
    SourceStatus,
    SourceSyncRunRecord,
)
from ragcore.application.sources.ports import SourceRegistry
from ragcore.domain.audit import AuditEventType
from ragcore.domain.authorization import Permission, Principal, ResourceNotFound
from ragcore.domain.sources import (
    ConnectorKind,
    FolderSourceConfig,
    GitSourceConfig,
    SourceValidationError,
    assert_within_allowed_roots,
)

SYNC_OPERATION = "sync_source"
_TRUST_LEVELS = frozenset(
    {"trusted_internal", "trusted_external", "unverified", "user_uploaded", "internet"}
)


@dataclass(frozen=True, slots=True)
class SourceOverview:
    source: SourceRecord
    document_count: int
    space_name: str | None
    failed_items: tuple[SourceItemRecord, ...] = ()
    """Items discovered but never made searchable, with the job that failed.

    Shown because the alternative is a lie of omission: an item whose content
    has not changed since it failed is deliberately *not* re-enqueued by the
    next sync, so a screen that only reported discovery counts would keep
    calling it "unchanged" forever while nothing was ever indexed.
    """


def build_source_config(
    kind: ConnectorKind, values: Mapping[str, str], *, allowed_roots: Sequence[Path]
) -> dict[str, object]:
    """Validate operator input with the typed domain configs; return the
    secret-free JSON projection the registry stores.

    The filesystem allowlist is checked *lexically* here, deliberately: this
    runs in the API container, which legitimately may not have the worker's
    mounts, so requiring the path to exist would reject correct configuration.
    Filesystem truth (both sides resolved, symlinks followed) is the worker's
    check, immediately before it reads. Neither replaces the other -- this one
    stops a bad root from ever being stored, that one stops one that was.
    """

    trust_level = (values.get("trust_level") or "trusted_internal").strip()
    if trust_level not in _TRUST_LEVELS:
        raise SourceRegistryError("trust_level is not a recognised trust level")
    if kind is ConnectorKind.FOLDER:
        root = (values.get("root") or "").strip()
        if not root:
            raise SourceRegistryError("folder sources need an absolute root path")
        try:
            folder = FolderSourceConfig(root=Path(root))
            # SourceRootError is a SourceValidationError, so the one clause
            # below reports "not absolute" and "not allowed" alike -- both are
            # the operator's input being wrong about the same field.
            assert_within_allowed_roots(folder.root, allowed_roots, field_name="root")
        except SourceValidationError as error:
            raise SourceRegistryError(str(error)) from error
        return {
            "root": str(folder.root),
            "include": _patterns(values.get("include")),
            "exclude": _patterns(values.get("exclude")),
            "trust_level": trust_level,
        }
    if kind is ConnectorKind.GIT:
        repository = (values.get("repository") or "").strip()
        ref = (values.get("ref") or "").strip()
        checkout_root = (values.get("checkout_root") or "").strip()
        if not repository or not ref or not checkout_root:
            raise SourceRegistryError(
                "git sources need a repository, a pinned ref and a local checkout root"
            )
        try:
            git = GitSourceConfig(
                repository=repository, pinned_ref=ref, checkout_root=Path(checkout_root)
            )
            assert_within_allowed_roots(
                git.checkout_root, allowed_roots, field_name="checkout_root"
            )
        except SourceValidationError as error:
            raise SourceRegistryError(str(error)) from error
        return {
            "repository": git.repository,
            "ref": git.pinned_ref,
            "checkout_root": str(git.checkout_root),
            "include": _patterns(values.get("include")),
            "exclude": _patterns(values.get("exclude")),
            "trust_level": trust_level,
        }
    if kind is ConnectorKind.UPLOAD:
        return {"origin": "control-plane", "trust_level": trust_level}
    raise SourceRegistryError("website sources cannot be created from the Control Plane yet")


def _patterns(raw: str | None) -> list[str]:
    if not raw:
        return []
    items = [item.strip() for item in raw.replace("\n", ",").split(",")]
    patterns = [item for item in items if item]
    if len(patterns) > 64 or any(len(item) > 256 for item in patterns):
        raise SourceRegistryError("too many or too long path patterns")
    return patterns


class SourceManagementService:
    def __init__(
        self,
        *,
        registry: SourceRegistry,
        authorization: AuthorizationService,
        control: ControlRepository,
        documents: DocumentRepository,
        jobs: JobService | None = None,
        audit: AuditEventService | None = None,
        allowed_roots: Sequence[Path] = (),
    ) -> None:
        self._registry = registry
        self._authorization = authorization
        self._control = control
        self._documents = documents
        self._jobs = jobs
        self._audit = audit
        # Empty is a real, fail-closed answer, not a missing one: a deployment
        # that configured no roots may not create filesystem-backed sources.
        self._allowed_roots = tuple(allowed_roots)

    # -- reads ---------------------------------------------------------------

    def can_manage(self, principal: Principal) -> bool:
        return self._authorization.can(
            principal, Permission.SOURCE_MANAGE, resource_workspace_id=principal.workspace_id
        )

    def can_manage_filesystem_sources(self, principal: Principal) -> bool:
        """Whether this principal may configure a server-side filesystem source.

        The screens use it to decide what to offer. It is not the enforcement
        point -- :meth:`create_source` and :meth:`update_source` re-check
        independently, because a hidden button is a hint, not a boundary.
        """

        return self._authorization.can(
            principal,
            Permission.FILESYSTEM_SOURCE_MANAGE,
            resource_workspace_id=principal.workspace_id,
        )

    def _authorize_kind(self, principal: Principal, kind: ConnectorKind) -> None:
        """Both gates for one source kind, in order.

        ``SOURCE_MANAGE`` for every source; ``FILESYSTEM_SOURCE_MANAGE`` as
        well for the kinds that name a path on the server. Only the sensitive
        kinds are narrowed -- an upload source stays exactly as easy to create
        as it was.
        """

        self._authorization.authorize(
            principal, Permission.SOURCE_MANAGE, resource_workspace_id=principal.workspace_id
        )
        if kind.reads_server_filesystem:
            self._authorization.authorize(
                principal,
                Permission.FILESYSTEM_SOURCE_MANAGE,
                resource_workspace_id=principal.workspace_id,
            )

    async def list_sources(
        self, principal: Principal, filters: SourceListFilter
    ) -> tuple[SourceListPage, dict[UUID, int], dict[UUID, str]]:
        self._authorization.authorize(
            principal, Permission.SPACE_READ, resource_workspace_id=principal.workspace_id
        )
        page = await self._registry.list_sources(principal.workspace_id, filters)
        counts = await self._documents.count_documents_by_source(
            tuple(source.id for source in page.items)
        )
        spaces = {
            space.id: space.name
            for space in await self._control.list_spaces(principal.workspace_id)
        }
        return page, counts, spaces

    async def get_source(self, principal: Principal, source_id: UUID) -> SourceOverview:
        self._authorization.authorize(
            principal, Permission.SPACE_READ, resource_workspace_id=principal.workspace_id
        )
        source = await self._owned(principal, source_id)
        counts = await self._documents.count_documents_by_source((source.id,))
        spaces = {
            space.id: space.name
            for space in await self._control.list_spaces(principal.workspace_id)
        }
        return SourceOverview(
            source=source,
            document_count=counts.get(source.id, 0),
            space_name=spaces.get(source.space_id),
            failed_items=await self._registry.list_failed_items(source.id, limit=20),
        )

    async def sync_history(
        self, principal: Principal, source_id: UUID, *, limit: int = 20
    ) -> tuple[SourceSyncRunRecord, ...]:
        self._authorization.authorize(
            principal, Permission.SPACE_READ, resource_workspace_id=principal.workspace_id
        )
        await self._owned(principal, source_id)
        return await self._registry.list_sync_runs(source_id, limit=limit)

    async def documents_of(
        self, principal: Principal, source_id: UUID, filters: DocumentListFilter
    ) -> DocumentListPage:
        self._authorization.authorize(
            principal, Permission.DOCUMENT_READ, resource_workspace_id=principal.workspace_id
        )
        source = await self._owned(principal, source_id)
        return await self._documents.list_documents(
            principal.workspace_id, replace(filters, source_id=source.id)
        )

    # -- mutations ----------------------------------------------------------

    async def create_source(
        self,
        principal: Principal,
        *,
        name: str,
        kind: ConnectorKind,
        space_id: UUID,
        config_values: Mapping[str, str],
        trace_id: str,
        sync_interval_seconds: int | None = None,
    ) -> SourceRecord:
        self._authorize_kind(principal, kind)
        spaces = {space.id for space in await self._control.list_spaces(principal.workspace_id)}
        if space_id not in spaces:
            raise SourceRegistryError("the knowledge space does not exist in this workspace")
        config = build_source_config(kind, config_values, allowed_roots=self._allowed_roots)
        record = SourceRecord(
            id=uuid4(),
            workspace_id=principal.workspace_id,
            space_id=space_id,
            name=name,
            kind=kind,
            config=config,
            sync_interval_seconds=sync_interval_seconds,
        )
        created = await self._registry.create_source(record)
        await self._record(
            principal, created, trace_id, {"action": "source_created", "kind": kind.value}
        )
        return created

    async def update_source(
        self,
        principal: Principal,
        source_id: UUID,
        *,
        name: str,
        config_values: Mapping[str, str],
        trace_id: str,
        sync_interval_seconds: int | None = None,
    ) -> SourceRecord:
        # Ownership first, so a caller without the filesystem permission
        # cannot learn from the denial whether a foreign source id is real;
        # then the kind gate, because editing a Folder source is how you would
        # repoint an already-approved source at a different directory.
        self._authorization.authorize(
            principal, Permission.SOURCE_MANAGE, resource_workspace_id=principal.workspace_id
        )
        current = await self._owned(principal, source_id)
        self._authorize_kind(principal, current.kind)
        if current.is_builtin_uploads:
            raise SourceRegistryError("the built-in Uploads source cannot be edited")
        config = build_source_config(
            current.kind, config_values, allowed_roots=self._allowed_roots
        )
        updated = await self._registry.update_source(
            replace(
                current,
                name=name,
                config=config,
                sync_interval_seconds=sync_interval_seconds,
            )
        )
        await self._record(principal, updated, trace_id, {"action": "source_updated"})
        return updated

    async def set_status(
        self, principal: Principal, source_id: UUID, status: SourceStatus, *, trace_id: str
    ) -> SourceRecord:
        self._authorization.authorize(
            principal, Permission.SOURCE_MANAGE, resource_workspace_id=principal.workspace_id
        )
        current = await self._owned(principal, source_id)
        if current.is_builtin_uploads and status is SourceStatus.DELETED:
            raise SourceRegistryError("the built-in Uploads source cannot be deleted")
        now = datetime.now(UTC)
        updated = await self._registry.set_status(source_id, status, now=now)
        if updated is None:
            raise ResourceNotFound("source not found")
        if status is SourceStatus.DELETED:
            # Soft delete: the source stops syncing and every document it owns
            # is retired (never hard-deleted) -- the same retirement path a
            # sync uses for items that disappeared at the source.
            for document in await self._documents.list_documents_by_source(
                principal.workspace_id, source_id
            ):
                if not document.source_deleted:
                    await self._documents.mark_source_deleted(document.id)
        await self._record(
            principal, updated, trace_id, {"action": "source_status", "status": status.value}
        )
        return updated

    async def request_sync(self, principal: Principal, source_id: UUID, *, trace_id: str) -> Job:
        self._authorization.authorize(
            principal, Permission.SOURCE_MANAGE, resource_workspace_id=principal.workspace_id
        )
        source = await self._owned(principal, source_id)
        if not source.syncable:
            raise SourceRegistryError("this source kind is fed by its callers, not synced")
        if source.status is not SourceStatus.ACTIVE:
            raise SourceRegistryError("only active sources can be synced")
        if self._jobs is None:
            raise SourceRegistryError("the job queue is not configured")
        job = await self._jobs.enqueue(
            job_id=uuid4(),
            workspace_id=source.workspace_id,
            operation=SYNC_OPERATION,
            target_key=str(source.id),
            profile_version="sync-v1",
            payload={"source_id": str(source.id), "workspace_id": str(source.workspace_id)},
            # One queued sync per source at a time: a second request while the
            # first is still queued collapses onto it (job_key is unique).
            idempotency_key=f"sync-source:{source.id}:{datetime.now(UTC):%Y%m%d%H%M}",
            available_at=datetime.now(UTC),
            trace_id=trace_id,
        )
        await self._record(
            principal, source, trace_id, {"action": "source_sync_requested", "job_id": str(job.id)}
        )
        return job

    # -- helpers --------------------------------------------------------------

    async def _owned(self, principal: Principal, source_id: UUID) -> SourceRecord:
        """The source, or ``ResourceNotFound``.

        Scoping happens in the query, not after it: a source belonging to
        another workspace must be indistinguishable from one that does not
        exist, or the 404/403 difference itself tells a caller which source
        ids are real in someone else's tenant.
        """

        source = await self._registry.get_owned_source(
            source_id, workspace_id=principal.workspace_id
        )
        if source is None:
            raise ResourceNotFound("source not found")
        return source

    async def _record(
        self,
        principal: Principal,
        source: SourceRecord,
        trace_id: str,
        details: Mapping[str, object],
    ) -> None:
        if self._audit is None:
            return
        await self._audit.record(
            workspace_id=principal.workspace_id,
            event_type=AuditEventType.SOURCE_CHANGED,
            trace_id=trace_id or str(uuid4()),
            actor_id=principal.id,
            resource_type="source",
            resource_id=source.id,
            details={"source_name": source.name, **details},
        )


__all__ = [
    "SYNC_OPERATION",
    "SourceManagementService",
    "SourceOverview",
    "build_source_config",
]
