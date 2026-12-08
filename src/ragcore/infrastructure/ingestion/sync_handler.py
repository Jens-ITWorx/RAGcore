"""The ``sync_source`` job handler: reconcile one registered folder/Git source.

Builds the connector the registry's (secret-free) configuration describes and
hands it to the application-level ``SourceSyncService``; every new or changed
item becomes a normal ``ingest_upload`` job, so nothing here parses, embeds or
indexes -- the one production ingest handler does. Items discovered through
``include``/``exclude`` patterns are filtered here (the connectors themselves
stay pattern-agnostic).
"""

from __future__ import annotations

from collections.abc import Sequence
from fnmatch import fnmatch
from pathlib import Path
from uuid import UUID

from ragcore.application.documents.ports import DocumentRepository
from ragcore.application.jobs import JobContext, RetryableJobError, TerminalJobError
from ragcore.application.jobs.ports import JobService
from ragcore.application.sources import SourceRecord, SourceRegistry, SourceStatus
from ragcore.application.sources.ports import SourceConnector
from ragcore.application.sources.sync import SourceSyncError, SourceSyncService
from ragcore.application.storage import BlobStorage
from ragcore.domain.sources import (
    Acquisition,
    ConnectorKind,
    FolderSourceConfig,
    GitSourceConfig,
    ScanResult,
    SourceCursor,
    SourceFingerprint,
    SourceItem,
    SourceRootError,
    SourceValidationError,
    assert_within_allowed_roots,
)
from ragcore.infrastructure.connectors.folder import FolderConnector
from ragcore.infrastructure.connectors.git import GitConnector


class PatternFilteredConnector(SourceConnector):
    """Apply the source's include/exclude globs on top of any connector."""

    def __init__(
        self, inner: SourceConnector, *, include: tuple[str, ...], exclude: tuple[str, ...]
    ) -> None:
        self._inner = inner
        self._include = include
        self._exclude = exclude

    def _keep(self, item: SourceItem) -> bool:
        path = item.locator
        if self._include and not any(fnmatch(path, pattern) for pattern in self._include):
            return False
        return not any(fnmatch(path, pattern) for pattern in self._exclude)

    async def scan(self, cursor: SourceCursor | None = None) -> ScanResult:
        result = await self._inner.scan(cursor)
        return ScanResult(
            tuple(item for item in result.items if self._keep(item)),
            result.next_cursor,
            complete=result.complete,
        )

    async def acquire(self, item: SourceItem) -> Acquisition:
        return await self._inner.acquire(item)

    def fingerprint(self, item: SourceItem) -> SourceFingerprint:
        return self._inner.fingerprint(item)


def build_connector(source: SourceRecord, *, allowed_roots: Sequence[Path]) -> SourceConnector:
    """The connector a registry record describes; raises ``TerminalJobError``
    for a configuration the connectors refuse (nothing to retry).

    ``allowed_roots`` is threaded through rather than read from settings here:
    the connectors enforce it themselves on every read, and this function's
    job is only to make sure they are given it. The lexical check runs here
    too, so a stored record whose root is no longer allowed (the allowlist was
    tightened, the source predates it) fails *terminally* and immediately,
    rather than surfacing later as a retryable read error -- retrying cannot
    make an operator decision come out differently.
    """

    config = source.config
    include = tuple(str(value) for value in _list(config.get("include")))
    exclude = tuple(str(value) for value in _list(config.get("exclude")))
    try:
        inner: SourceConnector
        if source.kind is ConnectorKind.FOLDER:
            root = Path(str(config["root"]))
            assert_within_allowed_roots(root, allowed_roots, field_name="root")
            inner = FolderConnector(
                source.id,
                FolderSourceConfig(root=root),
                allowed_roots=allowed_roots,
            )
        elif source.kind is ConnectorKind.GIT:
            checkout_root = Path(str(config["checkout_root"]))
            assert_within_allowed_roots(
                checkout_root, allowed_roots, field_name="checkout_root"
            )
            inner = GitConnector(
                source.id,
                GitSourceConfig(
                    repository=str(config["repository"]),
                    pinned_ref=str(config["ref"]),
                    checkout_root=checkout_root,
                ),
                allowed_roots=allowed_roots,
            )
        else:
            raise TerminalJobError(
                "source kind cannot be synced", details={"kind": source.kind.value}
            )
    except SourceRootError as error:
        raise TerminalJobError(
            "source path is outside every allowed source root",
            details={"kind": source.kind.value},
        ) from error
    except (KeyError, ValueError, SourceValidationError) as error:
        raise TerminalJobError(
            "source configuration is invalid", details={"kind": source.kind.value}
        ) from error
    if not include and not exclude:
        return inner
    return PatternFilteredConnector(inner, include=include, exclude=exclude)


def _list(value: object) -> list[object]:
    return list(value) if isinstance(value, list | tuple) else []


class SourceSyncHandler:
    def __init__(
        self,
        *,
        registry: SourceRegistry,
        documents: DocumentRepository,
        blob_storage: BlobStorage,
        jobs: JobService,
        allowed_roots: Sequence[Path],
    ) -> None:
        self._registry = registry
        self._allowed_roots = tuple(allowed_roots)
        self._service = SourceSyncService(
            registry=registry, documents=documents, blob_storage=blob_storage, jobs=jobs
        )

    async def __call__(self, ctx: JobContext) -> None:
        try:
            source_id = UUID(str(ctx.job.payload["source_id"]))
        except (KeyError, ValueError, TypeError) as error:
            raise TerminalJobError("sync_source payload is malformed") from error
        source = await self._registry.get_source(source_id)
        if source is None:
            raise TerminalJobError("source no longer exists")
        if source.status is not SourceStatus.ACTIVE:
            raise TerminalJobError("source is not active", details={"status": source.status.value})
        connector = build_connector(source, allowed_roots=self._allowed_roots)
        try:
            await self._service.run(source, connector, job_id=ctx.job.id, trace_id=ctx.job.trace_id)
        except SourceSyncError as error:
            # Discovery failures are usually environmental (mount not present,
            # repository being updated); retry within the attempt budget.
            raise RetryableJobError(
                "source sync failed", retry_after_seconds=120.0, details={"code": error.code}
            ) from error


__all__ = ["PatternFilteredConnector", "SourceSyncHandler", "build_connector"]
