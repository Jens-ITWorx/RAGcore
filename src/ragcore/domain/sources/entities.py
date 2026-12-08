"""Typed, secret-free source and connector value objects."""

from __future__ import annotations

import re
from collections.abc import AsyncIterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import urlsplit
from uuid import UUID

_DIGEST = re.compile(r"[0-9a-fA-F]{64}\Z")
_SECRET_KEY = re.compile(
    r"(?:secret|token|password|passwd|api[_-]?key|authorization|credential)", re.I
)


class SourceValidationError(ValueError):
    """Raised when source identity, configuration or scan data is unsafe."""


class ConnectorKind(StrEnum):
    UPLOAD = "upload"
    FOLDER = "folder"
    GIT = "git"
    WEBSITE = "website"

    @property
    def reads_server_filesystem(self) -> bool:
        """Whether configuring this kind names a path on the *server*.

        The distinction that the authorization model rests on. An upload
        source is fed by its callers over HTTP; a Folder source, and a Git
        source through its local checkout root, tell the worker to read the
        host's own filesystem. Only the latter needs
        ``FILESYSTEM_SOURCE_MANAGE`` on top of ``SOURCE_MANAGE``.
        """

        return self in FILESYSTEM_BACKED_KINDS


FILESYSTEM_BACKED_KINDS: frozenset[ConnectorKind] = frozenset(
    {ConnectorKind.FOLDER, ConnectorKind.GIT}
)


class SourceSyncState(StrEnum):
    """The source's own lifecycle position.

    ``AWAITING_INGEST`` and ``COMPLETED_WITH_FAILURES`` exist because a sync
    only *enqueues* the ingestion of what it discovered: until those child jobs
    report back, the source is neither still scanning nor successfully
    synchronised, and saying "completed" there would be a lie the Control Plane
    and every operator would act on.
    """

    IDLE = "idle"
    SCHEDULED = "scheduled"
    SCANNING = "scanning"
    APPLYING = "applying"
    VALIDATING = "validating"
    AWAITING_INGEST = "awaiting_ingest"
    COMPLETED = "completed"
    COMPLETED_WITH_FAILURES = "completed_with_failures"
    FAILED = "failed"


def _bounded(value: str, field_name: str, maximum: int) -> str:
    if not isinstance(value, str) or not value or len(value) > maximum:
        raise SourceValidationError(f"{field_name} must be non-empty and bounded")
    if "\x00" in value:
        raise SourceValidationError(f"{field_name} must not contain NUL")
    return value


def is_rooted_path(text: str) -> bool:
    """Absolute in *either* flavour.

    Deployment paths are POSIX ("/mnt/rag-sources"); development and CI run on
    Windows, where ``Path.is_absolute`` demands a drive letter and would reject
    exactly the paths a deployment configures -- so an operator on Windows
    could not validate their own Linux configuration. A path is rooted when
    *either* flavour gives it a root, which accepts POSIX roots, UNC-style
    roots and drive-rooted Windows paths while still rejecting "relative/x"
    and drive-relative "C:x".

    Shared with ``domain.sources.roots`` on purpose: a path the allowlist is
    willing to reason about and a path a connector config accepts must be the
    same set, or one of the two checks silently never runs.
    """

    return bool(PurePosixPath(text).root) or bool(PureWindowsPath(text).root)


def _safe_path(value: Path, field_name: str) -> Path:
    path = Path(value)
    if not is_rooted_path(str(value)) or ".." in path.parts:
        raise SourceValidationError(f"{field_name} must be an absolute non-traversing path")
    if path.is_symlink():
        raise SourceValidationError(f"{field_name} must not be a symlink")
    return path


@dataclass(frozen=True, slots=True)
class UploadSourceConfig:
    max_size_bytes: int = 50 * 1024 * 1024
    allowed_mime_types: tuple[str, ...] = ()
    kind: ConnectorKind = field(default=ConnectorKind.UPLOAD, init=False)

    def __post_init__(self) -> None:
        if self.max_size_bytes < 1:
            raise SourceValidationError("max_size_bytes must be positive")
        for mime in self.allowed_mime_types:
            _bounded(mime, "allowed_mime_type", 128)


@dataclass(frozen=True, slots=True)
class FolderSourceConfig:
    root: Path
    kind: ConnectorKind = field(default=ConnectorKind.FOLDER, init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", _safe_path(self.root, "root"))


@dataclass(frozen=True, slots=True)
class GitSourceConfig:
    repository: str
    pinned_ref: str
    checkout_root: Path
    kind: ConnectorKind = field(default=ConnectorKind.GIT, init=False)

    def __post_init__(self) -> None:
        _bounded(self.repository, "repository", 2048)
        _bounded(self.pinned_ref, "pinned_ref", 256)
        object.__setattr__(self, "checkout_root", _safe_path(self.checkout_root, "checkout_root"))
        if _SECRET_KEY.search(self.repository) or _SECRET_KEY.search(self.pinned_ref):
            raise SourceValidationError("git configuration must not contain secret material")


@dataclass(frozen=True, slots=True)
class WebsiteSourceConfig:
    allowed_domains: tuple[str, ...]
    sitemap_url: str
    kind: ConnectorKind = field(default=ConnectorKind.WEBSITE, init=False)

    def __post_init__(self) -> None:
        if not self.allowed_domains:
            raise SourceValidationError("at least one allowed domain is required")
        normalized = tuple(domain.lower().rstrip(".") for domain in self.allowed_domains)
        for domain in normalized:
            _bounded(domain, "allowed_domain", 253)
            if "://" in domain or "/" in domain or "." not in domain:
                raise SourceValidationError("allowed domains must be hostnames")
        parsed = urlsplit(self.sitemap_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise SourceValidationError("sitemap_url must be an HTTP(S) URL")
        if parsed.hostname.lower().rstrip(".") not in normalized:
            raise SourceValidationError("sitemap_url host must be explicitly allowed")
        object.__setattr__(self, "allowed_domains", normalized)


type SourceConfig = UploadSourceConfig | FolderSourceConfig | GitSourceConfig | WebsiteSourceConfig


@dataclass(frozen=True, slots=True)
class Source:
    id: UUID
    workspace_id: UUID
    name: str
    config: SourceConfig
    state: SourceSyncState = SourceSyncState.IDLE
    active: bool = True
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        if not isinstance(self.id, UUID) or not isinstance(self.workspace_id, UUID):
            raise SourceValidationError("source ids must be UUIDs")
        _bounded(self.name, "name", 120)
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise SourceValidationError("created_at must be timezone-aware")


@dataclass(frozen=True, slots=True)
class SourceCursor:
    value: str = ""

    def __post_init__(self) -> None:
        if len(self.value) > 2048 or "\x00" in self.value:
            raise SourceValidationError("cursor must be bounded and NUL-free")


@dataclass(frozen=True, slots=True)
class SourceFingerprint:
    value: str

    def __post_init__(self) -> None:
        if _DIGEST.fullmatch(self.value) is None:
            raise SourceValidationError("fingerprint must be a SHA-256 hex digest")
        object.__setattr__(self, "value", self.value.lower())


@dataclass(frozen=True, slots=True)
class SourceItem:
    source_id: UUID
    external_id: str
    locator: str
    name: str
    media_type: str | None = None
    size_bytes: int | None = None
    modified_at: datetime | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.source_id, UUID):
            raise SourceValidationError("source_id must be a UUID")
        _bounded(self.external_id, "external_id", 512)
        _bounded(self.locator, "locator", 2048)
        _bounded(self.name, "name", 512)
        if self.size_bytes is not None and self.size_bytes < 0:
            raise SourceValidationError("size_bytes must not be negative")
        if self.modified_at is not None and (
            self.modified_at.tzinfo is None or self.modified_at.utcoffset() is None
        ):
            raise SourceValidationError("modified_at must be timezone-aware")
        for key, value in self.metadata.items():
            _bounded(key, "metadata key", 128)
            _bounded(value, "metadata value", 2048)
            if _SECRET_KEY.search(key):
                raise SourceValidationError("source item metadata must not contain secrets")


@dataclass(frozen=True, slots=True)
class Acquisition:
    stream: AsyncIterable[bytes]
    source_item: SourceItem
    fingerprint: SourceFingerprint
    media_type: str | None = None
    original_name: str | None = None
    size_bytes: int | None = None


@dataclass(frozen=True, slots=True)
class ScanResult:
    items: tuple[SourceItem, ...]
    next_cursor: SourceCursor | None
    complete: bool

    def __post_init__(self) -> None:
        if self.complete and self.next_cursor is not None:
            raise SourceValidationError("a complete scan cannot have a next cursor")

    def deleted_item_ids(self, known_external_ids: set[str]) -> frozenset[str]:
        """Only a complete successful scan may imply source deletions."""

        if not self.complete:
            return frozenset()
        seen = {item.external_id for item in self.items}
        return frozenset(known_external_ids - seen)


__all__ = [
    "Acquisition",
    "ConnectorKind",
    "FolderSourceConfig",
    "GitSourceConfig",
    "ScanResult",
    "Source",
    "SourceConfig",
    "SourceCursor",
    "SourceFingerprint",
    "SourceItem",
    "SourceSyncState",
    "SourceValidationError",
    "UploadSourceConfig",
    "WebsiteSourceConfig",
    "is_rooted_path",
]
