"""Fail-closed, read-only connector for an explicitly mounted folder.

Two independent questions are asked about every path, and both must be
answered before a byte is read:

* *is it well formed* -- absolute, non-traversing, not a symlink, a regular
  file below its own root. That is what this module has always enforced.
* *is it a path an operator ever intended RAGcore to read* -- inside one of
  the deployment's configured ``allowed_roots``. Well-formedness alone says
  nothing about this: ``/etc`` and a database volume are both perfectly well
  formed. ``allowed_roots`` is a required argument precisely so that no call
  site can acquire the first guarantee while quietly skipping the second.

The allowlist is re-checked on every read (``resolve_within_allowed_roots``,
both sides fully resolved) rather than once at construction, so a directory
swapped for a symlink after validation cannot widen access.
"""

from __future__ import annotations

import asyncio
import hashlib
import mimetypes
import os
import stat
from collections.abc import AsyncIterator, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Final
from uuid import UUID

from ragcore.application.sources import SourceConnector
from ragcore.domain.sources import (
    Acquisition,
    FolderSourceConfig,
    ScanResult,
    SourceCursor,
    SourceFingerprint,
    SourceItem,
    SourceRootError,
    SourceValidationError,
    resolve_within_allowed_roots,
)

_DEFAULT_MAX_ITEMS: Final = 256
_DEFAULT_MAX_FILE_BYTES: Final = 50 * 1024 * 1024
_READ_CHUNK_BYTES: Final = 1024 * 1024


class FolderConnectorError(RuntimeError):
    """Base error for unsafe or failed folder operations."""


class FolderTraversalError(FolderConnectorError):
    """Raised when a configured root or item would escape the source root."""


class FolderScanError(FolderConnectorError):
    """Raised when a scan cannot produce a trustworthy complete result."""


class FolderConnector(SourceConnector):
    """Scan and acquire regular files below a non-symlinked mounted root."""

    def __init__(
        self,
        source_id: UUID,
        config: FolderSourceConfig,
        *,
        allowed_roots: Sequence[Path],
        max_items: int = _DEFAULT_MAX_ITEMS,
        max_file_bytes: int = _DEFAULT_MAX_FILE_BYTES,
    ) -> None:
        if not isinstance(source_id, UUID):
            raise ValueError("source_id must be a UUID")
        if max_items < 1:
            raise ValueError("max_items must be positive")
        if max_file_bytes < 1:
            raise ValueError("max_file_bytes must be positive")
        self.source_id = source_id
        self.config = config
        self.allowed_roots = tuple(allowed_roots)
        self.max_items = max_items
        self.max_file_bytes = max_file_bytes

    async def scan(self, cursor: SourceCursor | None = None) -> ScanResult:
        """Return a deterministic bounded page; only the last page is complete."""

        root = self._safe_root()
        cursor_value = self._cursor_value(cursor)
        items: list[SourceItem] = []
        has_more = False
        try:
            for path in self._iter_files(root):
                relative = path.relative_to(root).as_posix()
                if cursor_value is not None and relative <= cursor_value:
                    continue
                if len(items) >= self.max_items:
                    has_more = True
                    break
                item = await self._item(path, root, relative)
                items.append(item)
        except FolderConnectorError:
            raise
        except (OSError, ValueError) as error:
            raise FolderScanError("folder scan failed") from error
        next_cursor = SourceCursor(items[-1].external_id) if has_more and items else None
        return ScanResult(
            tuple(items),
            next_cursor,
            complete=not has_more and cursor_value is None,
        )

    def should_acquire(
        self, item: SourceItem, known_fingerprint: SourceFingerprint | None
    ) -> bool:
        """Return false when the current content fingerprint is unchanged."""

        if known_fingerprint is None:
            return True
        return self.fingerprint(item).value != known_fingerprint.value
    async def acquire(self, item: SourceItem) -> Acquisition:
        """Return a read-only bounded stream after revalidating the source path."""

        root = self._safe_root()
        path = self._safe_item_path(root, item)
        try:
            file_stat = await asyncio.to_thread(path.stat)
        except OSError as error:
            raise FolderScanError("folder item is unavailable") from error
        if not stat.S_ISREG(file_stat.st_mode):
            raise FolderTraversalError("folder item is not a regular file")
        if file_stat.st_size > self.max_file_bytes:
            raise FolderScanError("folder item exceeds the configured size limit")
        fingerprint = self.fingerprint(item)
        return Acquisition(
            stream=self._read_stream(root, item),
            source_item=item,
            fingerprint=fingerprint,
            media_type=item.media_type,
            original_name=item.name,
            size_bytes=file_stat.st_size,
        )

    def fingerprint(self, item: SourceItem) -> SourceFingerprint:
        """Return a content SHA-256 fingerprint without mutating the source."""

        if item.source_id != self.source_id:
            raise SourceValidationError("source item belongs to another source")
        stored = item.metadata.get("sha256")
        if stored is not None:
            return SourceFingerprint(stored)
        root = self._safe_root()
        path = self._safe_item_path(root, item)
        try:
            digest = self._hash_file(path, self.max_file_bytes)
        except (OSError, FolderConnectorError) as error:
            raise FolderScanError("folder item fingerprint failed") from error
        return SourceFingerprint(digest)

    async def _item(self, path: Path, root: Path, relative: str) -> SourceItem:
        try:
            file_stat = await asyncio.to_thread(path.stat)
        except OSError as error:
            raise FolderScanError("folder item could not be inspected") from error
        if not stat.S_ISREG(file_stat.st_mode):
            raise FolderTraversalError("folder item is not a regular file")
        if file_stat.st_size > self.max_file_bytes:
            raise FolderScanError("folder item exceeds the configured size limit")
        digest = await asyncio.to_thread(self._hash_file, path, self.max_file_bytes)
        modified_at = datetime.fromtimestamp(file_stat.st_mtime, UTC)
        return SourceItem(
            source_id=self.source_id,
            external_id=relative,
            locator=relative,
            name=path.name,
            media_type=mimetypes.guess_type(path.name)[0],
            size_bytes=file_stat.st_size,
            modified_at=modified_at,
            metadata={"sha256": digest},
        )

    async def _read_stream(self, root: Path, item: SourceItem) -> AsyncIterator[bytes]:
        path = self._safe_item_path(root, item)
        try:
            handle = await asyncio.to_thread(path.open, "rb")
        except OSError as error:
            raise FolderScanError("folder item could not be opened") from error
        try:
            while True:
                chunk = await asyncio.to_thread(handle.read, _READ_CHUNK_BYTES)
                if not chunk:
                    break
                yield chunk
        finally:
            await asyncio.to_thread(handle.close)

    def _safe_root(self) -> Path:
        root = self.config.root
        try:
            root_stat = root.lstat()
        except OSError as error:
            raise FolderTraversalError("folder root is unavailable") from error
        if stat.S_ISLNK(root_stat.st_mode) or not stat.S_ISDIR(root_stat.st_mode):
            raise FolderTraversalError("folder root must be a regular directory")
        try:
            resolved = root.resolve(strict=True)
        except OSError as error:
            raise FolderTraversalError("folder root cannot be resolved") from error
        if resolved != root:
            raise FolderTraversalError("folder root must not resolve through a symlink")
        # Re-checked here, not once at construction: this runs immediately
        # before every scan and every read, so the answer is about the
        # filesystem as it is now.
        try:
            resolve_within_allowed_roots(resolved, self.allowed_roots, field_name="folder root")
        except SourceRootError as error:
            raise FolderTraversalError("folder root is not an allowed source root") from error
        return resolved

    def _safe_item_path(self, root: Path, item: SourceItem) -> Path:
        if item.source_id != self.source_id:
            raise SourceValidationError("source item belongs to another source")
        relative = PurePosixPath(item.locator)
        if relative.is_absolute() or not item.locator or "\\" in item.locator:
            raise FolderTraversalError("folder item locator is not relative")
        if any(part in {"", ".", ".."} for part in relative.parts):
            raise FolderTraversalError("folder item locator traverses the source root")
        candidate = root.joinpath(*relative.parts)
        current = root
        for part in relative.parts:
            current /= part
            try:
                current_stat = current.lstat()
            except OSError as error:
                raise FolderScanError("folder item is unavailable") from error
            if stat.S_ISLNK(current_stat.st_mode):
                raise FolderTraversalError("folder item contains a symlink")
        try:
            resolved = candidate.resolve(strict=True)
            resolved.relative_to(root)
        except (OSError, ValueError) as error:
            raise FolderTraversalError("folder item escapes the source root") from error
        return resolved

    def _iter_files(self, root: Path) -> Iterator[Path]:
        pending = [root]
        while pending:
            directory = pending.pop()
            try:
                with os.scandir(directory) as scanner:
                    entries = sorted(scanner, key=lambda entry: entry.name)
            except OSError as error:
                raise FolderScanError("folder directory could not be read") from error
            for entry in entries:
                if entry.is_symlink():
                    raise FolderTraversalError("folder tree contains a symlink")
                entry_path = Path(entry.path)
                if entry.is_dir(follow_symlinks=False):
                    pending.append(entry_path)
                elif entry.is_file(follow_symlinks=False):
                    yield entry_path
            pending.sort(key=lambda path: path.relative_to(root).as_posix(), reverse=True)

    @staticmethod
    def _cursor_value(cursor: SourceCursor | None) -> str | None:
        if cursor is None or not cursor.value:
            return None
        value = PurePosixPath(cursor.value)
        if value.is_absolute() or "\\" in cursor.value or any(
            part in {"", ".", ".."} for part in value.parts
        ):
            raise FolderTraversalError("folder cursor is not relative")
        return value.as_posix()

    @staticmethod
    def _hash_file(path: Path, max_bytes: int) -> str:
        digest = hashlib.sha256()
        total = 0
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(_READ_CHUNK_BYTES), b""):
                total += len(chunk)
                if total > max_bytes:
                    raise FolderScanError("folder item exceeds the configured size limit")
                digest.update(chunk)
        return digest.hexdigest()


ReadOnlyFolderConnector = FolderConnector

__all__ = [
    "FolderConnector",
    "FolderConnectorError",
    "FolderScanError",
    "FolderTraversalError",
    "ReadOnlyFolderConnector",
]
