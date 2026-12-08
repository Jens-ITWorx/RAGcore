"""Safe local filesystem implementation of content-addressed blob storage."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import stat
import tempfile
from collections.abc import AsyncIterable, Callable
from datetime import UTC, datetime
from pathlib import Path

from ragcore.application.storage.ports import (
    BlobIntegrityError,
    BlobReference,
    BlobSizeLimitExceeded,
    HashMismatchError,
    UnsafeBlobPathError,
    normalize_digest,
)


def _utc_now() -> datetime:
    return datetime.now(UTC)


class FilesystemBlobStorage:
    """Write immutable blobs below a configured, non-symlinked root directory."""

    def __init__(
        self,
        root: Path,
        *,
        max_size: int | None = None,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        if max_size is not None and max_size < 0:
            raise ValueError("max_size must not be negative")
        self._root = Path(root)
        self._max_size = max_size
        self._clock = clock

    @property
    def root(self) -> Path:
        """Return the configured storage root without exposing mutable state."""

        return self._root

    def path_for(self, digest: str) -> Path:
        """Return the deterministic blob path for a validated digest."""

        normalized = normalize_digest(digest)
        return self._blob_path(normalized)

    async def put(
        self,
        chunks: AsyncIterable[bytes],
        *,
        media_type: str | None = None,
        original_name: str | None = None,
        expected_sha256: str | None = None,
    ) -> BlobReference:
        """Stream bytes to a private tempfile and publish only after verification."""

        expected = normalize_digest(expected_sha256) if expected_sha256 is not None else None
        self._validate_metadata(media_type, original_name)
        temporary = await asyncio.to_thread(self._create_tempfile)
        digest = hashlib.sha256()
        size = 0
        try:
            with temporary.open("wb") as handle:
                async for chunk in chunks:
                    if not isinstance(chunk, bytes):
                        raise TypeError("blob chunks must be bytes")
                    next_size = size + len(chunk)
                    if self._max_size is not None and next_size > self._max_size:
                        raise BlobSizeLimitExceeded("blob exceeds configured maximum size")
                    digest.update(chunk)
                    size = next_size
                    await asyncio.to_thread(handle.write, chunk)
                await asyncio.to_thread(handle.flush)
                await asyncio.to_thread(os.fsync, handle.fileno())

            actual = digest.hexdigest()
            if expected is not None and actual != expected:
                raise HashMismatchError("blob bytes do not match expected SHA-256 digest")
            await asyncio.to_thread(self._finalize, temporary, actual)
            return BlobReference(
                digest=actual,
                size=size,
                media_type=media_type,
                original_name=original_name,
                storage_key=self._storage_key(actual),
                created_at=self._clock(),
            )
        finally:
            await asyncio.to_thread(self._remove_tempfile, temporary)

    def _create_tempfile(self) -> Path:
        self._ensure_directory(self._root)
        temporary_root = self._root / "tmp"
        self._ensure_directory(temporary_root)
        descriptor, name = tempfile.mkstemp(prefix=".blob-", suffix=".part", dir=temporary_root)
        os.close(descriptor)
        return Path(name)

    def _finalize(self, temporary: Path, digest: str) -> None:
        target = self._blob_path(digest)
        self._ensure_directory(target.parent)
        target_stat = self._lstat_or_none(target)
        if target_stat is not None and not stat.S_ISREG(target_stat.st_mode):
            raise UnsafeBlobPathError("blob destination is not a regular file")
        try:
            os.link(temporary, target)
        except FileExistsError:
            existing = self._lstat_or_none(target)
            if existing is None or not stat.S_ISREG(existing.st_mode):
                raise UnsafeBlobPathError("blob destination is not a regular file") from None
            if self._sha256_file(target) != digest:
                raise BlobIntegrityError(
                    "existing content-addressed blob failed hash verification"
                ) from None
        else:
            self._fsync_directory(target.parent)

    def _blob_path(self, digest: str) -> Path:
        return self._root / "blobs" / "sha256" / digest[:2] / digest[2:4] / f"{digest}.blob"

    @staticmethod
    def _storage_key(digest: str) -> str:
        return f"blobs/sha256/{digest[:2]}/{digest[2:4]}/{digest}.blob"

    @staticmethod
    def _validate_metadata(media_type: str | None, original_name: str | None) -> None:
        if "\x00" in (media_type or "") or "\x00" in (original_name or ""):
            raise ValueError("metadata must not contain NUL characters")

    @staticmethod
    def _lstat_or_none(path: Path) -> os.stat_result | None:
        try:
            return path.lstat()
        except FileNotFoundError:
            return None

    @classmethod
    def _ensure_directory(cls, path: Path) -> None:
        existing = cls._lstat_or_none(path)
        if existing is not None:
            if stat.S_ISLNK(existing.st_mode) or not stat.S_ISDIR(existing.st_mode):
                raise UnsafeBlobPathError("blob storage path contains a symlink or non-directory")
            return
        path.mkdir(mode=0o700, parents=True, exist_ok=False)

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        try:
            descriptor = os.open(path, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    @staticmethod
    def _remove_tempfile(path: Path) -> None:
        with contextlib.suppress(FileNotFoundError):
            path.unlink()


ContentAddressedBlobStorage = FilesystemBlobStorage
LocalBlobStore = FilesystemBlobStorage

__all__ = ["ContentAddressedBlobStorage", "FilesystemBlobStorage", "LocalBlobStore"]
