"""Application boundary for immutable content-addressed blobs."""

from __future__ import annotations

import re
from collections.abc import AsyncIterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}\Z")


class BlobStorageError(RuntimeError):
    """Base error for failures at the immutable blob-storage boundary."""


class InvalidBlobDigestError(ValueError, BlobStorageError):
    """Raised when a caller supplies a non-SHA-256 content address."""


class HashMismatchError(BlobStorageError):
    """Raised when supplied content does not match its declared digest."""


class UnsafeBlobPathError(BlobStorageError):
    """Raised when a content-addressed destination is not a safe regular file."""


class BlobIntegrityError(BlobStorageError):
    """Raised when an existing content-addressed file fails verification."""


class BlobSizeLimitExceeded(BlobStorageError):
    """Raised when a stream exceeds the configured maximum size."""


def normalize_digest(value: str) -> str:
    """Validate and normalize a hexadecimal SHA-256 content address."""

    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise InvalidBlobDigestError("digest must be 64 hexadecimal characters")
    return value.lower()


@dataclass(frozen=True, slots=True)
class BlobReference:
    """Immutable metadata returned after a blob is durably finalized."""

    digest: str
    size: int
    media_type: str | None = None
    original_name: str | None = None
    storage_key: str = ""
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        object.__setattr__(self, "digest", normalize_digest(self.digest))
        if self.size < 0:
            raise ValueError("size must not be negative")
        if "\x00" in (self.media_type or "") or "\x00" in (self.original_name or ""):
            raise ValueError("metadata must not contain NUL characters")
        if not self.storage_key:
            raise ValueError("storage_key must not be empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")


class BlobStorage(Protocol):
    """Async application port for content-addressed blob writes."""

    async def put(
        self,
        chunks: AsyncIterable[bytes],
        *,
        media_type: str | None = None,
        original_name: str | None = None,
        expected_sha256: str | None = None,
    ) -> BlobReference: ...


BlobStore = BlobStorage

__all__ = [
    "BlobIntegrityError",
    "BlobReference",
    "BlobSizeLimitExceeded",
    "BlobStorage",
    "BlobStorageError",
    "BlobStore",
    "HashMismatchError",
    "InvalidBlobDigestError",
    "UnsafeBlobPathError",
    "normalize_digest",
]
