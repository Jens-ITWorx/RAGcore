"""Typed content-security requests and fail-closed decisions."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID


class SecurityDisposition(StrEnum):
    ACCEPTED = "accepted"
    QUARANTINED = "quarantined"


class QuarantineReason(StrEnum):
    DISALLOWED_MEDIA_TYPE = "disallowed_media_type"
    MIME_MISMATCH = "mime_mismatch"
    INVALID_CONTENT = "invalid_content"
    SIZE_LIMIT = "size_limit"
    ARCHIVE_DEPTH_LIMIT = "archive_depth_limit"
    ARCHIVE_RATIO_LIMIT = "archive_ratio_limit"
    ARCHIVE_SIZE_LIMIT = "archive_size_limit"
    ARCHIVE_INVALID = "archive_invalid"


class QuarantinedContentError(RuntimeError):
    """Raised when quarantined bytes are requested by a downstream parser/index."""


@dataclass(frozen=True, slots=True)
class ContentSecurityRequest:
    """Content and non-secret provenance required for one security decision."""

    workspace_id: UUID
    source_id: UUID | None
    content: bytes
    declared_media_type: str
    original_name: str
    trace_id: str
    correlation_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.workspace_id, UUID):
            raise ValueError("workspace_id must be a UUID")
        if self.source_id is not None and not isinstance(self.source_id, UUID):
            raise ValueError("source_id must be a UUID")
        if not isinstance(self.content, bytes):
            raise TypeError("content must be bytes")
        for value, name, maximum in (
            (self.declared_media_type, "declared_media_type", 128),
            (self.original_name, "original_name", 255),
            (self.trace_id, "trace_id", 128),
        ):
            if not isinstance(value, str) or not value or len(value) > maximum or "\x00" in value:
                raise ValueError(f"{name} must be non-empty, bounded and NUL-free")
        if self.correlation_id is not None and (
            not self.correlation_id
            or len(self.correlation_id) > 128
            or "\x00" in self.correlation_id
        ):
            raise ValueError("correlation_id must be bounded and NUL-free")


@dataclass(frozen=True, slots=True)
class SecurityDecision:
    """Audited decision whose downstream release is impossible after quarantine."""

    disposition: SecurityDisposition
    reason: QuarantineReason | None
    detected_media_type: str | None
    size_bytes: int
    sha256: str
    _safe_content: bytes | None

    @property
    def is_quarantined(self) -> bool:
        return self.disposition is SecurityDisposition.QUARANTINED

    def release_for_parser(self) -> bytes:
        """Release bytes only for an accepted security decision."""

        if self.is_quarantined or self._safe_content is None:
            raise QuarantinedContentError("quarantined content cannot reach parser or index")
        return self._safe_content

    @staticmethod
    def digest(content: bytes) -> str:
        return hashlib.sha256(content).hexdigest()


__all__ = [
    "ContentSecurityRequest",
    "QuarantineReason",
    "QuarantinedContentError",
    "SecurityDecision",
    "SecurityDisposition",
]
