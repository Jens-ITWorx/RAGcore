"""Typed values for the consistent backup pipeline.

The manifest is built through an explicit field allowlist
(:meth:`BackupManifest.to_json_dict`) rather than a generic serialization
of whatever the caller passes in -- secrets can never reach a backup
manifest because there is no code path that would copy an arbitrary
mapping (like ``Settings``) into it in the first place.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum


class BackupError(RuntimeError):
    """Base error for the backup pipeline; never leaks secret material."""


class BackupVerificationError(BackupError):
    """A completed artifact's checksum or count did not match expectations."""


class BackupStatus(StrEnum):
    INCOMPLETE = "incomplete"
    COMPLETE = "complete"


@dataclass(frozen=True, slots=True)
class ArtifactChecksum:
    """One backed-up file: its path within the backup set, hash and size."""

    relative_path: str
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        if not self.relative_path:
            raise ValueError("relative_path must not be empty")
        if len(self.sha256) != 64 or not all(c in "0123456789abcdef" for c in self.sha256):
            raise ValueError("sha256 must be a 64-character lowercase hex digest")
        if self.size_bytes < 0:
            raise ValueError("size_bytes must not be negative")


@dataclass(frozen=True, slots=True)
class BackupManifest:
    """Everything needed to verify and later restore one backup set.

    Deliberately excludes anything from ``Settings`` beyond the schema
    revision string -- no connection string, no API key, no secret of any
    kind. ``active_profiles`` records pinned model profile identifiers
    (e.g. ``{"embedding": "hybrid-v1:v3"}``), never a raw model digest or
    provider credential.
    """

    backup_id: str
    status: BackupStatus
    created_at: datetime
    software_version: str
    schema_revision: str
    active_profiles: Mapping[str, str] = field(default_factory=dict)
    postgres_dump: ArtifactChecksum | None = None
    qdrant_snapshots: tuple[ArtifactChecksum, ...] = ()
    collection_aliases: Mapping[str, str] = field(default_factory=dict)
    blob_artifacts: tuple[ArtifactChecksum, ...] = ()
    parsed_artifacts: tuple[ArtifactChecksum, ...] = ()
    counts: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.backup_id:
            raise ValueError("backup_id must not be empty")
        if self.created_at.tzinfo is None:
            raise ValueError("created_at must be timezone-aware")

    def to_json_dict(self) -> dict[str, object]:
        """The exact, explicit set of fields ever written to disk."""

        return {
            "backup_id": self.backup_id,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "software_version": self.software_version,
            "schema_revision": self.schema_revision,
            "active_profiles": dict(self.active_profiles),
            "postgres_dump": _checksum_dict(self.postgres_dump),
            "qdrant_snapshots": [_checksum_dict(item) for item in self.qdrant_snapshots],
            "collection_aliases": dict(self.collection_aliases),
            "blob_artifacts": [_checksum_dict(item) for item in self.blob_artifacts],
            "parsed_artifacts": [_checksum_dict(item) for item in self.parsed_artifacts],
            "counts": dict(self.counts),
        }


def _checksum_dict(checksum: ArtifactChecksum | None) -> dict[str, object] | None:
    if checksum is None:
        return None
    return {
        "relative_path": checksum.relative_path,
        "sha256": checksum.sha256,
        "size_bytes": checksum.size_bytes,
    }


__all__ = [
    "ArtifactChecksum",
    "BackupError",
    "BackupManifest",
    "BackupStatus",
    "BackupVerificationError",
]
