"""Immutable citation values and deterministic identity."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from types import MappingProxyType
from uuid import UUID, uuid5

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_MAX_LOCATION_ITEMS = 32
_MAX_EXCERPT_BYTES = 131_072


@dataclass(frozen=True, slots=True)
class Citation:
    """An immutable, version-pinned citation with a stable identity."""

    id: UUID
    workspace_id: UUID
    space_id: UUID
    document_id: UUID
    document_version_id: UUID
    chunk_id: UUID
    parent_chunk_id: UUID | None
    location: Mapping[str, int | str]
    excerpt: str
    excerpt_checksum: str
    source_uri: str
    acquired_at: datetime
    retrieval_run_id: UUID
    index_alias: str
    profile_version: str

    @classmethod
    def create(
        cls,
        *,
        workspace_id: UUID,
        space_id: UUID,
        document_id: UUID,
        document_version_id: UUID,
        chunk_id: UUID,
        parent_chunk_id: UUID | None,
        location: Mapping[str, int | str],
        excerpt: str,
        source_uri: str,
        acquired_at: datetime,
        retrieval_run_id: UUID,
        index_alias: str,
        profile_version: str,
    ) -> Citation:
        if acquired_at.tzinfo is None or acquired_at.utcoffset() is None:
            raise ValueError("acquired_at must be timezone-aware")
        normalized_acquired_at = acquired_at.astimezone(UTC)
        checksum = hashlib.sha256(excerpt.encode("utf-8")).hexdigest()
        normalized_location = _normalize_location(location)
        return cls(
            id=uuid5(
                document_version_id,
                _citation_identity(
                    workspace_id=workspace_id,
                    space_id=space_id,
                    document_id=document_id,
                    document_version_id=document_version_id,
                    chunk_id=chunk_id,
                    parent_chunk_id=parent_chunk_id,
                    location=normalized_location,
                    excerpt_checksum=checksum,
                    source_uri=source_uri,
                    acquired_at=normalized_acquired_at,
                    retrieval_run_id=retrieval_run_id,
                    index_alias=index_alias,
                    profile_version=profile_version,
                ),
            ),
            workspace_id=workspace_id,
            space_id=space_id,
            document_id=document_id,
            document_version_id=document_version_id,
            chunk_id=chunk_id,
            parent_chunk_id=parent_chunk_id,
            location=normalized_location,
            excerpt=excerpt,
            excerpt_checksum=checksum,
            source_uri=source_uri,
            acquired_at=normalized_acquired_at,
            retrieval_run_id=retrieval_run_id,
            index_alias=index_alias,
            profile_version=profile_version,
        )

    def __post_init__(self) -> None:
        for field_name in (
            "id",
            "workspace_id",
            "space_id",
            "document_id",
            "document_version_id",
            "chunk_id",
            "retrieval_run_id",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, UUID) or value.int == 0:
                raise ValueError(f"{field_name} must be a non-nil UUID")
        if self.parent_chunk_id is not None and (
            not isinstance(self.parent_chunk_id, UUID) or self.parent_chunk_id.int == 0
        ):
            raise ValueError("parent_chunk_id must not be nil")
        if not isinstance(self.location, Mapping):
            raise ValueError("location must be a mapping")
        normalized_location = _normalize_location(self.location)
        object.__setattr__(self, "location", MappingProxyType(normalized_location))
        if not self.excerpt or len(self.excerpt.encode("utf-8")) > _MAX_EXCERPT_BYTES:
            raise ValueError("excerpt must be non-empty and bounded")
        if not _HEX64.fullmatch(self.excerpt_checksum):
            raise ValueError("excerpt_checksum must be lowercase SHA-256")
        expected_checksum = hashlib.sha256(self.excerpt.encode("utf-8")).hexdigest()
        if self.excerpt_checksum != expected_checksum:
            raise ValueError("excerpt_checksum does not match excerpt")
        if not self.source_uri or len(self.source_uri) > 2048 or chr(0) in self.source_uri:
            raise ValueError("source_uri must be bounded and non-empty")
        if self.acquired_at.tzinfo is None or self.acquired_at.utcoffset() is None:
            raise ValueError("acquired_at must be timezone-aware")
        normalized_acquired_at = self.acquired_at.astimezone(UTC)
        object.__setattr__(self, "acquired_at", normalized_acquired_at)
        for value, field_name in (
            (self.index_alias, "index_alias"),
            (self.profile_version, "profile_version"),
        ):
            if not value or len(value) > 256 or chr(0) in value:
                raise ValueError(f"{field_name} must be bounded and non-empty")
        expected_id = uuid5(
            self.document_version_id,
            _citation_identity(
                workspace_id=self.workspace_id,
                space_id=self.space_id,
                document_id=self.document_id,
                document_version_id=self.document_version_id,
                chunk_id=self.chunk_id,
                parent_chunk_id=self.parent_chunk_id,
                location=normalized_location,
                excerpt_checksum=self.excerpt_checksum,
                source_uri=self.source_uri,
                acquired_at=normalized_acquired_at,
                retrieval_run_id=self.retrieval_run_id,
                index_alias=self.index_alias,
                profile_version=self.profile_version,
            ),
        )
        if self.id != expected_id:
            raise ValueError("id does not match immutable citation inputs")


def _citation_identity(
    *,
    workspace_id: UUID,
    space_id: UUID,
    document_id: UUID,
    document_version_id: UUID,
    chunk_id: UUID,
    parent_chunk_id: UUID | None,
    location: Mapping[str, int | str],
    excerpt_checksum: str,
    source_uri: str,
    acquired_at: datetime,
    retrieval_run_id: UUID,
    index_alias: str,
    profile_version: str,
) -> str:
    return "|".join(
        (
            "citation-v1",
            str(workspace_id),
            str(space_id),
            str(document_id),
            str(document_version_id),
            str(chunk_id),
            str(parent_chunk_id) if parent_chunk_id else "",
            repr(sorted(location.items())),
            excerpt_checksum,
            source_uri,
            acquired_at.isoformat(),
            str(retrieval_run_id),
            index_alias,
            profile_version,
        )
    )


def _normalize_location(
    location: Mapping[str, int | str],
) -> dict[str, int | str]:
    if len(location) > _MAX_LOCATION_ITEMS:
        raise ValueError("location has too many entries")
    normalized: dict[str, int | str] = {}
    for key, value in location.items():
        if (
            not isinstance(key, str)
            or not key
            or len(key) > 128
            or chr(0) in key
            or isinstance(value, bool)
            or not isinstance(value, (int, str))
            or (isinstance(value, str) and len(value) > 512)
            or (isinstance(value, str) and chr(0) in value)
        ):
            raise ValueError("location contains an invalid value")
        normalized[key] = value
    return dict(sorted(normalized.items()))


__all__ = ["Citation"]