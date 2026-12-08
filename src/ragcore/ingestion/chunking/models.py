"""Immutable chunk values and stable profile definitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from uuid import UUID


class ChunkProfile(StrEnum):
    PROSE = "prose-v1"
    RUNBOOK = "runbook-v1"
    CODE = "code-v1"
    TABLE = "table-v1"


@dataclass(frozen=True, slots=True)
class ChunkProfileSpec:
    name: ChunkProfile
    target_tokens: int
    max_tokens: int

    def __post_init__(self) -> None:
        if self.target_tokens < 1 or self.max_tokens < self.target_tokens:
            raise ValueError("chunk profile token limits are invalid")


PROFILE_SPECS: dict[ChunkProfile, ChunkProfileSpec] = {
    ChunkProfile.PROSE: ChunkProfileSpec(ChunkProfile.PROSE, 750, 1200),
    ChunkProfile.RUNBOOK: ChunkProfileSpec(ChunkProfile.RUNBOOK, 750, 1200),
    ChunkProfile.CODE: ChunkProfileSpec(ChunkProfile.CODE, 750, 1200),
    ChunkProfile.TABLE: ChunkProfileSpec(ChunkProfile.TABLE, 750, 1200),
}


@dataclass(frozen=True, slots=True)
class Chunk:
    """One parent or retrieval child chunk with immutable lineage."""

    id: UUID
    document_version_id: UUID
    profile_version: ChunkProfile
    structure_path: str
    content: str
    token_count: int
    parent_id: UUID | None = None
    source_structure_path: str = ""
    metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.document_version_id.int == 0:
            raise ValueError("document_version_id must not be nil")
        if not self.structure_path.startswith("/") or (
            not self.content and self.token_count
        ):
            raise ValueError("chunk structure path/content is invalid")
        if self.token_count < 0:
            raise ValueError("token_count must not be negative")


@dataclass(frozen=True, slots=True)
class ChunkingResult:
    document_version_id: UUID
    profile: ChunkProfile
    chunks: tuple[Chunk, ...]


__all__ = [
    "PROFILE_SPECS",
    "Chunk",
    "ChunkProfile",
    "ChunkProfileSpec",
    "ChunkingResult",
]
