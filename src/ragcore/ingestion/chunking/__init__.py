"""Structure-aware deterministic chunking."""

from ragcore.ingestion.chunking.models import (
    PROFILE_SPECS,
    Chunk,
    ChunkingResult,
    ChunkProfile,
)
from ragcore.ingestion.chunking.service import StructureAwareChunker

__all__ = [
    "PROFILE_SPECS",
    "Chunk",
    "ChunkProfile",
    "ChunkingResult",
    "StructureAwareChunker",
]
