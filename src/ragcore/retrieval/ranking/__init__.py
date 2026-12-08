"""Deterministic retrieval ranking primitives."""

from .rrf import (
    DEFAULT_MAX_FUSED_CANDIDATES,
    DEFAULT_MAX_PER_DOCUMENT,
    DEFAULT_RRF_K,
    FusedCandidate,
    FusionConfig,
    fuse_candidates,
)

__all__ = [
    "DEFAULT_MAX_FUSED_CANDIDATES",
    "DEFAULT_MAX_PER_DOCUMENT",
    "DEFAULT_RRF_K",
    "FusedCandidate",
    "FusionConfig",
    "fuse_candidates",
]
