"""Typed bounded reranking values and explicit degraded fallback."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from ragcore.retrieval.ranking.rrf import FusedCandidate

MAX_RERANK_CANDIDATES = 40
DEFAULT_MAX_RERANK_RESULTS = 10


class RerankOutcomeState(StrEnum):
    RERANKED = "reranked"
    DEGRADED = "degraded"


class RerankProviderError(RuntimeError):
    """Expected reranker-provider failure that is safe to expose as degraded metadata."""

    def __init__(self, code: str) -> None:
        if not code or not code.replace("_", "").isalnum() or len(code) > 64:
            raise ValueError("rerank provider error code must be a short safe identifier")
        self.code = code
        super().__init__(code)


@dataclass(frozen=True, slots=True)
class RerankCandidateInput:
    """One fused candidate plus the passage text needed to score it against a query."""

    fused: FusedCandidate
    text: str

    def __post_init__(self) -> None:
        if not self.text:
            raise ValueError("rerank candidate text must not be empty")


@dataclass(frozen=True, slots=True)
class RerankedCandidate:
    """A fused candidate placed in its final position, scored or degraded."""

    fused: FusedCandidate
    rerank_score: float | None
    rerank_rank: int

    def __post_init__(self) -> None:
        if type(self.rerank_rank) is not int or self.rerank_rank < 1:
            raise ValueError("rerank_rank must be positive")
        if self.rerank_score is not None and not math.isfinite(self.rerank_score):
            raise ValueError("rerank_score must be finite when present")


@dataclass(frozen=True, slots=True)
class RerankResult:
    """The outcome of one bounded rerank attempt; never a calibrated probability."""

    candidates: tuple[RerankedCandidate, ...]
    state: RerankOutcomeState
    elapsed_ms: float
    degradation_code: str | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.elapsed_ms) or self.elapsed_ms < 0:
            raise ValueError("elapsed_ms must be finite and non-negative")
        if self.state is RerankOutcomeState.RERANKED and self.degradation_code is not None:
            raise ValueError("a reranked result must not carry a degradation code")
        if self.state is RerankOutcomeState.DEGRADED and not self.degradation_code:
            raise ValueError("a degraded result must carry a degradation code")
        if self.state is RerankOutcomeState.RERANKED and any(
            item.rerank_score is None for item in self.candidates
        ):
            raise ValueError("a reranked result must score every candidate")
        if self.state is RerankOutcomeState.DEGRADED and any(
            item.rerank_score is not None for item in self.candidates
        ):
            raise ValueError("a degraded result must not carry rerank scores")

    @property
    def degraded(self) -> bool:
        return self.state is RerankOutcomeState.DEGRADED


__all__ = [
    "DEFAULT_MAX_RERANK_RESULTS",
    "MAX_RERANK_CANDIDATES",
    "RerankCandidateInput",
    "RerankOutcomeState",
    "RerankProviderError",
    "RerankResult",
    "RerankedCandidate",
]
