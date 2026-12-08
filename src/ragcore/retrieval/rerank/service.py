"""Bounded rerank orchestration with deterministic degraded fallback."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Callable, Sequence

from ragcore.infrastructure.models.reranker.models import RerankerProfile

from .models import (
    DEFAULT_MAX_RERANK_RESULTS,
    MAX_RERANK_CANDIDATES,
    RerankCandidateInput,
    RerankedCandidate,
    RerankOutcomeState,
    RerankProviderError,
    RerankResult,
)
from .ports import Reranker

logger = logging.getLogger(__name__)

Clock = Callable[[], float]


class RerankService:
    """Rerank fused candidates within a hard timeout; degrade to fused order otherwise.

    The candidate/result limits and the timeout are enforced here, at the
    orchestration layer, regardless of what a given ``Reranker`` implementation
    does internally: a slow, failing or malformed provider can never block the
    retrieval pipeline beyond ``profile.timeout_seconds``, and the fused ranking
    (already deterministic and safe) is always the fallback.
    """

    def __init__(
        self,
        profile: RerankerProfile,
        reranker: Reranker,
        *,
        clock: Clock = time.monotonic,
    ) -> None:
        self._timeout_seconds = profile.timeout_seconds
        self._reranker = reranker
        self._clock = clock

    async def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidateInput],
        *,
        result_limit: int = DEFAULT_MAX_RERANK_RESULTS,
    ) -> RerankResult:
        if not query:
            raise ValueError("rerank query must not be empty")
        if len(candidates) > MAX_RERANK_CANDIDATES:
            raise ValueError("rerank candidate input exceeds the bounded limit")
        if not 1 <= result_limit <= MAX_RERANK_CANDIDATES:
            raise ValueError("result_limit is outside the bounded range")

        started = self._clock()
        if not candidates:
            return RerankResult(candidates=(), state=RerankOutcomeState.RERANKED, elapsed_ms=0.0)

        texts = tuple(item.text for item in candidates)
        try:
            scores = await asyncio.wait_for(
                self._reranker.score(query, texts), timeout=self._timeout_seconds
            )
        except TimeoutError:
            return self._degraded(candidates, result_limit, started, "rerank_timeout")
        except RerankProviderError as error:
            logger.warning("rerank_provider_unavailable", extra={"error_code": error.code})
            return self._degraded(candidates, result_limit, started, error.code)

        if len(scores) != len(candidates) or any(
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            for score in scores
        ):
            return self._degraded(
                candidates, result_limit, started, "rerank_response_invalid"
            )

        scored = sorted(
            enumerate(zip(candidates, scores, strict=True)),
            key=lambda entry: (-float(entry[1][1]), entry[0]),
        )
        top = scored[:result_limit]
        reranked = tuple(
            RerankedCandidate(fused=item.fused, rerank_score=float(score), rerank_rank=position)
            for position, (_, (item, score)) in enumerate(top, start=1)
        )
        elapsed_ms = max(0.0, (self._clock() - started) * 1000)
        return RerankResult(
            candidates=reranked, state=RerankOutcomeState.RERANKED, elapsed_ms=elapsed_ms
        )

    def _degraded(
        self,
        candidates: Sequence[RerankCandidateInput],
        result_limit: int,
        started: float,
        code: str,
    ) -> RerankResult:
        top = tuple(candidates)[:result_limit]
        fallback = tuple(
            RerankedCandidate(fused=item.fused, rerank_score=None, rerank_rank=position)
            for position, item in enumerate(top, start=1)
        )
        elapsed_ms = max(0.0, (self._clock() - started) * 1000)
        return RerankResult(
            candidates=fallback,
            state=RerankOutcomeState.DEGRADED,
            elapsed_ms=elapsed_ms,
            degradation_code=code,
        )


__all__ = ["RerankService"]
