"""Evaluation-facing retrieval port."""

from __future__ import annotations

from typing import Protocol
from uuid import UUID

from .models import EvaluationCase


class EvaluationRetriever(Protocol):
    """Return the deterministic set of chunk ids retrieved for one case.

    Implementations may be a fixture/offline corpus (for reproducible,
    infrastructure-free evaluation runs) or a real retrieval pipeline; the
    runner does not care which, as long as the same case always yields the
    same result for the same underlying corpus/profile revision.
    """

    async def retrieve(self, case: EvaluationCase) -> tuple[UUID, ...]: ...


__all__ = ["EvaluationRetriever"]
