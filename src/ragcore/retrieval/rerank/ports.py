"""Application-facing reranker port."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol


class Reranker(Protocol):
    """One bounded local reranking provider for a pinned model revision."""

    async def score(self, query: str, documents: Sequence[str]) -> tuple[float, ...]: ...


__all__ = ["Reranker"]
