"""A deterministic, offline evaluation retriever backed by a fixed corpus mapping."""

from __future__ import annotations

from collections.abc import Mapping
from uuid import UUID

from .models import MAX_RETRIEVED_PER_CASE, EvaluationCase, EvaluationDatasetError


class FixtureCorpusRetriever:
    """Look up canned, deterministic retrieval results by case id.

    This is the reference implementation of "the runner works offline with a
    fixture corpus": no network, database, or Qdrant access is involved, and
    the same case id always returns the exact same chunk ids.
    """

    def __init__(self, corpus: Mapping[str, tuple[UUID, ...]]) -> None:
        for case_id, chunk_ids in corpus.items():
            if len(chunk_ids) > MAX_RETRIEVED_PER_CASE:
                raise EvaluationDatasetError(
                    f"fixture corpus entry {case_id!r} exceeds the bounded retrieval limit"
                )
        self._corpus = dict(corpus)

    async def retrieve(self, case: EvaluationCase) -> tuple[UUID, ...]:
        return self._corpus.get(case.id, ())


__all__ = ["FixtureCorpusRetriever"]
