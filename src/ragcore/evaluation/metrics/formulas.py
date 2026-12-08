"""Standard binary-relevance information-retrieval metric formulas.

Every function here is pure and deterministic: given the same ranked
``retrieved`` sequence and ``relevant`` set, the result never varies. A
non-empty ``relevant`` set is a precondition (a case with no relevant items
is not a ranking-quality question at all); the calculator layer decides how
such cases are handled during aggregation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence, Set
from uuid import UUID

MAX_RANKED_ITEMS = 1_000


def _validate(retrieved: Sequence[UUID], relevant: Set[UUID], k: int) -> None:
    if not relevant:
        raise ValueError("relevant must not be empty")
    if len(retrieved) > MAX_RANKED_ITEMS:
        raise ValueError("retrieved exceeds the bounded limit")
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")


def recall_at_k(retrieved: Sequence[UUID], relevant: Set[UUID], k: int) -> float:
    """Fraction of relevant items found within the top ``k`` retrieved items."""

    _validate(retrieved, relevant, k)
    found = len(set(retrieved[:k]) & relevant)
    return found / len(relevant)


def reciprocal_rank(retrieved: Sequence[UUID], relevant: Set[UUID]) -> float:
    """1/rank of the first relevant item, or 0.0 if none was retrieved."""

    _validate(retrieved, relevant, k=1)
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[UUID], relevant: Set[UUID], k: int) -> float:
    """Binary-relevance normalized discounted cumulative gain at ``k``.

    ``DCG@k = sum(1 / log2(rank + 1))`` over retrieved relevant items within
    the top ``k``; ``IDCG@k`` is the same sum for the ideal ordering (every
    relevant item first). ``nDCG@k = DCG@k / IDCG@k``, or ``0.0`` if
    ``IDCG@k`` is zero (impossible here since ``relevant`` is non-empty, but
    kept explicit for clarity).
    """

    _validate(retrieved, relevant, k)
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, item in enumerate(retrieved[:k], start=1)
        if item in relevant
    )
    ideal_hits = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


__all__ = ["MAX_RANKED_ITEMS", "ndcg_at_k", "recall_at_k", "reciprocal_rank"]
