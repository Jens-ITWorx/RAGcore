"""Deterministic evaluation runner producing storable retrieval results."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from uuid import UUID, uuid4

from .models import (
    MAX_RETRIEVED_PER_CASE,
    CaseResult,
    EvaluationDataset,
    EvaluationDatasetError,
    EvaluationRun,
    RetrievalRunProfile,
)
from .ports import EvaluationRetriever


def utc_now() -> datetime:
    return datetime.now(UTC)


class EvaluationRunner:
    """Execute every case in a dataset against one retriever and record the run.

    The runner performs no scoring itself (recall/MRR/nDCG are a later
    concern); it only records what was retrieved versus what was expected per
    case, so metrics can be computed deterministically and repeatedly from
    the same stored run.
    """

    def __init__(
        self,
        retriever: EvaluationRetriever,
        *,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._retriever = retriever
        self._clock = clock

    async def run(
        self,
        dataset: EvaluationDataset,
        *,
        run_profile: RetrievalRunProfile,
        run_id: UUID | None = None,
    ) -> EvaluationRun:
        started = self._clock()
        case_results: list[CaseResult] = []
        for case in dataset.cases:
            retrieved = tuple(await self._retriever.retrieve(case))
            if len(retrieved) > MAX_RETRIEVED_PER_CASE:
                raise EvaluationDatasetError(
                    f"retriever returned more than the bounded limit for case {case.id!r}"
                )
            expected = set(case.expected_chunk_ids)
            retrieved_set = set(retrieved)
            case_results.append(
                CaseResult(
                    case_id=case.id,
                    retrieved_chunk_ids=retrieved,
                    matched_expected_ids=tuple(sorted(expected & retrieved_set, key=str)),
                    missing_expected_ids=tuple(sorted(expected - retrieved_set, key=str)),
                    unexpected_ids=tuple(sorted(retrieved_set - expected, key=str)),
                )
            )
        return EvaluationRun(
            id=run_id if run_id is not None else uuid4(),
            dataset_id=dataset.id,
            dataset_version=dataset.version,
            run_profile=run_profile,
            started_at=started,
            case_results=tuple(case_results),
        )


__all__ = ["EvaluationRunner", "utc_now"]
