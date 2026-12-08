"""JsonEvaluationRunStore: atomic persistence and exact round-trip."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from ragcore.evaluation import (
    CaseResult,
    EvaluationDatasetError,
    EvaluationRun,
    JsonEvaluationRunStore,
    RetrievalRunProfile,
)


def make_run(run_id=None) -> EvaluationRun:
    return EvaluationRun(
        id=run_id or uuid4(),
        dataset_id="offline",
        dataset_version="v1",
        run_profile=RetrievalRunProfile(
            embedding_profile_digest="a" * 64,
            sparse_profile_version="lexical-v1",
            index_alias="rag_dense_hybrid_active",
            index_collection_version="v1",
        ),
        started_at=datetime(2026, 8, 2, tzinfo=UTC),
        case_results=(
            CaseResult(
                case_id="case-1",
                retrieved_chunk_ids=(uuid4(),),
                matched_expected_ids=(),
                missing_expected_ids=(uuid4(),),
                unexpected_ids=(),
            ),
        ),
    )


def test_stored_run_round_trips_exactly(tmp_path: Path) -> None:
    store = JsonEvaluationRunStore(tmp_path / "runs.json")
    run = make_run()

    store.add(run)

    recovered_store = JsonEvaluationRunStore(tmp_path / "runs.json")
    assert recovered_store.get(run.id) == run


def test_missing_run_returns_none(tmp_path: Path) -> None:
    store = JsonEvaluationRunStore(tmp_path / "runs.json")
    assert store.get(uuid4()) is None


def test_duplicate_run_id_is_rejected(tmp_path: Path) -> None:
    store = JsonEvaluationRunStore(tmp_path / "runs.json")
    run = make_run()
    store.add(run)

    with pytest.raises(EvaluationDatasetError, match="already stored"):
        store.add(run)


def test_all_returns_every_stored_run(tmp_path: Path) -> None:
    store = JsonEvaluationRunStore(tmp_path / "runs.json")
    first, second = make_run(), make_run()
    store.add(first)
    store.add(second)

    stored_ids = {run.id for run in store.all()}
    assert stored_ids == {first.id, second.id}
