"""Atomic file-backed storage for evaluation runs."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from .models import (
    CaseResult,
    EvaluationDatasetError,
    EvaluationRun,
    RetrievalRunProfile,
)


class JsonEvaluationRunStore:
    """Append-only, atomic JSON store: one file holds every stored run."""

    def __init__(self, path: Path) -> None:
        if path.name in {"", ".", ".."}:
            raise ValueError("evaluation run store path must name a file")
        self._path = path

    def add(self, run: EvaluationRun) -> None:
        if self._path.is_symlink() or self._path.parent.is_symlink():
            raise EvaluationDatasetError("evaluation run store path must not be a symlink")
        runs = self._read()
        if str(run.id) in runs:
            raise EvaluationDatasetError("evaluation run id is already stored")
        runs[str(run.id)] = _encode(run)
        self._write(runs)

    def get(self, run_id: UUID) -> EvaluationRun | None:
        raw = self._read().get(str(run_id))
        return _decode(raw) if raw is not None else None

    def all(self) -> tuple[EvaluationRun, ...]:
        return tuple(_decode(raw) for raw in self._read().values())

    def _read(self) -> dict[str, Any]:
        if not self._path.exists():
            return {}
        try:
            value = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise EvaluationDatasetError("evaluation run store could not be read") from error
        if not isinstance(value, dict):
            raise EvaluationDatasetError("evaluation run store has invalid structure")
        return value

    def _write(self, runs: dict[str, Any]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{self._path.name}.", suffix=".tmp", dir=self._path.parent
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(runs, handle, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, self._path)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)


def _encode(run: EvaluationRun) -> dict[str, Any]:
    return {
        "id": str(run.id),
        "dataset_id": run.dataset_id,
        "dataset_version": run.dataset_version,
        "started_at": run.started_at.isoformat(),
        "run_profile": {
            "embedding_profile_digest": run.run_profile.embedding_profile_digest,
            "sparse_profile_version": run.run_profile.sparse_profile_version,
            "index_alias": run.run_profile.index_alias,
            "index_collection_version": run.run_profile.index_collection_version,
            "reranker_profile_digest": run.run_profile.reranker_profile_digest,
        },
        "case_results": [
            {
                "case_id": result.case_id,
                "retrieved_chunk_ids": [str(value) for value in result.retrieved_chunk_ids],
                "matched_expected_ids": [str(value) for value in result.matched_expected_ids],
                "missing_expected_ids": [str(value) for value in result.missing_expected_ids],
                "unexpected_ids": [str(value) for value in result.unexpected_ids],
            }
            for result in run.case_results
        ],
    }


def _decode(raw: Any) -> EvaluationRun:
    if not isinstance(raw, dict):
        raise EvaluationDatasetError("evaluation run store contains an invalid run")
    try:
        profile_raw = raw["run_profile"]
        run_profile = RetrievalRunProfile(
            embedding_profile_digest=str(profile_raw["embedding_profile_digest"]),
            sparse_profile_version=str(profile_raw["sparse_profile_version"]),
            index_alias=str(profile_raw["index_alias"]),
            index_collection_version=str(profile_raw["index_collection_version"]),
            reranker_profile_digest=(
                str(profile_raw["reranker_profile_digest"])
                if profile_raw.get("reranker_profile_digest") is not None
                else None
            ),
        )
        case_results = tuple(
            CaseResult(
                case_id=str(result["case_id"]),
                retrieved_chunk_ids=tuple(UUID(value) for value in result["retrieved_chunk_ids"]),
                matched_expected_ids=tuple(
                    UUID(value) for value in result["matched_expected_ids"]
                ),
                missing_expected_ids=tuple(
                    UUID(value) for value in result["missing_expected_ids"]
                ),
                unexpected_ids=tuple(UUID(value) for value in result["unexpected_ids"]),
            )
            for result in raw["case_results"]
        )
        return EvaluationRun(
            id=UUID(str(raw["id"])),
            dataset_id=str(raw["dataset_id"]),
            dataset_version=str(raw["dataset_version"]),
            run_profile=run_profile,
            started_at=datetime.fromisoformat(str(raw["started_at"])).astimezone(UTC),
            case_results=case_results,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise EvaluationDatasetError("evaluation run store contains an invalid run") from error


__all__ = ["JsonEvaluationRunStore"]
