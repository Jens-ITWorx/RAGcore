"""Load and validate versioned evaluation datasets from JSON files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import UUID

from .models import (
    AnswerabilityStatus,
    EvaluationCase,
    EvaluationDataset,
    EvaluationDatasetError,
    ReviewStatus,
)

MAX_DATASET_FILE_BYTES = 4 * 1024 * 1024


def load_dataset(path: Path) -> EvaluationDataset:
    """Parse and validate one dataset JSON file matching ``evaluation/schema/``."""

    if path.is_symlink():
        raise EvaluationDatasetError("dataset path must not be a symlink")
    try:
        raw_bytes = path.read_bytes()
    except OSError as error:
        raise EvaluationDatasetError("dataset file could not be read") from error
    if len(raw_bytes) > MAX_DATASET_FILE_BYTES:
        raise EvaluationDatasetError("dataset file exceeds the bounded size limit")
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise EvaluationDatasetError("dataset file is not valid UTF-8 JSON") from error
    return _parse_dataset(payload)


def _parse_dataset(payload: Any) -> EvaluationDataset:
    if not isinstance(payload, dict):
        raise EvaluationDatasetError("dataset must be a JSON object")
    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list):
        raise EvaluationDatasetError("dataset cases must be a JSON array")
    return EvaluationDataset(
        id=_require_str(payload, "id"),
        version=_require_str(payload, "version"),
        description=str(payload.get("description", "")),
        cases=tuple(_parse_case(raw_case) for raw_case in raw_cases),
    )


def _parse_case(raw_case: Any) -> EvaluationCase:
    if not isinstance(raw_case, dict):
        raise EvaluationDatasetError("case must be a JSON object")
    try:
        expected_answerability = AnswerabilityStatus(
            _require_str(raw_case, "expected_answerability")
        )
    except ValueError as error:
        raise EvaluationDatasetError("expected_answerability is not documented") from error
    return EvaluationCase(
        id=_require_str(raw_case, "id"),
        question=_require_str(raw_case, "question"),
        language=_require_str(raw_case, "language"),
        expected_answerability=expected_answerability,
        requested_space_ids=_uuid_tuple(raw_case, "requested_space_ids"),
        expected_document_ids=_uuid_tuple(raw_case, "expected_document_ids"),
        expected_chunk_ids=_uuid_tuple(raw_case, "expected_chunk_ids"),
        required_facts=_str_tuple(raw_case, "required_facts"),
        forbidden_claims=_str_tuple(raw_case, "forbidden_claims"),
        tags=_str_tuple(raw_case, "tags"),
        label_provenance=_string_mapping(raw_case, "label_provenance"),
        critical=_bool(raw_case, "critical", default=False),
        review_status=_review_status(raw_case),
    )


def _require_str(payload: dict[str, Any], field_name: str) -> str:
    value = payload.get(field_name)
    if not isinstance(value, str):
        raise EvaluationDatasetError(f"{field_name} must be a string")
    return value


def _uuid_tuple(payload: dict[str, Any], field_name: str) -> tuple[UUID, ...]:
    values = payload.get(field_name, [])
    if not isinstance(values, list):
        raise EvaluationDatasetError(f"{field_name} must be a JSON array")
    try:
        return tuple(UUID(str(value)) for value in values)
    except (TypeError, ValueError) as error:
        raise EvaluationDatasetError(f"{field_name} must contain UUID strings") from error


def _str_tuple(payload: dict[str, Any], field_name: str) -> tuple[str, ...]:
    values = payload.get(field_name, [])
    if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
        raise EvaluationDatasetError(f"{field_name} must be an array of strings")
    return tuple(values)


def _string_mapping(payload: dict[str, Any], field_name: str) -> dict[str, str]:
    value = payload.get(field_name, {})
    if not isinstance(value, dict) or any(
        not isinstance(key, str) or not isinstance(item, str) for key, item in value.items()
    ):
        raise EvaluationDatasetError(f"{field_name} must be an object of strings")
    return value


def _bool(payload: dict[str, Any], field_name: str, *, default: bool) -> bool:
    value = payload.get(field_name, default)
    if not isinstance(value, bool):
        raise EvaluationDatasetError(f"{field_name} must be a boolean")
    return value


def _review_status(payload: dict[str, Any]) -> ReviewStatus:
    value = payload.get("review_status", "unreviewed")
    if value == "unreviewed":
        return "unreviewed"
    if value == "reviewed":
        return "reviewed"
    if value == "approved":
        return "approved"
    raise EvaluationDatasetError("review_status is not documented")


__all__ = ["MAX_DATASET_FILE_BYTES", "load_dataset"]
