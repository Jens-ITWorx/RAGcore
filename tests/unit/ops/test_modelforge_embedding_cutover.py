from __future__ import annotations

import hashlib
import json
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from ragcore.application.models.selection import EmbeddingSelectionOperationResult
from ragcore.config import Settings
from ragcore.domain.models import EmbeddingProvider, EmbeddingSelection
from ragcore.ops.modelforge_embedding_cutover import (
    _PROMOTION_EVIDENCE_FIELDS,
    EmbeddingCutoverOperatorError,
    _authorize_operator,
    _read_evidence,
    _redacted_receipt,
    execute,
    parser,
)

_OPERATOR_TOKEN = "operator-token-with-at-least-32-random-characters"


def _rc_settings(tmp_path: Path, *, token_hash: str | None = None) -> Settings:
    return Settings(
        env="rc",
        secret_key="s" * 48,
        api_token_pepper="p" * 48,
        qdrant_api_key="q" * 48,
        database_url="postgresql+psycopg://rc:rc-very-long-random-password@localhost:5432/ragcore_rc",
        public_base_url="https://ragcore-rc.example.test",
        trusted_proxy_ips=("127.0.0.1",),
        blob_root=tmp_path / "blobs",
        parsed_root=tmp_path / "parsed",
        temp_root=tmp_path / "tmp",
        model_state_root=tmp_path / "models",
        embedding_cutover_operator_id=uuid4() if token_hash is not None else None,
        embedding_cutover_operator_token_sha256=token_hash,
    )


def test_parser_requires_bounded_operation_identity_and_evidence_file(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence.json"
    args = parser().parse_args(
        [
            "promote",
            "--expected-generation",
            "7",
            "--operation-id",
            str(uuid4()),
            "--evidence-file",
            str(evidence),
        ]
    )

    assert args.operation == "promote"
    assert args.expected_generation == 7
    assert args.evidence_file == evidence

    with pytest.raises(SystemExit):
        parser().parse_args(
            ["rollback", "--expected-generation", "-1", "--operation-id", str(uuid4())]
        )


def test_parser_rejects_nil_operation_ids() -> None:
    with pytest.raises(SystemExit):
        parser().parse_args(
            [
                "rollback",
                "--expected-generation",
                "0",
                "--operation-id",
                "00000000-0000-0000-0000-000000000000",
                "--evidence-file",
                "evidence.json",
            ]
        )


def test_operator_authentication_requires_rc_configuration_and_exact_secret(tmp_path: Path) -> None:
    expected = hashlib.sha256(_OPERATOR_TOKEN.encode()).hexdigest()
    settings = _rc_settings(tmp_path, token_hash=expected)

    _authorize_operator(settings, _OPERATOR_TOKEN)
    with pytest.raises(EmbeddingCutoverOperatorError, match="authentication failed"):
        _authorize_operator(settings, "wrong-token-value-that-is-long-enough")

    with pytest.raises(EmbeddingCutoverOperatorError, match="identity is not configured"):
        _authorize_operator(_rc_settings(tmp_path), _OPERATOR_TOKEN)

    with pytest.raises(EmbeddingCutoverOperatorError, match="restricted"):
        _authorize_operator(Settings(env="development"), _OPERATOR_TOKEN)


def test_rc_settings_reject_malformed_operator_token_hash() -> None:
    with pytest.raises(ValidationError, match="lowercase SHA-256"):
        Settings(embedding_cutover_operator_token_sha256="not-a-hash")


def test_rc_requires_production_strength_settings() -> None:
    with pytest.raises(ValidationError, match="secret_key"):
        Settings(env="rc", secret_key="development-only-change-me")


def test_rc_operator_identity_and_token_hash_must_be_paired() -> None:
    with pytest.raises(ValidationError, match="must be set together"):
        Settings(embedding_cutover_operator_id=uuid4())
    with pytest.raises(ValidationError, match="must not be the nil UUID"):
        Settings(
            embedding_cutover_operator_id="00000000-0000-0000-0000-000000000000",
            embedding_cutover_operator_token_sha256="a" * 64,
        )


def test_evidence_parser_rejects_unexpected_fields(tmp_path: Path) -> None:
    path = tmp_path / "evidence.json"
    path.write_text(
        json.dumps({"comparison_id": str(uuid4()), "secret": "extra"}), encoding="utf-8"
    )

    with pytest.raises(EmbeddingCutoverOperatorError, match="unexpected field set"):
        _read_evidence(path, expected_fields=_PROMOTION_EVIDENCE_FIELDS)


def test_evidence_parser_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "evidence.json"
    path.write_text('{"operator_id":"a","operator_id":"b"}', encoding="utf-8")

    with pytest.raises(EmbeddingCutoverOperatorError, match="valid JSON"):
        _read_evidence(path, expected_fields=frozenset({"operator_id"}))


def test_receipt_omits_submitted_evidence_and_retains_only_bounded_verification() -> None:
    operation_id = uuid4()
    selection = EmbeddingSelection(
        profile_id=uuid4(),
        profile="rc-candidate",
        version="v2",
        provider=EmbeddingProvider.MODELFORGE,
        model_identifier="rag.embedding@1",
        model_digest="a" * 64,
        dimensions=4,
        embedding_space_id=uuid4(),
        experiment_route_key="lab-candidate-route",
        collection_name="rag_dense_rc-candidate_v2",
    )
    result = EmbeddingSelectionOperationResult(
        operation_id=operation_id,
        generation=9,
        selection=selection,
        evidence={
            "operator_id": str(uuid4()),
            "approval_id": str(uuid4()),
            "reason": "private change note",
            "verification": {
                "gateway_request_ids": [str(uuid4())],
                "verified_point_count": 25,
            },
        },
    )

    receipt = _redacted_receipt("promote", result)

    assert receipt["operation_id"] == str(operation_id)
    assert "operator_id" not in receipt and "approval_id" not in receipt
    assert "private change note" not in json.dumps(receipt)
    assert receipt["verification"]["verified_point_count"] == 25  # type: ignore[index]


@pytest.mark.asyncio
async def test_execute_rejects_non_rc_before_reading_evidence_or_connecting(tmp_path: Path) -> None:
    evidence = tmp_path / "missing-evidence.json"
    arguments = parser().parse_args(
        [
            "promote",
            "--expected-generation",
            "0",
            "--operation-id",
            str(uuid4()),
            "--evidence-file",
            str(evidence),
        ]
    )

    with pytest.raises(EmbeddingCutoverOperatorError, match="restricted"):
        await execute(arguments, settings=Settings(env="development"), operator_token="x" * 40)


@pytest.mark.asyncio
async def test_execute_rejects_evidence_claimed_by_another_operator(tmp_path: Path) -> None:
    token_hash = hashlib.sha256(_OPERATOR_TOKEN.encode()).hexdigest()
    settings = _rc_settings(tmp_path, token_hash=token_hash)
    evidence_path = tmp_path / "promotion.json"
    evidence_path.write_text(
        json.dumps(
            {
                "comparison_id": str(uuid4()),
                "comparison_reviewed": True,
                "comparison_passed": True,
                "operator_id": str(uuid4()),
                "approval_id": str(uuid4()),
                "operator_approved_impact_and_reindex": True,
                "index_operation_id": str(uuid4()),
                "authoritative_reindex_completed": True,
                "collection_identity_pins_verified": True,
                "consumer_smoke_passed": True,
                "candidate_profile_id": str(uuid4()),
                "candidate_experiment_route_key": "lab-candidate-route",
                "gateway_route_key": "lab-candidate-route",
                "gateway_embedding_space_id": str(uuid4()),
                "gateway_dimensions": 4,
            }
        ),
        encoding="utf-8",
    )
    arguments = parser().parse_args(
        [
            "promote",
            "--expected-generation",
            "0",
            "--operation-id",
            str(uuid4()),
            "--evidence-file",
            str(evidence_path),
        ]
    )

    with pytest.raises(EmbeddingCutoverOperatorError, match="authenticated identity"):
        await execute(arguments, settings=settings, operator_token=_OPERATOR_TOKEN)


@pytest.mark.asyncio
async def test_execute_rejects_invalid_evidence_before_connecting(tmp_path: Path) -> None:
    token_hash = hashlib.sha256(_OPERATOR_TOKEN.encode()).hexdigest()
    settings = _rc_settings(tmp_path, token_hash=token_hash)
    evidence_path = tmp_path / "malformed.json"
    evidence_path.write_text("not-json", encoding="utf-8")
    arguments = parser().parse_args(
        [
            "rollback",
            "--expected-generation",
            "3",
            "--operation-id",
            str(uuid4()),
            "--evidence-file",
            str(evidence_path),
        ]
    )

    with pytest.raises(EmbeddingCutoverOperatorError, match="not valid JSON"):
        await execute(arguments, settings=settings, operator_token=_OPERATOR_TOKEN)
