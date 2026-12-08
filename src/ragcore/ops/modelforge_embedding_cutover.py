"""RC-only, authenticated operator activation and rollback for embeddings.

This local CLI is the only mutation entrypoint for the durable selection. It
never changes a ModelForge route or Qdrant alias. Evidence JSON contains
operator attestations; live external qualification remains a separate gate.
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import hashlib
import hmac
import json
import stat
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Final
from uuid import UUID

import httpx
from qdrant_client import AsyncQdrantClient
from sqlalchemy.ext.asyncio import AsyncEngine

from ragcore.application.models.selection import (
    EmbeddingCutoverEvidence,
    EmbeddingRollbackEvidence,
    EmbeddingSelectionOperationResult,
    EmbeddingSelectionService,
)
from ragcore.config import Settings, get_settings
from ragcore.domain.models import EmbeddingProvider, EmbeddingSelection
from ragcore.infrastructure.database import create_database_engine, create_session_factory
from ragcore.infrastructure.database.profiles import PostgresEmbeddingSelectionStore
from ragcore.infrastructure.models.embedding_factory import create_embedding_adapter_factory
from ragcore.infrastructure.models.persistence import JsonEmbeddingProfileStore
from ragcore.infrastructure.models.selection_verifier import (
    CompositeEmbeddingSelectionVerifier,
    ModelForgeRouteSelectionVerifier,
)
from ragcore.infrastructure.qdrant.selection_verifier import QdrantEmbeddingSelectionVerifier

MAX_EVIDENCE_BYTES: Final = 64 * 1024
_PROMOTION_EVIDENCE_FIELDS: Final = frozenset(
    {
        "comparison_id",
        "comparison_reviewed",
        "comparison_passed",
        "operator_id",
        "approval_id",
        "operator_approved_impact_and_reindex",
        "index_operation_id",
        "authoritative_reindex_completed",
        "collection_identity_pins_verified",
        "consumer_smoke_passed",
        "candidate_profile_id",
        "candidate_experiment_route_key",
        "gateway_route_key",
        "gateway_embedding_space_id",
        "gateway_dimensions",
    }
)
_ROLLBACK_EVIDENCE_FIELDS: Final = frozenset({"operator_id", "approval_id", "reason"})


class EmbeddingCutoverOperatorError(RuntimeError):
    """Safe CLI rejection; its message contains no credential or request data."""


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(
        description="Promote or roll back RAGcore's durable embedding selection in an isolated RC"
    )
    operations = value.add_subparsers(dest="operation", required=True)
    for operation in ("promote", "rollback"):
        command = operations.add_parser(operation)
        command.add_argument("--expected-generation", type=_generation, required=True)
        command.add_argument("--operation-id", type=_non_nil_uuid, required=True)
        command.add_argument("--evidence-file", type=Path, required=True)
    return value


def _generation(value: str) -> int:
    try:
        generation = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("generation must be a non-negative integer") from error
    if not 0 <= generation <= 2_147_483_646:
        raise argparse.ArgumentTypeError("generation is outside the supported range")
    return generation


def _non_nil_uuid(value: str) -> UUID:
    try:
        parsed = UUID(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("value must be a UUID") from error
    if parsed.int == 0:
        raise argparse.ArgumentTypeError("value must not be the nil UUID")
    return parsed


def _authorize_operator(settings: Settings, token: str | None) -> None:
    if settings.env != "rc":
        raise EmbeddingCutoverOperatorError("cutover is restricted to RAGCORE_ENV=rc")
    if settings.embedding_cutover_operator_id is None:
        raise EmbeddingCutoverOperatorError("RC operator identity is not configured")
    configured_digest = settings.embedding_cutover_operator_token_sha256
    if configured_digest is None:
        raise EmbeddingCutoverOperatorError("RC operator authorization is not configured")
    if token is None or len(token) < 32:
        raise EmbeddingCutoverOperatorError("operator authentication failed")
    supplied_digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    if not hmac.compare_digest(supplied_digest, configured_digest.get_secret_value()):
        raise EmbeddingCutoverOperatorError("operator authentication failed")


def _read_evidence(path: Path, *, expected_fields: frozenset[str]) -> dict[str, object]:
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise EmbeddingCutoverOperatorError("evidence file must not be a symlink")
    try:
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise EmbeddingCutoverOperatorError("evidence file must be a regular file")
        if not 0 < info.st_size <= MAX_EVIDENCE_BYTES:
            raise EmbeddingCutoverOperatorError("evidence file size is outside the allowed limit")
        payload = path.read_bytes()
    except OSError as error:
        raise EmbeddingCutoverOperatorError("evidence file is unavailable") from error
    if not payload or len(payload) > MAX_EVIDENCE_BYTES:
        raise EmbeddingCutoverOperatorError("evidence file size is outside the allowed limit")
    try:
        raw = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique_object_pairs)
    except (UnicodeError, json.JSONDecodeError, ValueError) as error:
        raise EmbeddingCutoverOperatorError("evidence file is not valid JSON") from error
    if not isinstance(raw, dict) or set(raw) != expected_fields:
        raise EmbeddingCutoverOperatorError("evidence file has an unexpected field set")
    return raw


def _unique_object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate evidence key")
        result[key] = value
    return result


def _uuid_field(raw: Mapping[str, object], name: str) -> UUID:
    value = raw.get(name)
    if not isinstance(value, str):
        raise EmbeddingCutoverOperatorError("evidence contains an invalid identity")
    try:
        parsed = UUID(value)
    except ValueError as error:
        raise EmbeddingCutoverOperatorError("evidence contains an invalid identity") from error
    if parsed.int == 0:
        raise EmbeddingCutoverOperatorError("evidence contains a nil identity")
    return parsed


def _bool_field(raw: Mapping[str, object], name: str) -> bool:
    value = raw.get(name)
    if type(value) is not bool:
        raise EmbeddingCutoverOperatorError("evidence contains an invalid attestation")
    return value


def _text_field(raw: Mapping[str, object], name: str, *, maximum: int = 512) -> str:
    value = raw.get(name)
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise EmbeddingCutoverOperatorError("evidence contains invalid text")
    return value.strip()


async def _build_service(
    settings: Settings,
) -> tuple[
    EmbeddingSelectionService,
    JsonEmbeddingProfileStore,
    AsyncEngine,
    AsyncQdrantClient,
    httpx.AsyncClient,
]:
    engine = create_database_engine(settings, pool_size=1)
    qdrant: AsyncQdrantClient | None = None
    http_client: httpx.AsyncClient | None = None
    try:
        session_factory = create_session_factory(engine)
        qdrant = AsyncQdrantClient(
            url=settings.qdrant_url, api_key=settings.qdrant_api_key.get_secret_value()
        )
        http_client = httpx.AsyncClient(follow_redirects=False)
        profiles = JsonEmbeddingProfileStore(settings.embedding_profiles_path)
        factory = create_embedding_adapter_factory(settings=settings, http_client=http_client)
        service = EmbeddingSelectionService(
            profiles=profiles,
            selections=PostgresEmbeddingSelectionStore(session_factory),
            verifier=CompositeEmbeddingSelectionVerifier(
                ModelForgeRouteSelectionVerifier(factory), QdrantEmbeddingSelectionVerifier(qdrant)
            ),
        )
        return service, profiles, engine, qdrant, http_client
    except BaseException:
        try:
            if http_client is not None:
                await http_client.aclose()
        finally:
            try:
                if qdrant is not None:
                    await qdrant.close()
            finally:
                await engine.dispose()
        raise


async def execute(
    arguments: argparse.Namespace,
    *,
    operator_token: str | None = None,
    settings: Settings | None = None,
) -> dict[str, object]:
    active_settings = settings or get_settings()
    _authorize_operator(active_settings, operator_token)
    if arguments.operation not in {"promote", "rollback"}:
        raise EmbeddingCutoverOperatorError("unsupported selection operation")
    evidence_data = _read_evidence(
        arguments.evidence_file,
        expected_fields=(
            _PROMOTION_EVIDENCE_FIELDS
            if arguments.operation == "promote"
            else _ROLLBACK_EVIDENCE_FIELDS
        ),
    )
    if _uuid_field(evidence_data, "operator_id") != active_settings.embedding_cutover_operator_id:
        raise EmbeddingCutoverOperatorError(
            "evidence operator does not match authenticated identity"
        )

    service, profiles, engine, qdrant, http_client = await _build_service(active_settings)
    try:
        if arguments.operation == "promote":
            result = await _promote(arguments, evidence_data, service, profiles)
        else:
            result = await _rollback(arguments, evidence_data, service)
        return _redacted_receipt(arguments.operation, result)
    finally:
        try:
            await http_client.aclose()
        finally:
            try:
                await qdrant.close()
            finally:
                await engine.dispose()


async def _promote(
    arguments: argparse.Namespace,
    evidence_data: Mapping[str, object],
    service: EmbeddingSelectionService,
    profiles: JsonEmbeddingProfileStore,
) -> EmbeddingSelectionOperationResult:
    profile = await profiles.get(_uuid_field(evidence_data, "candidate_profile_id"))
    if profile is None or profile.provider is not EmbeddingProvider.MODELFORGE:
        raise EmbeddingCutoverOperatorError("candidate ModelForge profile is not registered")
    route_key = _text_field(evidence_data, "candidate_experiment_route_key", maximum=128)
    candidate = EmbeddingSelection.from_profile(profile, experiment_route_key=route_key)
    if candidate.experiment_route_key is None:
        raise EmbeddingCutoverOperatorError("candidate ModelForge LAB route is required")
    gateway_route_key = _text_field(evidence_data, "gateway_route_key", maximum=128)
    raw_dimensions = evidence_data.get("gateway_dimensions")
    if type(raw_dimensions) is not int or not 1 <= raw_dimensions <= 16_384:
        raise EmbeddingCutoverOperatorError("evidence contains invalid gateway dimensions")
    evidence = EmbeddingCutoverEvidence(
        comparison_id=_uuid_field(evidence_data, "comparison_id"),
        comparison_reviewed=_bool_field(evidence_data, "comparison_reviewed"),
        comparison_passed=_bool_field(evidence_data, "comparison_passed"),
        operator_id=_uuid_field(evidence_data, "operator_id"),
        approval_id=_uuid_field(evidence_data, "approval_id"),
        operator_approved_impact_and_reindex=_bool_field(
            evidence_data, "operator_approved_impact_and_reindex"
        ),
        index_operation_id=_uuid_field(evidence_data, "index_operation_id"),
        authoritative_reindex_completed=_bool_field(
            evidence_data, "authoritative_reindex_completed"
        ),
        collection_identity_pins_verified=_bool_field(
            evidence_data, "collection_identity_pins_verified"
        ),
        consumer_smoke_passed=_bool_field(evidence_data, "consumer_smoke_passed"),
        candidate=candidate,
        gateway_route_key=gateway_route_key,
        gateway_embedding_space_id=_uuid_field(evidence_data, "gateway_embedding_space_id"),
        gateway_dimensions=raw_dimensions,
    )
    return await service.promote(
        expected_generation=arguments.expected_generation,
        operation_id=arguments.operation_id,
        target=candidate,
        evidence=evidence,
    )


async def _rollback(
    arguments: argparse.Namespace,
    evidence_data: Mapping[str, object],
    service: EmbeddingSelectionService,
) -> EmbeddingSelectionOperationResult:
    evidence = EmbeddingRollbackEvidence(
        operator_id=_uuid_field(evidence_data, "operator_id"),
        approval_id=_uuid_field(evidence_data, "approval_id"),
        reason=_text_field(evidence_data, "reason"),
    )
    return await service.rollback(
        expected_generation=arguments.expected_generation,
        operation_id=arguments.operation_id,
        evidence=evidence,
    )


def _redacted_receipt(action: str, result: EmbeddingSelectionOperationResult) -> dict[str, object]:
    selection = result.selection
    raw_verification = result.evidence.get("verification", {})
    verification = raw_verification if isinstance(raw_verification, Mapping) else {}
    request_ids = verification.get("gateway_request_ids", [])
    if not isinstance(request_ids, list | tuple) or any(
        not isinstance(value, str) for value in request_ids
    ):
        request_ids = []
    point_count = verification.get("verified_point_count")
    if type(point_count) is not int or point_count < 0:
        point_count = None
    return {
        "status": "replayed" if result.replayed else "applied",
        "action": action,
        "operation_id": str(result.operation_id),
        "generation": result.generation,
        "selection": {
            "profile_id": str(selection.profile_id),
            "profile": selection.profile,
            "version": selection.version,
            "provider": selection.provider.value,
            "model_digest": selection.model_digest,
            "dimensions": selection.dimensions,
            "embedding_space_id": (
                str(selection.embedding_space_id)
                if selection.embedding_space_id is not None
                else None
            ),
            "experiment_route_key": selection.experiment_route_key,
            "collection_name": selection.collection_name,
        },
        "verification": {
            "gateway_request_ids": list(request_ids),
            "verified_point_count": point_count,
        },
    }


def run() -> None:
    arguments = parser().parse_args()
    try:
        settings = get_settings()
        if settings.env != "rc":
            raise EmbeddingCutoverOperatorError("cutover is restricted to RAGCORE_ENV=rc")
        if (
            settings.embedding_cutover_operator_id is None
            or settings.embedding_cutover_operator_token_sha256 is None
        ):
            raise EmbeddingCutoverOperatorError("RC operator authorization is not configured")
        token = getpass.getpass("RC embedding cutover operator token: ")
        result = asyncio.run(execute(arguments, operator_token=token, settings=settings))
    except Exception as error:
        code = (
            "OPERATOR_REJECTED"
            if isinstance(error, EmbeddingCutoverOperatorError)
            else "CUTOVER_FAILED"
        )
        print(json.dumps({"status": "rejected", "error_code": code}), file=sys.stderr)
        raise SystemExit(2) from None
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    run()


__all__ = ["EmbeddingCutoverOperatorError", "execute", "parser", "run"]
