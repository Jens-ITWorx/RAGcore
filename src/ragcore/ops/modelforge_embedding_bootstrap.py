"""RC-only first initialization of RAGcore's ModelForge embedding selection."""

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
    EmbeddingCutoverRejected,
    EmbeddingSelectionOperationResult,
    EmbeddingSelectionService,
    EmbeddingSelectionVerificationResult,
)
from ragcore.config import Settings, get_settings
from ragcore.domain.control import DataPolicy
from ragcore.domain.models import (
    EmbeddingProfile,
    EmbeddingProvider,
    EmbeddingSelection,
    NormalizationMode,
)
from ragcore.infrastructure.database import create_database_engine, create_session_factory
from ragcore.infrastructure.database.profiles import PostgresEmbeddingSelectionStore
from ragcore.infrastructure.models.embedding_factory import create_embedding_adapter_factory
from ragcore.infrastructure.models.modelforge import MODELFORGE_EMBEDDING_V1_MAX_BATCH
from ragcore.infrastructure.models.persistence import JsonEmbeddingProfileStore
from ragcore.infrastructure.models.selection_verifier import (
    CompositeEmbeddingSelectionVerifier,
    ModelForgeRouteSelectionVerifier,
)
from ragcore.infrastructure.qdrant.selection_verifier import QdrantEmbeddingSelectionVerifier

MAX_MANIFEST_BYTES: Final = 32 * 1024
_MANIFEST_FIELDS: Final = frozenset(
    {
        "profile",
        "version",
        "embedding_space_id",
        "embedding_space_digest",
        "dimensions",
        "experiment_route_key",
    }
)


class EmbeddingBootstrapOperatorError(RuntimeError):
    """Safe CLI rejection without credentials, manifest contents, or request data."""


class _UnaliasedRCCollectionVerifier:
    """Require the RC target to be an isolated named collection, not a consumer alias."""

    def __init__(self, client: AsyncQdrantClient) -> None:
        self._client = client
        self._identity_verifier = QdrantEmbeddingSelectionVerifier(client)

    async def verify(
        self, selection: EmbeddingSelection, profile: EmbeddingProfile
    ) -> EmbeddingSelectionVerificationResult:
        aliases = await self._client.get_aliases()
        if any(alias.collection_name == selection.collection_name for alias in aliases.aliases):
            raise EmbeddingCutoverRejected(
                "RC ModelForge collection is already a Qdrant alias target"
            )
        return await self._identity_verifier.verify(selection, profile)


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(
        description="Register and initialize the first ModelForge selection in an isolated RC"
    )
    operations = value.add_subparsers(dest="operation", required=True)
    initialize = operations.add_parser("initialize")
    initialize.add_argument("--expected-generation", type=_generation, required=True)
    initialize.add_argument("--operation-id", type=_non_nil_uuid, required=True)
    initialize.add_argument("--manifest-file", type=Path, required=True)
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
        raise EmbeddingBootstrapOperatorError("bootstrap is restricted to RAGCORE_ENV=rc")
    if settings.embedding_cutover_operator_id is None:
        raise EmbeddingBootstrapOperatorError("RC operator identity is not configured")
    configured_digest = settings.embedding_cutover_operator_token_sha256
    if configured_digest is None:
        raise EmbeddingBootstrapOperatorError("RC operator authorization is not configured")
    if token is None or len(token) < 32:
        raise EmbeddingBootstrapOperatorError("operator authentication failed")
    supplied_digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    if not hmac.compare_digest(supplied_digest, configured_digest.get_secret_value()):
        raise EmbeddingBootstrapOperatorError("operator authentication failed")


def _read_manifest(path: Path) -> dict[str, object]:
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise EmbeddingBootstrapOperatorError("manifest file must not be a symlink")
    try:
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise EmbeddingBootstrapOperatorError("manifest must be a regular file")
        if not 0 < info.st_size <= MAX_MANIFEST_BYTES:
            raise EmbeddingBootstrapOperatorError("manifest size is outside the allowed limit")
        payload = path.read_bytes()
    except OSError as error:
        raise EmbeddingBootstrapOperatorError("manifest file is unavailable") from error
    if not payload or len(payload) > MAX_MANIFEST_BYTES:
        raise EmbeddingBootstrapOperatorError("manifest size is outside the allowed limit")
    try:
        raw = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique_object_pairs)
    except (UnicodeError, json.JSONDecodeError, ValueError) as error:
        raise EmbeddingBootstrapOperatorError("manifest is not valid JSON") from error
    if not isinstance(raw, dict) or set(raw) != _MANIFEST_FIELDS:
        raise EmbeddingBootstrapOperatorError("manifest has an unexpected field set")
    return raw


def _unique_object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate manifest key")
        result[key] = value
    return result


def _manifest_profile(
    raw: Mapping[str, object], settings: Settings
) -> tuple[EmbeddingProfile, str]:
    profile_name = raw.get("profile")
    version = raw.get("version")
    route = raw.get("experiment_route_key")
    digest = raw.get("embedding_space_digest")
    raw_dimensions = raw.get("dimensions")
    if not isinstance(profile_name, str) or not profile_name.startswith("modelforge-rc-"):
        raise EmbeddingBootstrapOperatorError("RC profile name must start with modelforge-rc-")
    if not isinstance(version, str) or not version.startswith("rc"):
        raise EmbeddingBootstrapOperatorError("RC profile version must start with rc")
    if not isinstance(route, str) or not route.strip() or len(route) > 128:
        raise EmbeddingBootstrapOperatorError("manifest has an invalid experiment route key")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(value not in "0123456789abcdef" for value in digest)
    ):
        raise EmbeddingBootstrapOperatorError("embedding-space digest must be lowercase SHA-256")
    if type(raw_dimensions) is not int or not 1 <= raw_dimensions <= 16_384:
        raise EmbeddingBootstrapOperatorError("manifest has invalid embedding dimensions")
    space_id = _uuid_field(raw, "embedding_space_id")
    try:
        profile = EmbeddingProfile(
            # The shadow builder uses the immutable space ID as this first
            # profile's stable ID. Keeping the same identity binds its vectors.
            id=space_id,
            profile=profile_name,
            version=version,
            provider=EmbeddingProvider.MODELFORGE,
            model_identifier=settings.modelforge_embedding_capability,
            model_digest=digest,
            dimensions=raw_dimensions,
            context_limit=8_192,
            tokenizer="capability-managed",
            data_policy=DataPolicy.LOCAL_ONLY,
            max_batch_size=MODELFORGE_EMBEDDING_V1_MAX_BATCH,
            normalization=NormalizationMode.L2,
            embedding_space_id=space_id,
        )
    except ValueError as error:
        raise EmbeddingBootstrapOperatorError(
            "manifest has an invalid ModelForge profile"
        ) from error
    normalized_route = route.strip()
    try:
        EmbeddingSelection.from_profile(profile, experiment_route_key=normalized_route)
    except ValueError as error:
        raise EmbeddingBootstrapOperatorError(
            "manifest has an invalid experiment route key"
        ) from error
    return profile, normalized_route


def _uuid_field(raw: Mapping[str, object], name: str) -> UUID:
    value = raw.get(name)
    if not isinstance(value, str):
        raise EmbeddingBootstrapOperatorError("manifest contains an invalid identity")
    try:
        parsed = UUID(value)
    except ValueError as error:
        raise EmbeddingBootstrapOperatorError("manifest contains an invalid identity") from error
    if parsed.int == 0:
        raise EmbeddingBootstrapOperatorError("manifest contains a nil identity")
    return parsed


async def _build_service(
    settings: Settings,
) -> tuple[
    EmbeddingSelectionService,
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
                _UnaliasedRCCollectionVerifier(qdrant),
                ModelForgeRouteSelectionVerifier(factory),
            ),
        )
        return service, engine, qdrant, http_client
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
    if arguments.operation != "initialize":
        raise EmbeddingBootstrapOperatorError("unsupported initialization operation")
    if arguments.expected_generation != 0:
        raise EmbeddingBootstrapOperatorError("first initialization requires generation zero")
    if active_settings.embedding_cutover_operator_id is None:
        raise EmbeddingBootstrapOperatorError("RC operator identity is not configured")

    manifest = _read_manifest(arguments.manifest_file)
    profile, route_key = _manifest_profile(manifest, active_settings)
    service, engine, qdrant, http_client = await _build_service(active_settings)
    try:
        result = await service.initialize_modelforge(
            expected_generation=arguments.expected_generation,
            operation_id=arguments.operation_id,
            operator_id=active_settings.embedding_cutover_operator_id,
            profile=profile,
            experiment_route_key=route_key,
        )
        return _receipt(result)
    finally:
        try:
            await http_client.aclose()
        finally:
            try:
                await qdrant.close()
            finally:
                await engine.dispose()


def _receipt(result: EmbeddingSelectionOperationResult) -> dict[str, object]:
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
        "action": "initialize",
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
            raise EmbeddingBootstrapOperatorError("bootstrap is restricted to RAGCORE_ENV=rc")
        if (
            settings.embedding_cutover_operator_id is None
            or settings.embedding_cutover_operator_token_sha256 is None
        ):
            raise EmbeddingBootstrapOperatorError("RC operator authorization is not configured")
        token = getpass.getpass("RC embedding bootstrap operator token: ")
        result = asyncio.run(execute(arguments, operator_token=token, settings=settings))
    except Exception as error:
        code = (
            "OPERATOR_REJECTED"
            if isinstance(error, EmbeddingBootstrapOperatorError)
            else "BOOTSTRAP_FAILED"
        )
        print(json.dumps({"status": "rejected", "error_code": code}), file=sys.stderr)
        raise SystemExit(2) from None
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    run()


__all__ = ["EmbeddingBootstrapOperatorError", "execute", "parser", "run"]
