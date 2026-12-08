from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from ragcore.application.models.selection import (
    EmbeddingCutoverRejected,
    EmbeddingSelectionConflict,
    EmbeddingSelectionNotInitialized,
    EmbeddingSelectionOperationResult,
    EmbeddingSelectionState,
    EmbeddingSelectionVerificationResult,
)
from ragcore.config import Settings
from ragcore.domain.control import DataPolicy
from ragcore.domain.models import (
    EmbeddingProfile,
    EmbeddingProvider,
    EmbeddingSelection,
    NormalizationMode,
)
from ragcore.infrastructure.models.persistence import JsonEmbeddingProfileStore
from ragcore.ops import modelforge_embedding_bootstrap as bootstrap

_OPERATOR_TOKEN = "operator-token-with-at-least-32-random-characters"


class MemorySelectionStore:
    def __init__(self) -> None:
        self.state: EmbeddingSelectionState | None = None
        self.operations: dict[UUID, tuple[str, str, EmbeddingSelectionOperationResult]] = {}

    async def get(self) -> EmbeddingSelectionState:
        if self.state is None:
            raise EmbeddingSelectionNotInitialized("not initialized")
        return self.state

    async def find_operation(
        self,
        operation_id: UUID,
        *,
        request_fingerprint: str,
    ) -> EmbeddingSelectionOperationResult | None:
        entry = self.operations.get(operation_id)
        if entry is None:
            return None
        _action, old_fingerprint, result = entry
        if old_fingerprint != request_fingerprint:
            raise EmbeddingSelectionConflict("operation id conflict")
        return EmbeddingSelectionOperationResult(
            operation_id=result.operation_id,
            generation=result.generation,
            selection=result.selection,
            replayed=True,
            evidence=result.evidence,
        )

    async def compare_and_swap(
        self,
        *,
        expected_generation: int,
        target: EmbeddingSelection,
        operation_id: UUID,
        action: str,
        request_fingerprint: str,
        operation_evidence: Mapping[str, object] | None = None,
    ) -> EmbeddingSelectionOperationResult:
        if operation_id in self.operations:
            replay = await self.find_operation(
                operation_id,
                request_fingerprint=request_fingerprint,
            )
            assert replay is not None
            return replay
        if action != "initialize" or expected_generation != 0 or self.state is not None:
            raise EmbeddingSelectionConflict("already initialized or stale")
        self.state = EmbeddingSelectionState(0, target, None)
        result = EmbeddingSelectionOperationResult(
            operation_id=operation_id,
            generation=0,
            selection=target,
            evidence=operation_evidence or {},
        )
        self.operations[operation_id] = (action, request_fingerprint, result)
        return result


class RecordingVerifier:
    def __init__(self) -> None:
        self.calls: list[tuple[EmbeddingSelection, EmbeddingProfile]] = []
        self.gateway_request_id = uuid4()

    async def verify(
        self, selection: EmbeddingSelection, profile: EmbeddingProfile
    ) -> EmbeddingSelectionVerificationResult:
        self.calls.append((selection, profile))
        return EmbeddingSelectionVerificationResult(
            gateway_request_ids=(self.gateway_request_id,), verified_point_count=12
        )


class ClosingResource:
    async def close(self) -> None:
        return None

    async def aclose(self) -> None:
        return None

    async def dispose(self) -> None:
        return None


def _rc_settings(tmp_path: Path) -> Settings:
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
        embedding_cutover_operator_id=uuid4(),
        embedding_cutover_operator_token_sha256=hashlib.sha256(
            _OPERATOR_TOKEN.encode("utf-8")
        ).hexdigest(),
    )


def _manifest(
    path: Path, *, profile: str = "modelforge-rc-con01", version: str = "rc1"
) -> dict[str, object]:
    value: dict[str, object] = {
        "profile": profile,
        "version": version,
        "embedding_space_id": str(uuid4()),
        "embedding_space_digest": "a" * 64,
        "dimensions": 1024,
        "experiment_route_key": "rc-canary-2026-09",
    }
    path.write_text(json.dumps(value), encoding="utf-8")
    return value


def _arguments(path: Path, *, operation_id: UUID | None = None) -> argparse.Namespace:
    return bootstrap.parser().parse_args(
        [
            "initialize",
            "--expected-generation",
            "0",
            "--operation-id",
            str(operation_id or uuid4()),
            "--manifest-file",
            str(path),
        ]
    )


def test_parser_requires_generation_zero_operation_id_and_manifest() -> None:
    manifest = Path("manifest.json")
    args = bootstrap.parser().parse_args(
        [
            "initialize",
            "--expected-generation",
            "0",
            "--operation-id",
            str(uuid4()),
            "--manifest-file",
            str(manifest),
        ]
    )

    assert args.operation == "initialize"
    assert args.expected_generation == 0
    assert args.manifest_file == manifest
    with pytest.raises(SystemExit):
        bootstrap.parser().parse_args(
            ["initialize", "--expected-generation", "-1", "--operation-id", str(uuid4())]
        )


def test_manifest_rejects_duplicate_or_unknown_fields(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text('{"profile":"a","profile":"b"}', encoding="utf-8")

    with pytest.raises(bootstrap.EmbeddingBootstrapOperatorError, match="valid JSON"):
        bootstrap._read_manifest(path)

    path.write_text(json.dumps({"unexpected": True}), encoding="utf-8")
    with pytest.raises(bootstrap.EmbeddingBootstrapOperatorError, match="field set"):
        bootstrap._read_manifest(path)


@pytest.mark.asyncio
async def test_bootstrap_rejects_collection_already_referenced_by_qdrant_alias() -> None:
    space_id = uuid4()
    profile = EmbeddingProfile(
        id=space_id,
        profile="modelforge-rc-con01",
        version="rc1",
        provider=EmbeddingProvider.MODELFORGE,
        model_identifier="rag.embedding@1",
        model_digest="a" * 64,
        dimensions=4,
        context_limit=4096,
        tokenizer="capability-managed",
        data_policy=DataPolicy.LOCAL_ONLY,
        normalization=NormalizationMode.L2,
        embedding_space_id=space_id,
    )
    selection = EmbeddingSelection.from_profile(profile, experiment_route_key="rc-canary-route")

    class AliasedClient:
        async def get_aliases(self) -> SimpleNamespace:
            return SimpleNamespace(
                aliases=[SimpleNamespace(collection_name=selection.collection_name)]
            )

    verifier = bootstrap._UnaliasedRCCollectionVerifier(AliasedClient())  # type: ignore[arg-type]
    with pytest.raises(EmbeddingCutoverRejected, match="already a Qdrant alias target"):
        await verifier.verify(selection, profile)


@pytest.mark.asyncio
async def test_execute_registers_and_initializes_exact_verified_rc_selection_idempotently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _rc_settings(tmp_path)
    manifest_path = tmp_path / "bootstrap.json"
    manifest = _manifest(manifest_path)
    operation_id = uuid4()
    profile_store = JsonEmbeddingProfileStore(settings.embedding_profiles_path)
    selection_store = MemorySelectionStore()
    verifier = RecordingVerifier()
    from ragcore.application.models.selection import EmbeddingSelectionService

    service = EmbeddingSelectionService(
        profiles=profile_store,
        selections=selection_store,
        verifier=verifier,
    )

    async def build_service(
        _settings: Settings,
    ) -> tuple[object, ClosingResource, ClosingResource, ClosingResource]:
        return _service_tuple(service)

    monkeypatch.setattr(bootstrap, "_build_service", build_service)
    arguments = _arguments(manifest_path, operation_id=operation_id)

    first = await bootstrap.execute(
        arguments,
        operator_token=_OPERATOR_TOKEN,
        settings=settings,
    )
    replay = await bootstrap.execute(
        arguments,
        operator_token=_OPERATOR_TOKEN,
        settings=settings,
    )

    space_id = UUID(str(manifest["embedding_space_id"]))
    profile = await profile_store.get(space_id)
    assert profile is not None
    assert profile.model_digest == manifest["embedding_space_digest"]
    assert profile.dimensions == manifest["dimensions"]
    assert profile.embedding_space_id == space_id
    assert await profile_store.get_active() is None
    assert selection_store.state is not None
    selection = selection_store.state.active
    assert selection.profile_id == space_id
    assert selection.experiment_route_key == manifest["experiment_route_key"]
    assert selection.collection_name == "rag_dense_modelforge-rc-con01_rc1"
    assert verifier.calls == [(selection, profile)]
    assert first["status"] == "applied"
    assert replay["status"] == "replayed"
    assert first["generation"] == replay["generation"] == 0
    assert first["verification"]["verified_point_count"] == 12  # type: ignore[index]
    assert _OPERATOR_TOKEN not in json.dumps(first)


def _service_tuple(
    service: object,
) -> tuple[object, ClosingResource, ClosingResource, ClosingResource]:
    resource = ClosingResource()
    return service, resource, resource, resource


@pytest.mark.asyncio
async def test_execute_rejects_non_rc_collection_namespace_before_connecting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _rc_settings(tmp_path)
    manifest_path = tmp_path / "bootstrap.json"
    _manifest(manifest_path, profile="modelforge-rag", version="m6")

    async def no_connect(_settings: Settings) -> object:
        raise AssertionError("service connections must follow manifest validation")

    monkeypatch.setattr(bootstrap, "_build_service", no_connect)
    with pytest.raises(bootstrap.EmbeddingBootstrapOperatorError, match="modelforge-rc-"):
        await bootstrap.execute(
            _arguments(manifest_path),
            operator_token=_OPERATOR_TOKEN,
            settings=settings,
        )


@pytest.mark.asyncio
async def test_execute_rejects_non_rc_or_wrong_operator_token_before_manifest_read(
    tmp_path: Path,
) -> None:
    missing_manifest = tmp_path / "does-not-exist.json"
    arguments = _arguments(missing_manifest)

    with pytest.raises(bootstrap.EmbeddingBootstrapOperatorError, match="restricted"):
        await bootstrap.execute(arguments, operator_token=_OPERATOR_TOKEN, settings=Settings())

    settings = _rc_settings(tmp_path)
    with pytest.raises(bootstrap.EmbeddingBootstrapOperatorError, match="authentication failed"):
        await bootstrap.execute(
            arguments,
            operator_token="wrong-token-value-that-is-long-enough",
            settings=settings,
        )
