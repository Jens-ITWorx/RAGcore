"""Orchestrate one empty-environment restore gate: ``runbooks/RESTORE.md``.

Reuses M6-04's own manifest format directly (``ragcore.application.backup.
models.BackupManifest``) rather than inventing a second one -- restore reads
exactly what backup writes. The gate never mutates the live source: every
write in ``run()`` targets a freshly created, uniquely-named disposable
database or collection; the source is only ever read, for count and
point-id comparison.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from ragcore.application.backup.models import ArtifactChecksum, BackupManifest, BackupStatus
from ragcore.application.backup.ports import FileCopier
from ragcore.application.restore.models import (
    GoldenQueryProbe,
    GoldenQueryResult,
    ReconciliationResult,
    RestoreReport,
    RestoreVerificationError,
    SecurityDenialProbe,
    SecurityDenialResult,
)
from ragcore.application.restore.ports import ControlPlaneReader, PostgresRestorer, QdrantRestorer
from ragcore.application.retrieval.authorization import RetrievalAuthorizationService
from ragcore.domain.authorization import Principal, PrincipalType
from ragcore.domain.citations import Citation
from ragcore.domain.control import Role, SpaceOperation

MANIFEST_FILENAME = "manifest.json"


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_checksum(backup_dir: Path, checksum: ArtifactChecksum) -> None:
    path = backup_dir / checksum.relative_path
    if not path.is_file():
        raise RestoreVerificationError(f"missing backup artifact: {checksum.relative_path}")
    if path.stat().st_size != checksum.size_bytes:
        raise RestoreVerificationError(f"size mismatch for {checksum.relative_path}")
    if _sha256_of(path) != checksum.sha256:
        raise RestoreVerificationError(f"checksum mismatch for {checksum.relative_path}")


def _checksum_from_dict(raw: Mapping[str, object] | None) -> ArtifactChecksum | None:
    if raw is None:
        return None
    return ArtifactChecksum(
        relative_path=str(raw["relative_path"]),
        sha256=str(raw["sha256"]),
        size_bytes=int(str(raw["size_bytes"])),
    )


def read_verified_manifest(backup_dir: Path) -> BackupManifest:
    """Load ``manifest.json`` and independently re-verify every artifact.

    Raises before any restore infrastructure is touched, so a corrupted or
    incomplete backup is rejected without ever creating a disposable
    database or collection.
    """

    manifest_path = backup_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise RestoreVerificationError(f"no {MANIFEST_FILENAME} found under {backup_dir}")
    body = json.loads(manifest_path.read_text())
    if body.get("status") != BackupStatus.COMPLETE.value:
        raise RestoreVerificationError(
            f"refusing to restore a backup whose manifest status is {body.get('status')!r}, "
            "not 'complete'"
        )

    postgres_dump = _checksum_from_dict(body.get("postgres_dump"))
    qdrant_snapshots = tuple(
        checksum
        for checksum in (_checksum_from_dict(item) for item in body.get("qdrant_snapshots", ()))
        if checksum is not None
    )
    blob_artifacts = tuple(
        checksum
        for checksum in (_checksum_from_dict(item) for item in body.get("blob_artifacts", ()))
        if checksum is not None
    )
    parsed_artifacts = tuple(
        checksum
        for checksum in (_checksum_from_dict(item) for item in body.get("parsed_artifacts", ()))
        if checksum is not None
    )

    for checksum in (postgres_dump, *qdrant_snapshots, *blob_artifacts, *parsed_artifacts):
        if checksum is not None:
            _verify_checksum(backup_dir, checksum)

    return BackupManifest(
        backup_id=str(body["backup_id"]),
        status=BackupStatus(body["status"]),
        created_at=datetime.fromisoformat(body["created_at"]),
        software_version=str(body["software_version"]),
        schema_revision=str(body["schema_revision"]),
        active_profiles=dict(body.get("active_profiles", {})),
        postgres_dump=postgres_dump,
        qdrant_snapshots=qdrant_snapshots,
        collection_aliases=dict(body.get("collection_aliases", {})),
        blob_artifacts=blob_artifacts,
        parsed_artifacts=parsed_artifacts,
        counts=dict(body.get("counts", {})),
    )


def _snapshot_for_collection(manifest: BackupManifest, collection_name: str) -> ArtifactChecksum:
    for snapshot in manifest.qdrant_snapshots:
        if Path(snapshot.relative_path).name.startswith(f"{collection_name}-"):
            return snapshot
    raise RestoreVerificationError(f"manifest has no snapshot for collection {collection_name!r}")


class RestoreGateService:
    """Restore a verified backup into disposable services and prove it round-trips."""

    def __init__(
        self,
        *,
        postgres: PostgresRestorer,
        qdrant: QdrantRestorer,
        control_plane: ControlPlaneReader,
        files: FileCopier,
        authorization: RetrievalAuthorizationService | None = None,
    ) -> None:
        self._postgres = postgres
        self._qdrant = qdrant
        self._control_plane = control_plane
        self._files = files
        self._authorization = authorization or RetrievalAuthorizationService()

    async def run(
        self,
        *,
        backup_dir: Path,
        source_database_url: str,
        disposable_database_name: str,
        disposable_collection_prefix: str,
        disposable_blob_root: Path,
        disposable_parsed_root: Path,
        golden_queries: Sequence[GoldenQueryProbe],
        security_probe: SecurityDenialProbe,
    ) -> RestoreReport:
        manifest = read_verified_manifest(backup_dir)
        assert manifest.postgres_dump is not None  # a complete manifest always has one

        target_database_url = await self._postgres.create_empty_database(
            database_name=disposable_database_name
        )
        await self._postgres.restore_dump(
            dump_path=backup_dir / manifest.postgres_dump.relative_path,
            target_database_url=target_database_url,
        )
        revision = await self._postgres.upgrade_to_head(target_database_url=target_database_url)

        alias_to_disposable_collection = {
            alias: f"{disposable_collection_prefix}-{collection_name}"
            for alias, collection_name in manifest.collection_aliases.items()
        }
        for alias, source_collection_name in manifest.collection_aliases.items():
            snapshot = _snapshot_for_collection(manifest, source_collection_name)
            await self._qdrant.restore_collection(
                snapshot_path=backup_dir / snapshot.relative_path,
                collection_name=alias_to_disposable_collection[alias],
            )
        await self._qdrant.restore_aliases(alias_to_collection=alias_to_disposable_collection)

        blob_artifacts_verified = await self._restore_and_verify_tree(
            source=backup_dir / "blobs",
            destination=disposable_blob_root,
            expected=manifest.blob_artifacts,
        )
        parsed_artifacts_verified = await self._restore_and_verify_tree(
            source=backup_dir / "parsed",
            destination=disposable_parsed_root,
            expected=manifest.parsed_artifacts,
        )

        postgres_row_counts = await self._compare_row_counts(
            source_database_url=source_database_url,
            target_database_url=target_database_url,
            workspace_id=security_probe.workspace_id,
        )
        reconciliation = tuple(
            [
                await self._reconcile_collection(
                    alias, source_collection_name, alias_to_disposable_collection[alias]
                )
                for alias, source_collection_name in manifest.collection_aliases.items()
            ]
        )
        golden_results = tuple(
            [
                await self._run_golden_query(probe, alias_to_disposable_collection)
                for probe in golden_queries
            ]
        )
        security_result = await self._run_security_denial(security_probe, target_database_url)

        return RestoreReport(
            backup_id=manifest.backup_id,
            schema_revision=revision,
            postgres_row_counts=postgres_row_counts,
            blob_artifacts_verified=blob_artifacts_verified,
            parsed_artifacts_verified=parsed_artifacts_verified,
            reconciliation=reconciliation,
            golden_queries=golden_results,
            security_denial=security_result,
        )

    async def _restore_and_verify_tree(
        self, *, source: Path, destination: Path, expected: Sequence[ArtifactChecksum]
    ) -> bool:
        if not expected:
            return True
        await self._files.copy_tree(source=source, destination=destination)
        for checksum in expected:
            restored_path = destination / checksum.relative_path
            if not restored_path.is_file():
                return False
            if restored_path.stat().st_size != checksum.size_bytes:
                return False
            if _sha256_of(restored_path) != checksum.sha256:
                return False
        return True

    async def _compare_row_counts(
        self, *, source_database_url: str, target_database_url: str, workspace_id: UUID
    ) -> dict[str, int]:
        source_spaces = await self._control_plane.list_spaces(
            database_url=source_database_url, workspace_id=workspace_id
        )
        target_spaces = await self._control_plane.list_spaces(
            database_url=target_database_url, workspace_id=workspace_id
        )
        source_grants = await self._control_plane.list_grants(
            database_url=source_database_url, workspace_id=workspace_id
        )
        target_grants = await self._control_plane.list_grants(
            database_url=target_database_url, workspace_id=workspace_id
        )
        return {
            "source_spaces": len(source_spaces),
            "restored_spaces": len(target_spaces),
            "source_grants": len(source_grants),
            "restored_grants": len(target_grants),
        }

    async def _reconcile_collection(
        self, alias: str, source_collection_name: str, restored_collection_name: str
    ) -> ReconciliationResult:
        source_ids = await self._qdrant.scroll_point_ids(collection_name=source_collection_name)
        restored_ids = await self._qdrant.scroll_point_ids(
            collection_name=restored_collection_name
        )
        return ReconciliationResult(
            collection_alias=alias,
            missing_point_ids=frozenset(source_ids - restored_ids),
            orphan_point_ids=frozenset(restored_ids - source_ids),
        )

    async def _run_golden_query(
        self, probe: GoldenQueryProbe, alias_to_disposable_collection: Mapping[str, str]
    ) -> GoldenQueryResult:
        collection_name = alias_to_disposable_collection[probe.collection_alias]
        matches = await self._qdrant.search_nearest(
            collection_name=collection_name, query_vector=probe.query_vector, limit=1
        )
        returned_chunk_id = matches[0] if matches else None
        checksum_matches = False
        if returned_chunk_id is not None:
            payload = await self._qdrant.fetch_point_payload(
                collection_name=collection_name, point_id=returned_chunk_id
            )
            if payload is not None:
                raw_location = payload.get("location")
                location = (
                    {str(key): value for key, value in raw_location.items()}
                    if isinstance(raw_location, dict)
                    else {}
                )
                citation = Citation.create(
                    workspace_id=UUID(str(payload["workspace_id"])),
                    space_id=UUID(str(payload["space_id"])),
                    document_id=UUID(str(payload["document_id"])),
                    document_version_id=UUID(str(payload["document_version_id"])),
                    chunk_id=UUID(str(payload["chunk_id"])),
                    parent_chunk_id=None,
                    location=location,
                    excerpt=str(payload["text"]),
                    source_uri="ragcore://source/restore-gate",
                    acquired_at=datetime.now(UTC),
                    retrieval_run_id=uuid4(),
                    index_alias=probe.collection_alias,
                    profile_version="restore-gate",
                )
                checksum_matches = citation.excerpt_checksum == probe.expected_excerpt_checksum
        return GoldenQueryResult(
            collection_alias=probe.collection_alias,
            expected_chunk_id=probe.point_id,
            returned_chunk_id=returned_chunk_id,
            citation_checksum_matches=checksum_matches,
        )

    async def _run_security_denial(
        self, probe: SecurityDenialProbe, target_database_url: str
    ) -> SecurityDenialResult:
        spaces = await self._control_plane.list_spaces(
            database_url=target_database_url, workspace_id=probe.workspace_id
        )
        user_grants = await self._control_plane.list_user_grants(
            database_url=target_database_url, workspace_id=probe.workspace_id
        )
        principal = Principal(
            id=probe.principal_id,
            workspace_id=probe.workspace_id,
            principal_type=PrincipalType.HUMAN,
            roles=frozenset({Role.VIEWER}),
        )
        scope = self._authorization.resolve(
            principal=principal,
            spaces=spaces,
            user_grants=user_grants,
            requested_space_ids=(probe.granted_space_id, probe.denied_space_id),
            operation=SpaceOperation.SEARCH,
        )
        return SecurityDenialResult(
            granted_space_id=probe.granted_space_id,
            denied_space_id=probe.denied_space_id,
            effective_space_ids=scope.effective_space_ids,
        )


__all__ = ["MANIFEST_FILENAME", "RestoreGateService", "read_verified_manifest"]
