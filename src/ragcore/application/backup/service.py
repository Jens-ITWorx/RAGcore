"""Orchestrate one consistent backup: ``runbooks/BACKUP.md`` steps 1-8.

Step 9 (triggering an empty-environment restore test) is a separate task
(M6-05) and out of scope here.

The core safety property -- "a partial backup is never marked complete" --
is structural, not a convention to remember: an incomplete manifest is
written to disk *before* any export begins (step 2), and the on-disk
manifest is only ever replaced with a ``complete`` one via an atomic
``os.replace`` after every artifact has been produced *and independently
re-verified* (step 7). Any exception anywhere in between leaves the
on-disk manifest at ``incomplete`` -- there is no code path that promotes
it without passing through the final atomic replace.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from ragcore import __version__
from ragcore.application.backup.models import (
    ArtifactChecksum,
    BackupManifest,
    BackupStatus,
    BackupVerificationError,
)
from ragcore.application.backup.ports import FileCopier, PostgresDumper, QdrantSnapshotter

MANIFEST_FILENAME = "manifest.json"
_MANIFEST_TMP_SUFFIX = ".tmp"


def _utc_now() -> datetime:
    return datetime.now(UTC)


class BackupService:
    """Run one full backup, or prune old completed ones."""

    def __init__(
        self,
        *,
        postgres: PostgresDumper,
        qdrant: QdrantSnapshotter,
        files: FileCopier,
        clock: Callable[[], datetime] = _utc_now,
        id_factory: Callable[[], str] = lambda: uuid4().hex,
    ) -> None:
        self._postgres = postgres
        self._qdrant = qdrant
        self._files = files
        self._clock = clock
        self._id_factory = id_factory

    async def run(
        self,
        *,
        backup_root: Path,
        blob_root: Path,
        parsed_root: Path,
        collection_names: Sequence[str],
        active_profiles: Mapping[str, str],
    ) -> BackupManifest:
        backup_id = self._id_factory()
        backup_dir = backup_root / backup_id
        backup_dir.mkdir(parents=True, exist_ok=False)  # step 1: fails loudly if space/id collide

        created_at = self._clock()
        manifest_path = backup_dir / MANIFEST_FILENAME
        incomplete = BackupManifest(
            backup_id=backup_id,
            status=BackupStatus.INCOMPLETE,
            created_at=created_at,
            software_version=__version__,
            schema_revision="",
        )
        _write_manifest(manifest_path, incomplete)  # step 2

        # Each port returns relative_path relative to the destination *it*
        # was given, not knowing about backup_dir as a concept; re-anchor
        # every checksum here so the manifest and _verify_artifacts always
        # deal in paths relative to backup_dir consistently.
        postgres_dump = await self._postgres.dump(destination=backup_dir / "postgres.dump")
        postgres_dump = replace(postgres_dump, relative_path="postgres.dump")
        schema_revision = await self._postgres.schema_revision()  # step 3

        qdrant_snapshots = _reanchor(
            await self._qdrant.snapshot_collections(
                collection_names=collection_names, destination_dir=backup_dir / "qdrant"
            ),
            prefix="qdrant",
        )
        # collection_aliases() reports every alias in the whole Qdrant
        # cluster, not just this backup's collections -- filter to the ones
        # actually snapshotted, or restore would later try to find a
        # snapshot for someone else's unrelated collection.
        all_aliases = await self._qdrant.collection_aliases()
        aliases = {
            alias: collection_name
            for alias, collection_name in all_aliases.items()
            if collection_name in collection_names
        }  # step 4

        blob_artifacts = _reanchor(
            await self._files.copy_tree(source=blob_root, destination=backup_dir / "blobs"),
            prefix="blobs",
        )
        parsed_artifacts = _reanchor(
            await self._files.copy_tree(source=parsed_root, destination=backup_dir / "parsed"),
            prefix="parsed",
        )  # step 5

        counts = {
            "qdrant_snapshots": len(qdrant_snapshots),
            "blob_artifacts": len(blob_artifacts),
            "parsed_artifacts": len(parsed_artifacts),
        }  # step 6 (checksums were already produced by each port above)

        candidate = replace(
            incomplete,
            schema_revision=schema_revision,
            active_profiles=dict(active_profiles),
            postgres_dump=postgres_dump,
            qdrant_snapshots=qdrant_snapshots,
            collection_aliases=dict(aliases),
            blob_artifacts=blob_artifacts,
            parsed_artifacts=parsed_artifacts,
            counts=counts,
        )
        _verify_artifacts(backup_dir, candidate)  # step 7a: independently re-hash everything

        complete = replace(candidate, status=BackupStatus.COMPLETE)
        _write_manifest_atomically(manifest_path, complete)  # step 7b: the one promotion point
        return complete

    def prune(self, *, backup_root: Path, keep_complete: int) -> tuple[str, ...]:
        """Delete the oldest complete backups beyond ``keep_complete``.

        An incomplete backup is never a candidate for pruning here: it is
        left in place for manual investigation, exactly like a partial set
        is never promoted as the latest good backup.
        """

        if keep_complete < 0:
            raise ValueError("keep_complete must not be negative")
        complete_backups: list[tuple[datetime, Path, str]] = []
        for entry in backup_root.iterdir() if backup_root.exists() else ():
            manifest_path = entry / MANIFEST_FILENAME
            if not entry.is_dir() or not manifest_path.exists():
                continue
            manifest = _read_manifest(manifest_path)
            if manifest.status is not BackupStatus.COMPLETE:
                continue
            complete_backups.append((manifest.created_at, entry, manifest.backup_id))

        complete_backups.sort(key=lambda item: item[0], reverse=True)
        removed: list[str] = []
        for _, path, backup_id in complete_backups[keep_complete:]:
            _remove_tree(path)
            removed.append(backup_id)
        return tuple(removed)


def _reanchor(
    checksums: tuple[ArtifactChecksum, ...], *, prefix: str
) -> tuple[ArtifactChecksum, ...]:
    return tuple(
        replace(checksum, relative_path=f"{prefix}/{checksum.relative_path}")
        for checksum in checksums
    )


def _write_manifest(path: Path, manifest: BackupManifest) -> None:
    path.write_text(json.dumps(manifest.to_json_dict(), indent=2, sort_keys=True))


def _write_manifest_atomically(path: Path, manifest: BackupManifest) -> None:
    tmp_path = path.with_suffix(path.suffix + _MANIFEST_TMP_SUFFIX)
    tmp_path.write_text(json.dumps(manifest.to_json_dict(), indent=2, sort_keys=True))
    os.replace(tmp_path, path)


def _read_manifest(path: Path) -> BackupManifest:
    body = json.loads(path.read_text())
    return BackupManifest(
        backup_id=body["backup_id"],
        status=BackupStatus(body["status"]),
        created_at=datetime.fromisoformat(body["created_at"]),
        software_version=body["software_version"],
        schema_revision=body["schema_revision"],
    )


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_artifacts(backup_dir: Path, manifest: BackupManifest) -> None:
    checksums: list[ArtifactChecksum] = []
    if manifest.postgres_dump is not None:
        checksums.append(manifest.postgres_dump)
    checksums.extend(manifest.qdrant_snapshots)
    checksums.extend(manifest.blob_artifacts)
    checksums.extend(manifest.parsed_artifacts)

    for checksum in checksums:
        artifact_path = backup_dir / checksum.relative_path
        if not artifact_path.is_file():
            raise BackupVerificationError(f"missing backup artifact: {checksum.relative_path}")
        actual_size = artifact_path.stat().st_size
        if actual_size != checksum.size_bytes:
            raise BackupVerificationError(f"size mismatch for {checksum.relative_path}")
        actual_sha256 = _sha256_of(artifact_path)
        if actual_sha256 != checksum.sha256:
            raise BackupVerificationError(f"checksum mismatch for {checksum.relative_path}")


def _remove_tree(path: Path) -> None:
    for child in sorted(path.rglob("*"), key=lambda item: len(item.parts), reverse=True):
        if child.is_file():
            child.unlink()
        else:
            child.rmdir()
    path.rmdir()


__all__ = ["MANIFEST_FILENAME", "BackupService"]
