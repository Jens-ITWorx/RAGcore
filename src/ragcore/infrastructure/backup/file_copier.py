"""Real recursive copy of an immutable artifact tree, checksumming every file."""

from __future__ import annotations

import asyncio
import hashlib
import shutil
from pathlib import Path

from ragcore.application.backup.models import ArtifactChecksum


def _checksum(path: Path, *, relative_to: Path) -> ArtifactChecksum:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return ArtifactChecksum(
        relative_path=str(path.relative_to(relative_to)),
        sha256=digest.hexdigest(),
        size_bytes=path.stat().st_size,
    )


def _copy_tree_sync(*, source: Path, destination: Path) -> tuple[ArtifactChecksum, ...]:
    destination.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        return ()
    checksums: list[ArtifactChecksum] = []
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(source)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        checksums.append(_checksum(target, relative_to=destination))
    return tuple(checksums)


class LocalFileCopier:
    """Copy every file under ``source`` into ``destination``, preserving structure."""

    async def copy_tree(self, *, source: Path, destination: Path) -> tuple[ArtifactChecksum, ...]:
        return await asyncio.to_thread(_copy_tree_sync, source=source, destination=destination)


__all__ = ["LocalFileCopier"]
