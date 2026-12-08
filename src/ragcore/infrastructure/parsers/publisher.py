"""Content-addressed filesystem publication for canonical parsing artifacts.

Mirrors ``infrastructure.blob.filesystem.FilesystemBlobStorage``'s layout so
the same volume-mounting and read-back conventions apply: artifacts are
addressed by their own ``content_hash()``, so publishing the same canonical
representation twice is a safe no-op.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path

from ragcore.ingestion.parsing.models import CanonicalArtifact


class FilesystemArtifactPublisher:
    """Write canonical artifacts below a configured, non-symlinked root."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root)

    def path_for(self, content_hash: str) -> Path:
        return self._root / content_hash[:2] / content_hash[2:4] / f"{content_hash}.json"

    async def publish(self, artifact: CanonicalArtifact) -> None:
        content_hash = artifact.content_hash()
        path = self.path_for(content_hash)
        await asyncio.to_thread(self._write, path, artifact.canonical_json())

    @staticmethod
    def _write(path: Path, data: bytes) -> None:
        if path.exists():
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, path)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)


__all__ = ["FilesystemArtifactPublisher"]
