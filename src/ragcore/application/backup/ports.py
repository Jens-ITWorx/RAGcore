"""I/O seams for the backup pipeline: Postgres, Qdrant and the filesystem."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

from ragcore.application.backup.models import ArtifactChecksum


class PostgresDumper(Protocol):
    """Produce one consistent PostgreSQL export and report its schema revision."""

    async def dump(self, *, destination: Path) -> ArtifactChecksum: ...

    async def schema_revision(self) -> str: ...


class QdrantSnapshotter(Protocol):
    """Create and download one snapshot per collection, plus current aliases."""

    async def snapshot_collections(
        self, *, collection_names: Sequence[str], destination_dir: Path
    ) -> tuple[ArtifactChecksum, ...]: ...

    async def collection_aliases(self) -> Mapping[str, str]: ...


class FileCopier(Protocol):
    """Copy an immutable artifact tree and checksum every file copied."""

    async def copy_tree(
        self, *, source: Path, destination: Path
    ) -> tuple[ArtifactChecksum, ...]: ...


__all__ = ["FileCopier", "PostgresDumper", "QdrantSnapshotter"]
