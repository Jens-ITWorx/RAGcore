"""Atomic local checkpoint persistence for restart-safe shadow migrations."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from ragcore.application.indexes.shadow_migration import (
    ShadowMigrationCheckpoint,
    ShadowMigrationStatus,
)


class JsonShadowCheckpointStore:
    def __init__(self, root: Path) -> None:
        if root.name in {"", ".", ".."} or ".." in root.parts:
            raise ValueError("checkpoint root must be a bounded directory")
        self._root = root
        self._lock = asyncio.Lock()

    async def load(self, migration_id: UUID) -> ShadowMigrationCheckpoint | None:
        async with self._lock:
            return await asyncio.to_thread(self._load, migration_id)

    async def save(self, checkpoint: ShadowMigrationCheckpoint) -> None:
        async with self._lock:
            await asyncio.to_thread(self._save, checkpoint)

    def _path(self, migration_id: UUID) -> Path:
        return self._root / f"{migration_id}.json"

    def _load(self, migration_id: UUID) -> ShadowMigrationCheckpoint | None:
        path = self._path(migration_id)
        self._assert_safe(path)
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return _decode(raw)
        except (
            OSError,
            UnicodeError,
            json.JSONDecodeError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise RuntimeError("shadow checkpoint could not be read") from error

    def _save(self, checkpoint: ShadowMigrationCheckpoint) -> None:
        path = self._path(checkpoint.migration_id)
        self._assert_safe(path)
        self._root.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=".shadow-", suffix=".tmp", dir=self._root)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(_encode(checkpoint), handle, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def _assert_safe(self, path: Path) -> None:
        if self._root.is_symlink() or path.is_symlink():
            raise RuntimeError("shadow checkpoint path must not be a symlink")


def _encode(item: ShadowMigrationCheckpoint) -> dict[str, Any]:
    return {
        "migration_id": str(item.migration_id),
        "source_index": item.source_index,
        "target_index": item.target_index,
        "source_embedding_space": item.source_embedding_space,
        "target_embedding_space_id": str(item.target_embedding_space_id),
        "corpus_revision": item.corpus_revision,
        "total_chunks": item.total_chunks,
        "completed_chunks": item.completed_chunks,
        "failed_chunks": item.failed_chunks,
        "retried_chunks": item.retried_chunks,
        "status": item.status.value,
        "cancel_requested": item.cancel_requested,
        "failure_taxonomy": dict(item.failure_taxonomy),
        "validation": dict(item.validation),
        "started_at": item.started_at.isoformat() if item.started_at else None,
        "finished_at": item.finished_at.isoformat() if item.finished_at else None,
        "duration_seconds": item.duration_seconds,
        "request_batches": item.request_batches,
    }


def _decode(raw: Any) -> ShadowMigrationCheckpoint:
    if not isinstance(raw, dict):
        raise ValueError("checkpoint must be an object")
    return ShadowMigrationCheckpoint(
        migration_id=UUID(str(raw["migration_id"])),
        source_index=str(raw["source_index"]),
        target_index=str(raw["target_index"]),
        source_embedding_space=str(raw["source_embedding_space"]),
        target_embedding_space_id=UUID(str(raw["target_embedding_space_id"])),
        corpus_revision=str(raw["corpus_revision"]),
        total_chunks=int(raw["total_chunks"]),
        completed_chunks=int(raw["completed_chunks"]),
        failed_chunks=int(raw["failed_chunks"]),
        retried_chunks=int(raw["retried_chunks"]),
        status=ShadowMigrationStatus(str(raw["status"])),
        cancel_requested=bool(raw["cancel_requested"]),
        failure_taxonomy=dict(raw["failure_taxonomy"]),
        validation=dict(raw["validation"]),
        started_at=datetime.fromisoformat(raw["started_at"]) if raw["started_at"] else None,
        finished_at=datetime.fromisoformat(raw["finished_at"]) if raw["finished_at"] else None,
        duration_seconds=float(raw["duration_seconds"]),
        request_batches=int(raw["request_batches"]),
    )


__all__ = ["JsonShadowCheckpointStore"]
