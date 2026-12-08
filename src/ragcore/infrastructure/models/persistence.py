"""Atomic local persistence for immutable embedding profiles."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from pathlib import Path
from typing import Any
from uuid import UUID

from ragcore.domain.control import DataPolicy
from ragcore.domain.models import EmbeddingProfile, EmbeddingProvider, NormalizationMode


class JsonEmbeddingProfileStore:
    """Atomic file-backed profile store for local-first model registry state."""

    def __init__(self, path: Path) -> None:
        if path.name in {"", ".", ".."}:
            raise ValueError("profile store path must name a file")
        self._path = path
        self._lock = asyncio.Lock()

    async def add(self, profile: EmbeddingProfile) -> None:
        async with self._lock:
            state = await asyncio.to_thread(self._read)
            profiles = state["profiles"]
            if str(profile.id) in profiles:
                raise ValueError("embedding profile ID is already registered")
            if any(
                raw.get("profile") == profile.profile and raw.get("version") == profile.version
                for raw in profiles.values()
                if isinstance(raw, dict)
            ):
                raise ValueError("embedding profile logical revision is already registered")
            profiles[str(profile.id)] = _encode(profile)
            await asyncio.to_thread(self._write, state)

    async def get(self, profile_id: UUID) -> EmbeddingProfile | None:
        async with self._lock:
            state = await asyncio.to_thread(self._read)
            raw = state["profiles"].get(str(profile_id))
            return _decode(raw) if raw is not None else None

    async def list(self) -> tuple[EmbeddingProfile, ...]:
        async with self._lock:
            state = await asyncio.to_thread(self._read)
            return tuple(_decode(raw) for raw in state["profiles"].values())

    async def activate(self, profile_id: UUID) -> None:
        async with self._lock:
            state = await asyncio.to_thread(self._read)
            if str(profile_id) not in state["profiles"]:
                raise KeyError("embedding profile was not found")
            state["active_id"] = str(profile_id)
            await asyncio.to_thread(self._write, state)

    async def get_active(self) -> EmbeddingProfile | None:
        async with self._lock:
            state = await asyncio.to_thread(self._read)
            active_id = state["active_id"]
            raw = state["profiles"].get(active_id) if active_id else None
            return _decode(raw) if raw is not None else None

    def _assert_safe_path(self) -> None:
        if self._path.is_symlink() or self._path.parent.is_symlink():
            raise RuntimeError("embedding profile store path must not be a symlink")

    def _read(self) -> dict[str, Any]:
        self._assert_safe_path()
        if not self._path.exists():
            return {"active_id": None, "profiles": {}}
        try:
            value = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise RuntimeError("embedding profile store could not be read") from error
        if not isinstance(value, dict) or not isinstance(value.get("profiles"), dict):
            raise RuntimeError("embedding profile store has invalid structure")
        return value

    def _write(self, state: dict[str, Any]) -> None:
        self._assert_safe_path()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{self._path.name}.", suffix=".tmp", dir=self._path.parent
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(state, handle, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, self._path)
            try:
                directory_descriptor = os.open(self._path.parent, os.O_RDONLY)
            except OSError:
                return
            try:
                os.fsync(directory_descriptor)
            finally:
                os.close(directory_descriptor)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)


def _encode(profile: EmbeddingProfile) -> dict[str, object]:
    return {
        "id": str(profile.id),
        "profile": profile.profile,
        "version": profile.version,
        "provider": profile.provider.value,
        "model_identifier": profile.model_identifier,
        "model_digest": profile.model_digest,
        "dimensions": profile.dimensions,
        "context_limit": profile.context_limit,
        "tokenizer": profile.tokenizer,
        "data_policy": profile.data_policy.value,
        "timeout_seconds": profile.timeout_seconds,
        "max_batch_size": profile.max_batch_size,
        "max_retries": profile.max_retries,
        "max_input_characters": profile.max_input_characters,
        "document_prefix": profile.document_prefix,
        "query_prefix": profile.query_prefix,
        "normalization": profile.normalization.value,
        "embedding_space_id": (
            str(profile.embedding_space_id) if profile.embedding_space_id is not None else None
        ),
    }


def _decode(raw: Any) -> EmbeddingProfile:
    if not isinstance(raw, dict):
        raise RuntimeError("embedding profile store contains an invalid profile")
    try:
        return EmbeddingProfile(
            id=UUID(str(raw["id"])),
            profile=str(raw["profile"]),
            version=str(raw["version"]),
            provider=EmbeddingProvider(str(raw["provider"])),
            model_identifier=str(raw["model_identifier"]),
            model_digest=str(raw["model_digest"]),
            dimensions=int(raw["dimensions"]),
            context_limit=int(raw["context_limit"]),
            tokenizer=str(raw["tokenizer"]),
            data_policy=DataPolicy(str(raw["data_policy"])),
            timeout_seconds=float(raw["timeout_seconds"]),
            max_batch_size=int(raw["max_batch_size"]),
            max_retries=int(raw["max_retries"]),
            max_input_characters=int(raw["max_input_characters"]),
            document_prefix=str(raw["document_prefix"]),
            query_prefix=str(raw["query_prefix"]),
            normalization=NormalizationMode(str(raw["normalization"])),
            embedding_space_id=(
                UUID(str(raw["embedding_space_id"]))
                if raw.get("embedding_space_id") is not None
                else None
            ),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError("embedding profile store contains an invalid profile") from error


__all__ = ["JsonEmbeddingProfileStore"]
