"""Real Qdrant collection snapshots: create server-side, download, checksum."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path

import httpx
from qdrant_client import AsyncQdrantClient

from ragcore.application.backup.models import ArtifactChecksum, BackupError


def _checksum(path: Path) -> ArtifactChecksum:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return ArtifactChecksum(
        relative_path=path.name, sha256=digest.hexdigest(), size_bytes=path.stat().st_size
    )


class QdrantHttpSnapshotter:
    """Create one snapshot per collection via the client, download it over HTTP.

    ``AsyncQdrantClient`` can create and list snapshots but has no download
    method in the installed version; the snapshot file itself is only
    reachable via a plain HTTP GET against Qdrant's own REST endpoint, so
    this adapter uses ``httpx`` directly for that one call -- the same
    pattern this codebase already uses wherever a provider's HTTP surface
    isn't fully covered by its official client library.
    """

    def __init__(
        self,
        *,
        client: AsyncQdrantClient,
        http_client: httpx.AsyncClient,
        base_url: str,
        api_key: str = "",
    ) -> None:
        self._client = client
        self._http_client = http_client
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key

    async def snapshot_collections(
        self, *, collection_names: Sequence[str], destination_dir: Path
    ) -> tuple[ArtifactChecksum, ...]:
        await asyncio.to_thread(destination_dir.mkdir, parents=True, exist_ok=True)
        checksums: list[ArtifactChecksum] = []
        for collection_name in collection_names:
            description = await self._client.create_snapshot(collection_name=collection_name)
            if description is None:
                raise BackupError(
                    f"snapshot creation returned no description for {collection_name!r}"
                )
            destination = destination_dir / description.name
            await self._download(
                collection_name=collection_name,
                snapshot_name=description.name,
                destination=destination,
            )
            checksums.append(await asyncio.to_thread(_checksum, destination))
        return tuple(checksums)

    async def _download(
        self, *, collection_name: str, snapshot_name: str, destination: Path
    ) -> None:
        url = f"{self._base_url}/collections/{collection_name}/snapshots/{snapshot_name}"
        headers = {"api-key": self._api_key} if self._api_key else {}
        async with self._http_client.stream("GET", url, headers=headers) as response:
            if response.status_code != 200:
                raise BackupError(
                    f"snapshot download failed for {collection_name}/{snapshot_name}: "
                    f"HTTP {response.status_code}"
                )
            with destination.open("wb") as handle:
                async for chunk in response.aiter_bytes():
                    handle.write(chunk)

    async def collection_aliases(self) -> Mapping[str, str]:
        response = await self._client.get_aliases()
        return {alias.alias_name: alias.collection_name for alias in response.aliases}


__all__ = ["QdrantHttpSnapshotter"]
