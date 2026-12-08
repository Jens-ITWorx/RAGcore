"""Real ``pg_dump``-based PostgreSQL export."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from urllib.parse import urlsplit

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.application.backup.models import ArtifactChecksum, BackupError


def _to_pg_dump_url(database_url: str) -> str:
    """``pg_dump`` doesn't understand SQLAlchemy's "+psycopg" driver suffix."""

    parsed = urlsplit(database_url)
    scheme = parsed.scheme.split("+", 1)[0]
    return database_url.replace(f"{parsed.scheme}://", f"{scheme}://", 1)


def _checksum(path: Path) -> ArtifactChecksum:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return ArtifactChecksum(
        relative_path=path.name, sha256=digest.hexdigest(), size_bytes=path.stat().st_size
    )


class PgDumpPostgresDumper:
    """Dump via the ``pg_dump`` binary in custom (``-Fc``) format."""

    def __init__(
        self, *, database_url: str, session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        self._database_url = database_url
        self._session_factory = session_factory

    async def dump(self, *, destination: Path) -> ArtifactChecksum:
        pg_dump_url = _to_pg_dump_url(self._database_url)
        process = await asyncio.create_subprocess_exec(
            "pg_dump",
            "--format=custom",
            "--file",
            str(destination),
            pg_dump_url,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await process.communicate()
        if process.returncode != 0:
            raise BackupError(f"pg_dump failed: {stderr.decode(errors='replace')[:500]}")
        return _checksum(destination)

    async def schema_revision(self) -> str:
        async with self._session_factory() as session:
            result = await session.execute(text("SELECT version_num FROM alembic_version"))
            row = result.first()
            if row is None:
                raise BackupError("alembic_version table is empty")
            return str(row[0])


__all__ = ["PgDumpPostgresDumper"]
