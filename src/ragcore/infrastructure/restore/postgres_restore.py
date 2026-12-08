"""Real ``pg_restore``-based PostgreSQL restore into a disposable database."""

from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from ragcore.application.restore.models import RestoreError
from ragcore.config import get_settings

_VALID_DATABASE_NAME = re.compile(r"^[a-z][a-z0-9_]{0,62}$")
_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


def _to_pg_url(database_url: str) -> str:
    """``pg_dump``/``pg_restore`` don't understand SQLAlchemy's "+psycopg" suffix."""

    parsed = urlsplit(database_url)
    scheme = parsed.scheme.split("+", 1)[0]
    return database_url.replace(f"{parsed.scheme}://", f"{scheme}://", 1)


def _with_database_name(database_url: str, database_name: str) -> str:
    parsed = urlsplit(database_url)
    return urlunsplit(parsed._replace(path=f"/{database_name}"))


class SqlAlchemyPostgresRestorer:
    """Create a disposable database on the same server and restore into it.

    ``alembic/env.py`` always reads the target URL from
    ``ragcore.config.get_settings().database_url`` (a process-wide,
    ``lru_cache``d singleton), so it cannot be pointed at an arbitrary
    database by passing a URL into ``alembic.config.Config`` alone.
    ``upgrade_to_head`` works around this by temporarily overriding
    ``RAGCORE_DATABASE_URL`` and clearing the settings cache around the one
    blocking ``command.upgrade`` call, then restoring both -- acceptable
    here because this adapter is only ever driven by a single-process,
    non-parallel restore-gate run, never a concurrent request path.
    """

    def __init__(self, *, admin_database_url: str) -> None:
        self._admin_database_url = admin_database_url

    async def create_empty_database(self, *, database_name: str) -> str:
        if not _VALID_DATABASE_NAME.match(database_name):
            raise RestoreError(f"invalid disposable database name: {database_name!r}")
        engine = create_async_engine(self._admin_database_url, isolation_level="AUTOCOMMIT")
        try:
            async with engine.connect() as connection:
                await connection.execute(text(f'CREATE DATABASE "{database_name}"'))
        finally:
            await engine.dispose()
        return _with_database_name(self._admin_database_url, database_name)

    async def restore_dump(self, *, dump_path: Path, target_database_url: str) -> None:
        pg_url = _to_pg_url(target_database_url)
        process = await asyncio.create_subprocess_exec(
            "pg_restore",
            "--format=custom",
            "--no-owner",
            "--dbname",
            pg_url,
            str(dump_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await process.communicate()
        if process.returncode != 0:
            raise RestoreError(f"pg_restore failed: {stderr.decode(errors='replace')[:500]}")

    async def upgrade_to_head(self, *, target_database_url: str) -> str:
        config = Config(str(_REPOSITORY_ROOT / "alembic.ini"))
        original_env_value = os.environ.get("RAGCORE_DATABASE_URL")
        os.environ["RAGCORE_DATABASE_URL"] = target_database_url
        get_settings.cache_clear()
        try:
            await asyncio.to_thread(command.upgrade, config, "head")
        finally:
            if original_env_value is None:
                os.environ.pop("RAGCORE_DATABASE_URL", None)
            else:
                os.environ["RAGCORE_DATABASE_URL"] = original_env_value
            get_settings.cache_clear()

        engine = create_async_engine(target_database_url)
        try:
            async with engine.connect() as connection:
                result = await connection.execute(text("SELECT version_num FROM alembic_version"))
                row = result.first()
                if row is None:
                    raise RestoreError("restored alembic_version table is empty")
                return str(row[0])
        finally:
            await engine.dispose()

    async def drop_database(self, *, database_name: str) -> None:
        if not _VALID_DATABASE_NAME.match(database_name):
            raise RestoreError(f"invalid disposable database name: {database_name!r}")
        engine = create_async_engine(self._admin_database_url, isolation_level="AUTOCOMMIT")
        try:
            async with engine.connect() as connection:
                await connection.execute(
                    text(
                        "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                        "WHERE datname = :name AND pid <> pg_backend_pid()"
                    ),
                    {"name": database_name},
                )
                await connection.execute(text(f'DROP DATABASE IF EXISTS "{database_name}"'))
        finally:
            await engine.dispose()


__all__ = ["SqlAlchemyPostgresRestorer"]
