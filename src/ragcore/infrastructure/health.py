"""Bounded dependency probes for the readiness endpoint."""

from __future__ import annotations

import asyncio
import os
import ssl
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from sqlalchemy import text

from ragcore.config import Settings
from ragcore.infrastructure.database import create_database_engine

Probe = Callable[[], Awaitable[None]]
ComponentStatus = Literal["ok", "unavailable"]
ReadinessStatus = Literal["ok", "degraded", "unavailable"]


@dataclass(frozen=True, slots=True)
class ComponentResult:
    """Stable result for one readiness dependency."""

    status: ComponentStatus
    latency_ms: float
    code: str | None = None


@dataclass(frozen=True, slots=True)
class ReadinessResult:
    """Aggregate readiness result without exposing dependency exceptions."""

    status: ReadinessStatus
    components: dict[str, ComponentResult]


class ReadinessChecker:
    """Run required dependency probes with one strict timeout per probe."""

    def __init__(
        self,
        probes: Mapping[str, Probe],
        *,
        timeout_seconds: float = 1.0,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero")
        self._probes = dict(probes)
        self._timeout_seconds = timeout_seconds

    async def check(self) -> ReadinessResult:
        """Probe all dependencies concurrently and return stable component details."""

        results = await asyncio.gather(
            *(self._run_probe(name, probe) for name, probe in self._probes.items())
        )
        components = dict(zip(self._probes, results, strict=True))
        status: ReadinessStatus = (
            "ok" if all(result.status == "ok" for result in components.values()) else "unavailable"
        )
        return ReadinessResult(status=status, components=components)

    async def _run_probe(self, name: str, probe: Probe) -> ComponentResult:
        started = time.perf_counter()
        try:
            await asyncio.wait_for(probe(), timeout=self._timeout_seconds)
        except TimeoutError:
            return ComponentResult(
                status="unavailable",
                latency_ms=_latency_ms(started),
                code=f"{name.upper()}_TIMEOUT",
            )
        except Exception:
            return ComponentResult(
                status="unavailable",
                latency_ms=_latency_ms(started),
                code=f"{name.upper()}_UNAVAILABLE",
            )
        return ComponentResult(status="ok", latency_ms=_latency_ms(started))


def create_readiness_checker(
    settings: Settings,
    *,
    timeout_seconds: float = 1.0,
) -> ReadinessChecker:
    """Create the production probes from validated runtime settings."""

    return ReadinessChecker(
        {
            "postgres": lambda: _check_postgres(settings),
            "qdrant": lambda: _check_qdrant(settings),
            "storage": lambda: _check_storage(settings),
        },
        timeout_seconds=timeout_seconds,
    )


async def _check_postgres(settings: Settings) -> None:
    engine = create_database_engine(settings)
    try:
        async with engine.connect() as connection:
            result = await connection.execute(text("SELECT 1"))
            if result.scalar_one() != 1:
                raise RuntimeError("database probe returned an unexpected result")
    finally:
        await engine.dispose()


async def _check_qdrant(settings: Settings) -> None:
    parsed = urlsplit(settings.qdrant_url)
    hostname = parsed.hostname
    if hostname is None:
        raise ValueError("qdrant URL has no hostname")

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    ssl_context = ssl.create_default_context() if parsed.scheme == "https" else None
    path = f"{parsed.path.rstrip('/')}/healthz" if parsed.path.rstrip("/") else "/healthz"
    host_header = hostname if parsed.port is None else f"{hostname}:{port}"
    api_key = settings.qdrant_api_key.get_secret_value()
    request = (
        f"GET {path} HTTP/1.1\r\n"
        f"Host: {host_header}\r\n"
        "Connection: close\r\n"
        f"api-key: {api_key}\r\n"
        "\r\n"
    ).encode("ascii")

    writer: asyncio.StreamWriter | None = None
    try:
        _reader, writer = await asyncio.open_connection(
            hostname,
            port,
            ssl=ssl_context,
        )
        writer.write(request)
        await writer.drain()
        status_line = await _reader.readline()
        parts = status_line.split()
        if len(parts) < 2 or int(parts[1]) < 200 or int(parts[1]) >= 300:
            raise ConnectionError("qdrant health endpoint unavailable")
    finally:
        if writer is not None:
            writer.close()
            await writer.wait_closed()


async def _check_storage(settings: Settings) -> None:
    paths = (settings.blob_root, settings.parsed_root, settings.temp_root)
    await asyncio.to_thread(_assert_storage_paths, paths)


def _assert_storage_paths(paths: tuple[Path, ...]) -> None:
    for path in paths:
        if not path.is_dir() or not os.access(path, os.R_OK | os.W_OK):
            raise OSError("required storage path is unavailable")


def _latency_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)