"""Request-scoped job infrastructure dependencies."""

from __future__ import annotations

from typing import cast

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.api.v1.control.bearer_auth import bearer_principal
from ragcore.api.v1.control.dependencies import ControlAPIProblem
from ragcore.application.jobs import JobService
from ragcore.domain.control import Scope
from ragcore.infrastructure.database.jobs import PostgresJobRepository

get_jobs_sync_principal = bearer_principal(Scope.SOURCES_SYNC)


def get_job_service(request: Request) -> JobService:
    factory = getattr(request.app.state, "session_factory", None)
    if not isinstance(factory, async_sessionmaker):
        raise ControlAPIProblem(
            503,
            "JOBS_UNAVAILABLE",
            "Jobs unavailable",
            "The jobs service is unavailable.",
        )
    return JobService(PostgresJobRepository(cast(async_sessionmaker[AsyncSession], factory)))


__all__ = ["get_job_service", "get_jobs_sync_principal"]
