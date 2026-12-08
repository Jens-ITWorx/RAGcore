"""Async SQLAlchemy engine and session lifecycle wiring."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from ragcore.config import Settings


def create_database_engine(settings: Settings, *, pool_size: int | None = None) -> AsyncEngine:
    """Create an async engine from validated application settings.

    ``pool_size`` is for callers that hold several connections at once -- the
    worker runs ``worker_concurrency`` claim loops, and each holds one while it
    claims, heartbeats and transitions a job. Left at SQLAlchemy's default of
    five, raising the loop count would just move the bottleneck from the queue
    to the connection pool, where it shows up as latency rather than as
    anything named.
    """

    if pool_size is None:
        return create_async_engine(settings.database_url, pool_pre_ping=True)
    if pool_size < 1:
        raise ValueError("pool_size must be at least 1")
    return create_async_engine(
        settings.database_url,
        pool_pre_ping=True,
        pool_size=pool_size,
        # Headroom for the short-lived sessions that run beside the claim
        # loops (audit writes, registry bookkeeping), so those never wait on
        # a loop that is mid-job.
        max_overflow=pool_size,
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create non-expiring async sessions bound to an engine."""

    return async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


@asynccontextmanager
async def session_scope(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    """Yield one session, roll back failures, and always close it."""

    async with session_factory() as session:
        try:
            yield session
        except BaseException:
            await session.rollback()
            raise