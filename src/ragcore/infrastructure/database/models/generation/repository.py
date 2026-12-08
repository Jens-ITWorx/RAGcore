"""PostgreSQL-backed persistence for immutable generation profiles."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, cast
from uuid import UUID

from sqlalchemy import insert, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.domain.control.entities import DataPolicy
from ragcore.domain.models import GenerationProfile, GenerationProvider

from .tables import generation_profiles as profiles_table


class GenerationProfileRepositoryError(RuntimeError):
    """Raised when a stored generation profile row cannot be persisted or decoded."""


def _row_to_profile(row: Any) -> GenerationProfile:
    row = cast(dict[str, Any], row)
    return GenerationProfile(
        id=row["id"],
        profile=row["profile"],
        version=row["version"],
        provider=GenerationProvider(row["provider"]),
        model_identifier=row["model_identifier"],
        model_digest=row["model_digest"],
        context_limit=row["context_limit"],
        max_output_tokens=row["max_output_tokens"],
        temperature=row["temperature"],
        data_policy=DataPolicy(row["data_policy"]),
        timeout_seconds=row["timeout_seconds"],
        max_retries=row["max_retries"],
    )


class PostgresGenerationProfileStore:
    """Register-by-UUID, activate-by-UUID persistence, mirroring the embedding store."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def add(self, profile: GenerationProfile) -> None:
        async with self._session_factory() as session, session.begin():
            try:
                await session.execute(
                    insert(profiles_table).values(
                        id=profile.id,
                        profile=profile.profile,
                        version=profile.version,
                        provider=profile.provider.value,
                        model_identifier=profile.model_identifier,
                        model_digest=profile.model_digest,
                        context_limit=profile.context_limit,
                        max_output_tokens=profile.max_output_tokens,
                        temperature=profile.temperature,
                        data_policy=profile.data_policy.value,
                        timeout_seconds=profile.timeout_seconds,
                        max_retries=profile.max_retries,
                        active=False,
                        created_at=datetime.now(UTC),
                    )
                )
            except IntegrityError as error:
                raise GenerationProfileRepositoryError(
                    "generation profile id or logical revision is already registered"
                ) from error

    async def get(self, profile_id: UUID) -> GenerationProfile | None:
        async with self._session_factory() as session:
            row = (
                (
                    await session.execute(
                        select(profiles_table).where(profiles_table.c.id == profile_id)
                    )
                )
                .mappings()
                .first()
            )
            return _row_to_profile(row) if row is not None else None

    async def activate(self, profile_id: UUID) -> None:
        async with self._session_factory() as session, session.begin():
            existing = (
                await session.execute(
                    select(profiles_table.c.id).where(profiles_table.c.id == profile_id)
                )
            ).scalar_one_or_none()
            if existing is None:
                raise GenerationProfileRepositoryError("generation profile was not found")
            await session.execute(
                update(profiles_table)
                .where(profiles_table.c.active.is_(True))
                .values(active=False)
            )
            await session.execute(
                update(profiles_table)
                .where(profiles_table.c.id == profile_id)
                .values(active=True)
            )

    async def get_active(self) -> GenerationProfile | None:
        async with self._session_factory() as session:
            row = (
                (
                    await session.execute(
                        select(profiles_table).where(profiles_table.c.active.is_(True))
                    )
                )
                .mappings()
                .first()
            )
            return _row_to_profile(row) if row is not None else None


__all__ = ["GenerationProfileRepositoryError", "PostgresGenerationProfileStore"]
