"""SQLAlchemy Core table for immutable generation profiles."""

from __future__ import annotations

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    UniqueConstraint,
    Uuid,
)

metadata = MetaData(schema="models")

generation_profiles = Table(
    "generation_profiles",
    metadata,
    Column("id", Uuid(as_uuid=True), primary_key=True),
    Column("profile", String(64), nullable=False),
    Column("version", String(64), nullable=False),
    Column("provider", String(32), nullable=False),
    Column("model_identifier", String(128), nullable=False),
    Column("model_digest", String(128), nullable=False),
    Column("context_limit", Integer, nullable=False),
    Column("max_output_tokens", Integer, nullable=False),
    Column("temperature", Float, nullable=False),
    Column("data_policy", String(32), nullable=False),
    Column("timeout_seconds", Float, nullable=False),
    Column("max_retries", Integer, nullable=False),
    Column("active", Boolean, nullable=False, server_default="false"),
    Column("created_at", DateTime(timezone=True), nullable=False),
    UniqueConstraint("profile", "version", name="uq_models_generation_profile_version"),
)

Index(
    "ux_models_generation_profiles_active",
    generation_profiles.c.active,
    unique=True,
    postgresql_where=generation_profiles.c.active.is_(True),
)

__all__ = ["generation_profiles", "metadata"]
