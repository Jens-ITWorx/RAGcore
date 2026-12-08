"""SQLAlchemy Core table for the distributed alias-lock and saga log."""

from __future__ import annotations

from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    Index,
    MetaData,
    String,
    Table,
    Uuid,
)

metadata = MetaData(schema="indexes")

index_build_operations = Table(
    "index_build_operations",
    metadata,
    Column("id", Uuid(as_uuid=True), primary_key=True),
    Column("alias_name", String(128), nullable=False),
    Column("operation", String(32), nullable=False),
    Column("status", String(32), nullable=False),
    Column("owner_token", String(64), nullable=False),
    Column("collection_name", String(128), nullable=False),
    Column("previous_collection", String(128), nullable=True),
    Column("steps", JSON, nullable=False),
    Column("started_at", DateTime(timezone=True), nullable=False),
    Column("lease_until", DateTime(timezone=True), nullable=False),
    Column("finished_at", DateTime(timezone=True), nullable=True),
    Column("error_code", String(128), nullable=True),
    Column("error_details", JSON, nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)

Index(
    "ix_indexes_operations_alias_started",
    index_build_operations.c.alias_name,
    index_build_operations.c.started_at,
)

__all__ = ["index_build_operations", "metadata"]
