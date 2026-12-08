"""SQLAlchemy Core definition for hashed service-account credentials."""

from __future__ import annotations

from sqlalchemy import (
    JSON,
    BigInteger,
    Column,
    DateTime,
    Identity,
    Index,
    LargeBinary,
    MetaData,
    String,
    Table,
    UniqueConstraint,
    Uuid,
)

metadata = MetaData(schema="identity")

credentials = Table(
    "service_account_credentials",
    metadata,
    Column("id", Uuid(as_uuid=True), primary_key=True),
    Column("service_account_id", Uuid(as_uuid=True), nullable=False),
    Column("workspace_id", Uuid(as_uuid=True), nullable=False),
    Column("issue_sequence", BigInteger, Identity(), nullable=False),
    Column("token_prefix", String(32), nullable=False),
    Column("token_digest", LargeBinary(32), nullable=False),
    Column("scopes", JSON, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("expires_at", DateTime(timezone=True), nullable=True),
    Column("revoked_at", DateTime(timezone=True), nullable=True),
    UniqueConstraint("token_digest", name="uq_credentials_token_digest"),
)

Index(
    "ix_credentials_service_account_active",
    credentials.c.service_account_id,
    credentials.c.workspace_id,
    credentials.c.revoked_at,
    credentials.c.expires_at,
)

__all__ = ["credentials", "metadata"]
