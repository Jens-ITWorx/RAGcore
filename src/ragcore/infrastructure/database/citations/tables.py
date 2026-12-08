"""SQLAlchemy table for immutable content citations."""

from __future__ import annotations

from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    ForeignKey,
    Index,
    MetaData,
    String,
    Table,
    Text,
    Uuid,
)

metadata = MetaData(schema="content")

citations = Table(
    "citations",
    metadata,
    Column("id", Uuid(as_uuid=True), primary_key=True),
    Column("workspace_id", Uuid(as_uuid=True), nullable=False),
    Column("space_id", Uuid(as_uuid=True), nullable=False),
    Column(
        "document_id",
        Uuid(as_uuid=True),
        ForeignKey("content.documents.id", ondelete="RESTRICT"),
        nullable=False,
    ),
    Column(
        "document_version_id",
        Uuid(as_uuid=True),
        ForeignKey("content.document_versions.id", ondelete="RESTRICT"),
        nullable=False,
    ),
    Column(
        "chunk_id",
        Uuid(as_uuid=True),
        ForeignKey("content.chunks.id", ondelete="RESTRICT"),
        nullable=False,
    ),
    Column(
        "parent_chunk_id",
        Uuid(as_uuid=True),
        ForeignKey("content.chunks.id", ondelete="RESTRICT"),
        nullable=True,
    ),
    Column("location", JSON, nullable=False),
    Column("excerpt", Text, nullable=False),
    Column("excerpt_checksum", String(64), nullable=False),
    Column("source_uri", String(2048), nullable=False),
    Column("acquired_at", DateTime(timezone=True), nullable=False),
    Column("retrieval_run_id", Uuid(as_uuid=True), nullable=False),
    Column("index_alias", String(256), nullable=False),
    Column("profile_version", String(256), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

Index(
    "ix_content_citations_workspace_space",
    citations.c.workspace_id,
    citations.c.space_id,
)
Index(
    "ix_content_citations_document_version",
    citations.c.document_version_id,
)

__all__ = ["citations", "metadata"]