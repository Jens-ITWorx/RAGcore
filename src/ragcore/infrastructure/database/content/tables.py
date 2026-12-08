"""SQLAlchemy Core tables for content publication state and the source registry."""

from __future__ import annotations

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    Uuid,
)

metadata = MetaData(schema="content")

sources = Table(
    "sources",
    metadata,
    Column("id", Uuid(as_uuid=True), primary_key=True),
    Column("workspace_id", Uuid(as_uuid=True), nullable=False),
    Column("space_id", Uuid(as_uuid=True), nullable=False),
    Column("name", String(120), nullable=False),
    Column("kind", String(16), nullable=False),
    Column("status", String(16), nullable=False),
    Column("config", JSON, nullable=False),
    Column("sync_state", String(32), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    Column("last_sync_at", DateTime(timezone=True), nullable=True),
    Column("last_successful_sync_at", DateTime(timezone=True), nullable=True),
    Column("last_sync_error", String(256), nullable=True),
    Column("last_revision", String(128), nullable=True),
    # NULL means "only when asked", which is what every source did before
    # there was a scheduler. There is deliberately no server default: an
    # upgrade must not start reading anyone's filesystem on a timer.
    Column("sync_interval_seconds", Integer, nullable=True),
    # Redundant over the primary key on purpose: it is the target of
    # ``documents``' composite foreign key, which is what makes "a document
    # never references a source from another workspace/space" an invariant
    # PostgreSQL itself enforces rather than a rule code has to remember.
    UniqueConstraint("id", "workspace_id", "space_id", name="uq_content_source_ownership"),
)

source_sync_runs = Table(
    "source_sync_runs",
    metadata,
    Column("id", Uuid(as_uuid=True), primary_key=True),
    Column(
        "source_id",
        Uuid(as_uuid=True),
        ForeignKey("content.sources.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("started_at", DateTime(timezone=True), nullable=False),
    Column("finished_at", DateTime(timezone=True), nullable=True),
    Column("outcome", String(32), nullable=False),
    Column("discovered", Integer, nullable=False),
    Column("new", Integer, nullable=False),
    Column("changed", Integer, nullable=False),
    Column("unchanged", Integer, nullable=False),
    Column("removed", Integer, nullable=False),
    Column("failed", Integer, nullable=False),
    Column("pending", Integer, nullable=False, server_default="0"),
    Column("error_code", String(64), nullable=True),
    Column("revision", String(128), nullable=True),
    Column("job_id", Uuid(as_uuid=True), nullable=True),
)

source_items = Table(
    "source_items",
    metadata,
    Column(
        "source_id",
        Uuid(as_uuid=True),
        ForeignKey("content.sources.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column("external_id", String(512), primary_key=True),
    Column("fingerprint", String(64), nullable=False),
    Column("locator", String(2048), nullable=False),
    Column("document_id", Uuid(as_uuid=True), nullable=True),
    Column("last_seen_at", DateTime(timezone=True), nullable=False),
    Column("removed", Boolean, nullable=False),
    Column("revision", String(128), nullable=True),
    # Convergence bookkeeping: what discovery saw (``fingerprint``) versus
    # what a child ingestion actually made searchable (``applied_fingerprint``).
    Column("applied_fingerprint", String(64), nullable=True),
    Column("applied_at", DateTime(timezone=True), nullable=True),
    Column("pending_job_id", Uuid(as_uuid=True), nullable=True),
    Column("attempts", Integer, nullable=False, server_default="0"),
    Column("last_failure_code", String(64), nullable=True),
    Column("last_failure_retryable", Boolean, nullable=True),
    # The child ingest job that failed last. A terminally failed item is
    # deliberately never re-enqueued by the next sync (its discovered
    # fingerprint is unchanged, so there is nothing new to apply); recovery
    # runs through retrying that job. Remembering which one it was is what
    # lets the Control Plane say "retry *this*" instead of only "failed".
    Column("last_failure_job_id", Uuid(as_uuid=True), nullable=True),
)

documents = Table(
    "documents",
    metadata,
    Column("id", Uuid(as_uuid=True), primary_key=True),
    Column("workspace_id", Uuid(as_uuid=True), nullable=False),
    Column("space_id", Uuid(as_uuid=True), nullable=False),
    Column("source_id", Uuid(as_uuid=True), nullable=False),
    Column("source_key", String(256), nullable=False),
    Column("external_id", String(512), nullable=False),
    Column("title", String(512), nullable=False),
    Column("source_deleted", Boolean, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    UniqueConstraint(
        "workspace_id", "source_key", "external_id", name="uq_content_document_source"
    ),
    ForeignKeyConstraint(
        ["source_id", "workspace_id", "space_id"],
        ["content.sources.id", "content.sources.workspace_id", "content.sources.space_id"],
        name="fk_content_documents_source",
        ondelete="RESTRICT",
    ),
)

document_versions = Table(
    "document_versions",
    metadata,
    Column("id", Uuid(as_uuid=True), primary_key=True),
    Column(
        "document_id",
        Uuid(as_uuid=True),
        ForeignKey("content.documents.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("source_fingerprint", String(64), nullable=False),
    Column("content_hash", String(64), nullable=False),
    Column("parser_version", String(128), nullable=False),
    Column("chunk_profile_version", String(128), nullable=False),
    Column("state", String(32), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    Column("job_id", Uuid(as_uuid=True), nullable=True),
    Column("source_revision", String(128), nullable=True),
    Column("failure_code", String(64), nullable=True),
    Column("failure_retryable", Boolean, nullable=True),
    Column("failed_at", DateTime(timezone=True), nullable=True),
    UniqueConstraint(
        "document_id",
        "source_fingerprint",
        "content_hash",
        "parser_version",
        "chunk_profile_version",
        name="uq_content_version_identity",
    ),
)

artifacts = Table(
    "artifacts",
    metadata,
    Column("id", Uuid(as_uuid=True), primary_key=True),
    Column(
        "document_version_id",
        Uuid(as_uuid=True),
        ForeignKey("content.document_versions.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("kind", String(64), nullable=False),
    Column("content_hash", String(64), nullable=False),
    Column("storage_key", String(512), nullable=False),
    Column("size_bytes", Integer, nullable=False),
    Column("metadata", JSON, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    UniqueConstraint("document_version_id", "kind", name="uq_content_artifact_kind"),
)

chunks = Table(
    "chunks",
    metadata,
    Column("id", Uuid(as_uuid=True), primary_key=True),
    Column(
        "document_version_id",
        Uuid(as_uuid=True),
        ForeignKey("content.document_versions.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column(
        "parent_id",
        Uuid(as_uuid=True),
        ForeignKey("content.chunks.id", ondelete="RESTRICT"),
        nullable=True,
    ),
    Column("structure_path", String(512), nullable=False),
    Column("content_hash", String(64), nullable=False),
    Column("chunk_profile_version", String(128), nullable=False),
    Column("content", Text, nullable=False),
    Column("token_count", Integer, nullable=False),
    Column("metadata", JSON, nullable=False),
    UniqueConstraint(
        "document_version_id",
        "structure_path",
        "content_hash",
        "chunk_profile_version",
        name="uq_content_chunk_identity",
    ),
)

Index(
    "ix_content_documents_searchable",
    documents.c.workspace_id,
    documents.c.source_deleted,
)
Index(
    "ix_content_documents_space",
    documents.c.space_id,
)
Index(
    "ix_content_documents_source",
    documents.c.source_id,
)
Index(
    "ix_content_sources_workspace",
    sources.c.workspace_id,
    sources.c.space_id,
)
Index(
    "ix_content_source_sync_runs_source",
    source_sync_runs.c.source_id,
    source_sync_runs.c.started_at,
)
Index(
    "ix_content_versions_document_state",
    document_versions.c.document_id,
    document_versions.c.state,
)
Index(
    "ix_content_versions_job",
    document_versions.c.job_id,
)
Index(
    "uq_content_one_published_version",
    document_versions.c.document_id,
    unique=True,
    postgresql_where=document_versions.c.state == "published",
)
Index(
    "ix_content_chunks_version_profile",
    chunks.c.document_version_id,
    chunks.c.chunk_profile_version,
)

__all__ = [
    "artifacts",
    "chunks",
    "document_versions",
    "documents",
    "metadata",
    "source_items",
    "source_sync_runs",
    "sources",
]
