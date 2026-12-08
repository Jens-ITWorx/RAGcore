"""SQLAlchemy Core table definition for append-only audit events."""

from __future__ import annotations

from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    ForeignKeyConstraint,
    Index,
    MetaData,
    String,
    Table,
    Uuid,
)

metadata = MetaData(schema="audit")

audit_events = Table(
    "audit_events",
    metadata,
    Column("id", Uuid(as_uuid=True), primary_key=True),
    Column("workspace_id", Uuid(as_uuid=True), nullable=False),
    Column("event_type", String(128), nullable=False),
    Column("occurred_at", DateTime(timezone=True), nullable=False),
    Column("trace_id", String(128), nullable=False),
    Column("correlation_id", String(128), nullable=True),
    Column("actor_id", Uuid(as_uuid=True), nullable=True),
    Column("application_id", Uuid(as_uuid=True), nullable=True),
    Column("resource_type", String(128), nullable=True),
    Column("resource_id", Uuid(as_uuid=True), nullable=True),
    Column("details", JSON, nullable=False),
    ForeignKeyConstraint(
        ["workspace_id"], ["control.workspaces.id"], ondelete="RESTRICT"
    ),
)

Index("ix_audit_events_workspace_occurred", audit_events.c.workspace_id, audit_events.c.occurred_at)
Index("ix_audit_events_workspace_type", audit_events.c.workspace_id, audit_events.c.event_type)

__all__ = ["audit_events", "metadata"]
