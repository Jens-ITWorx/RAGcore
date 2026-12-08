"""SQLAlchemy Core table definitions for the control schema."""

from __future__ import annotations

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    ForeignKeyConstraint,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    UniqueConstraint,
    Uuid,
    func,
)

metadata = MetaData(schema="control")

workspaces = Table(
    "workspaces",
    metadata,
    Column("id", Uuid(as_uuid=True), primary_key=True),
    Column("name", String(120), nullable=False),
    Column("slug", String(64), nullable=False, unique=True),
    Column("active", Boolean, nullable=False, server_default="true"),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)

applications = Table(
    "applications",
    metadata,
    Column("id", Uuid(as_uuid=True), primary_key=True),
    Column("workspace_id", Uuid(as_uuid=True), nullable=False),
    Column("name", String(120), nullable=False),
    Column("slug", String(64), nullable=False),
    Column("scopes", JSON, nullable=False),
    Column("active", Boolean, nullable=False, server_default="true"),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    ForeignKeyConstraint(["workspace_id"], ["control.workspaces.id"], ondelete="CASCADE"),
    UniqueConstraint("id", "workspace_id", name="uq_applications_id_workspace"),
    UniqueConstraint("workspace_id", "slug", name="uq_applications_workspace_slug"),
)

application_default_spaces = Table(
    "application_default_spaces",
    metadata,
    Column("application_id", Uuid(as_uuid=True), primary_key=True),
    Column("workspace_id", Uuid(as_uuid=True), nullable=False),
    Column("knowledge_space_id", Uuid(as_uuid=True), primary_key=True),
    ForeignKeyConstraint(
        ["application_id", "workspace_id"],
        ["control.applications.id", "control.applications.workspace_id"],
        ondelete="CASCADE",
    ),
    ForeignKeyConstraint(
        ["knowledge_space_id", "workspace_id"],
        ["control.spaces.id", "control.spaces.workspace_id"],
        ondelete="CASCADE",
    ),
)

service_accounts = Table(
    "service_accounts",
    metadata,
    Column("id", Uuid(as_uuid=True), primary_key=True),
    Column("workspace_id", Uuid(as_uuid=True), nullable=False),
    Column("application_id", Uuid(as_uuid=True), nullable=False),
    Column("name", String(120), nullable=False),
    Column("scopes", JSON, nullable=False),
    Column("active", Boolean, nullable=False, server_default="true"),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    ForeignKeyConstraint(
        ["application_id", "workspace_id"],
        ["control.applications.id", "control.applications.workspace_id"],
        ondelete="CASCADE",
    ),
    UniqueConstraint("id", "workspace_id", name="uq_service_accounts_id_workspace"),
)

spaces = Table(
    "spaces",
    metadata,
    Column("id", Uuid(as_uuid=True), primary_key=True),
    Column("workspace_id", Uuid(as_uuid=True), nullable=False),
    Column("name", String(120), nullable=False),
    Column("slug", String(64), nullable=False),
    Column("active", Boolean, nullable=False, server_default="true"),
    Column("trust_required", Boolean, nullable=False, server_default="false"),
    Column("data_policy", String(32), nullable=False, server_default="local_only"),
    Column("retention_days", Integer, nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    ForeignKeyConstraint(["workspace_id"], ["control.workspaces.id"], ondelete="CASCADE"),
    UniqueConstraint("id", "workspace_id", name="uq_spaces_id_workspace"),
    UniqueConstraint("workspace_id", "slug", name="uq_spaces_workspace_slug"),
)

grants = Table(
    "grants",
    metadata,
    Column("id", Uuid(as_uuid=True), primary_key=True),
    Column("workspace_id", Uuid(as_uuid=True), nullable=False),
    Column("application_id", Uuid(as_uuid=True), nullable=False),
    Column("knowledge_space_id", Uuid(as_uuid=True), nullable=False),
    Column("role", String(32), nullable=False),
    Column("active", Boolean, nullable=False, server_default="true"),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    ForeignKeyConstraint(
        ["application_id", "workspace_id"],
        ["control.applications.id", "control.applications.workspace_id"],
        ondelete="CASCADE",
    ),
    ForeignKeyConstraint(
        ["knowledge_space_id", "workspace_id"],
        ["control.spaces.id", "control.spaces.workspace_id"],
        ondelete="CASCADE",
    ),
    UniqueConstraint(
        "application_id", "knowledge_space_id", "role", name="uq_grants_application_space_role"
    ),
)

user_grants = Table(
    "user_grants",
    metadata,
    Column("id", Uuid(as_uuid=True), primary_key=True),
    Column("workspace_id", Uuid(as_uuid=True), nullable=False),
    Column("user_id", Uuid(as_uuid=True), nullable=False),
    Column("knowledge_space_id", Uuid(as_uuid=True), nullable=False),
    Column("role", String(32), nullable=False),
    Column("active", Boolean, nullable=False, server_default="true"),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    ForeignKeyConstraint(
        ["knowledge_space_id", "workspace_id"],
        ["control.spaces.id", "control.spaces.workspace_id"],
        ondelete="CASCADE",
    ),
    UniqueConstraint(
        "user_id", "knowledge_space_id", "role", name="uq_user_grants_user_space_role"
    ),
)
policies = Table(
    "policies",
    metadata,
    Column("id", Uuid(as_uuid=True), primary_key=True),
    Column("workspace_id", Uuid(as_uuid=True), nullable=False),
    Column("knowledge_space_id", Uuid(as_uuid=True), nullable=True),
    Column("operation", String(120), nullable=False),
    Column("required_scopes", JSON, nullable=False),
    Column("active", Boolean, nullable=False, server_default="true"),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    ForeignKeyConstraint(["workspace_id"], ["control.workspaces.id"], ondelete="CASCADE"),
    ForeignKeyConstraint(
        ["knowledge_space_id", "workspace_id"],
        ["control.spaces.id", "control.spaces.workspace_id"],
        ondelete="CASCADE",
    ),
)

Index(
    "uq_policies_workspace_operation",
    policies.c.workspace_id,
    policies.c.operation,
    unique=True,
    postgresql_where=policies.c.knowledge_space_id.is_(None),
)
Index(
    "uq_policies_workspace_space_operation",
    policies.c.workspace_id,
    policies.c.knowledge_space_id,
    policies.c.operation,
    unique=True,
    postgresql_where=policies.c.knowledge_space_id.is_not(None),
)

__all__ = [
    "application_default_spaces",
    "applications",
    "grants",
    "metadata",
    "policies",
    "service_accounts",
    "spaces",
    "workspaces",
]
