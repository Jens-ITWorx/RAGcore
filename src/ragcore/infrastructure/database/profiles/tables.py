"""SQLAlchemy Core table for profile-activation decision audit records."""

from __future__ import annotations

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Uuid,
)

metadata = MetaData(schema="profiles")

activation_decisions = Table(
    "activation_decisions",
    metadata,
    Column("id", Uuid(as_uuid=True), primary_key=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("dataset_id", String(64), nullable=False),
    Column("dataset_version", String(64), nullable=False),
    Column("baseline_run_id", Uuid(as_uuid=True), nullable=False),
    Column("candidate_run_id", Uuid(as_uuid=True), nullable=False),
    Column("baseline_profile", JSON, nullable=False),
    Column("candidate_profile", JSON, nullable=False),
    Column("gate_thresholds_version", String(64), nullable=False),
    Column("gate_passed", Boolean, nullable=False),
    Column("gate_regressions", JSON, nullable=False),
    Column("activated", Boolean, nullable=False),
    Column("candidate_alias_name", String(128), nullable=True),
    Column("candidate_collection_name", String(128), nullable=True),
    Column("candidate_version", String(128), nullable=True),
    Column("candidate_model_digest", String(128), nullable=True),
    Column("index_operation_id", Uuid(as_uuid=True), nullable=True),
    Column("previous_collection", String(128), nullable=True),
    Column("rolled_back", Boolean, nullable=False),
    Column("rolled_back_at", DateTime(timezone=True), nullable=True),
)

embedding_selection_state = Table(
    "embedding_selection_state",
    metadata,
    Column("singleton_id", Integer, primary_key=True),
    Column("generation", Integer, nullable=False),
    Column("initialized", Boolean, nullable=False),
    Column("active_selection", JSON, nullable=True),
    Column("previous_selection", JSON, nullable=True),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)

embedding_selection_operations = Table(
    "embedding_selection_operations",
    metadata,
    Column("operation_id", Uuid(as_uuid=True), primary_key=True),
    Column("action", String(16), nullable=False),
    Column("expected_generation", Integer, nullable=False),
    Column("request_fingerprint", String(64), nullable=False),
    Column("result_generation", Integer, nullable=False),
    Column("result_selection", JSON, nullable=False),
    Column("operation_evidence", JSON, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

Index(
    "ix_profiles_embedding_selection_operations_created_at",
    embedding_selection_operations.c.created_at,
)

Index(
    "ix_profiles_activation_decisions_created_at",
    activation_decisions.c.created_at,
)

__all__ = [
    "activation_decisions",
    "embedding_selection_operations",
    "embedding_selection_state",
    "metadata",
]
