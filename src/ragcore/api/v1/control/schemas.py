"""Pydantic transport schemas for the versioned control API."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from ragcore.domain.control import DataPolicy, Scope


class ProblemDetails(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str
    title: str
    status: int
    code: str
    detail: str | None = None
    trace_id: str
    errors: list[dict[str, str]] = Field(default_factory=list)


class ApplicationCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slug: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]{1,62}$")
    display_name: str = Field(min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=1000)
    scopes: list[Scope] = Field(default_factory=list, max_length=20)
    default_space_ids: list[UUID] = Field(default_factory=list, max_length=50)


class ApplicationResponse(BaseModel):
    id: UUID
    workspace_id: UUID
    slug: str
    display_name: str
    scopes: list[Scope]
    default_space_ids: list[UUID]
    status: str
    created_at: datetime


class CredentialIssueRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)
    scopes: list[Scope] = Field(min_length=1, max_length=20)
    expires_at: datetime | None = None


class CredentialIssued(BaseModel):
    id: UUID
    token: str
    token_prefix: str
    scopes: list[Scope]
    created_at: datetime
    expires_at: datetime | None


class KnowledgeSpaceCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slug: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{1,100}$")
    display_name: str = Field(min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=2000)
    data_policy: DataPolicy
    minimum_trust: str | None = None
    retention_days: int = Field(default=90, ge=1, le=3650)


class KnowledgeSpaceResponse(BaseModel):
    id: UUID
    workspace_id: UUID
    slug: str
    display_name: str
    data_policy: DataPolicy
    retention_days: int | None
    status: str
    created_at: datetime


class PrincipalType(StrEnum):
    APPLICATION = "application"
    USER = "user"
    ROLE = "role"


class SpaceGrantCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    principal_type: PrincipalType
    principal_id: UUID
    permissions: list[str] = Field(min_length=1, max_length=10)


class SpaceGrantResponse(BaseModel):
    id: UUID
    space_id: UUID
    principal_type: PrincipalType
    principal_id: UUID
    permissions: list[str]
    created_at: datetime


class PolicyCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation: str = Field(min_length=1, max_length=120)
    knowledge_space_id: UUID | None = None
    required_scopes: list[Scope] = Field(default_factory=list, max_length=20)


class PolicyResponse(BaseModel):
    id: UUID
    workspace_id: UUID
    knowledge_space_id: UUID | None
    operation: str
    required_scopes: list[Scope]
    active: bool
    created_at: datetime


class ApplicationPage(BaseModel):
    items: list[ApplicationResponse]
    next_cursor: str | None = None


class KnowledgeSpacePage(BaseModel):
    items: list[KnowledgeSpaceResponse]
    next_cursor: str | None = None


class PolicyPage(BaseModel):
    items: list[PolicyResponse]
    next_cursor: str | None = None


__all__ = [
    "ApplicationCreate",
    "ApplicationPage",
    "ApplicationResponse",
    "CredentialIssueRequest",
    "CredentialIssued",
    "KnowledgeSpaceCreate",
    "KnowledgeSpacePage",
    "KnowledgeSpaceResponse",
    "PolicyCreate",
    "PolicyPage",
    "PolicyResponse",
    "PrincipalType",
    "ProblemDetails",
    "Scope",
    "SpaceGrantCreate",
    "SpaceGrantResponse",
]
