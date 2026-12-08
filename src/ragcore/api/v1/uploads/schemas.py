"""Transport schemas for upload acceptance."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel


class AcceptedJob(BaseModel):
    """Reference to the asynchronously scheduled ingestion job."""

    job_id: UUID
    status_url: str


__all__ = ["AcceptedJob"]
