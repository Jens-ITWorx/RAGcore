"""Versioned job status route.

Gives the ``status_url`` ``POST /v1/uploads`` returns somewhere to resolve --
before this, every accepted upload pointed at a 404.
"""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from ragcore.api.v1.control.routes import _problem
from ragcore.application.jobs import JobService
from ragcore.domain.authorization import Principal

from .dependencies import get_job_service, get_jobs_sync_principal
from .schemas import JobOut, job_out

router = APIRouter(prefix="/v1", tags=["operations"])
_SYNC_PRINCIPAL = Depends(get_jobs_sync_principal)
_JOB_SERVICE_DEPENDENCY = Depends(get_job_service)


@router.get(
    "/jobs/{job_id}",
    response_model=JobOut,
    responses={401: {"description": "Authentication required"}, 404: {"description": "Not found"}},
)
async def get_job(
    request: Request,
    job_id: UUID,
    principal: Principal = _SYNC_PRINCIPAL,
    jobs: JobService = _JOB_SERVICE_DEPENDENCY,
) -> JobOut | JSONResponse:
    # Ownership is a predicate of the read, not a comparison afterwards, and
    # a job with no owner (legacy, pre-0018) is refused rather than allowed
    # through: an unowned job is not "everyone's", it is nobody's.
    job = await jobs.get_owned(job_id, workspace_id=principal.workspace_id)
    if job is None:
        return _problem(
            request,
            status=404,
            code="JOB_NOT_FOUND",
            title="Job not found",
            detail="The requested job was not found.",
        )
    return job_out(job)


__all__ = ["get_job", "router"]
