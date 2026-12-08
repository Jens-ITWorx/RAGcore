"""Versioned secure upload route."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, Header, Request, UploadFile
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from ragcore.api.v1.control.dependencies import get_control_application
from ragcore.api.v1.control.routes import _problem
from ragcore.application.control.api import ControlPlaneApplication
from ragcore.application.storage import BlobStorageError
from ragcore.domain.authorization import AuthorizationError, Principal
from ragcore.infrastructure.connectors.upload import (
    UploadIdempotencyConflict,
    UploadPolicyError,
    UploadService,
)

from .dependencies import get_upload_principal, get_upload_service
from .schemas import AcceptedJob

router = APIRouter(prefix="/v1", tags=["ingestion"])
_PRINCIPAL_DEPENDENCY = Depends(get_upload_principal)
_CONTROL_DEPENDENCY = Depends(get_control_application)
_UPLOAD_SERVICE_DEPENDENCY = Depends(get_upload_service)


@router.post(
    "/uploads",
    response_model=AcceptedJob,
    status_code=202,
    responses={
        400: {"description": "Invalid upload or request"},
        403: {"description": "Target space is not authorized"},
        413: {"description": "Upload exceeds the size limit"},
        415: {"description": "Upload media type is not supported"},
    },
)
async def create_upload(
    request: Request,
    space_id: Annotated[UUID, Form()],
    file: Annotated[UploadFile, File()],
    idempotency_key: Annotated[str, Header(alias="Idempotency-Key", min_length=16, max_length=128)],
    source_id: Annotated[UUID | None, Form()] = None,
    external_id: Annotated[str | None, Form(max_length=512)] = None,
    locale: Annotated[str | None, Form(max_length=35)] = None,
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    control: ControlPlaneApplication = _CONTROL_DEPENDENCY,
    service: UploadService = _UPLOAD_SERVICE_DEPENDENCY,
) -> AcceptedJob | JSONResponse:
    if external_id is not None and source_id is None:
        return _problem(
            request,
            status=400,
            code="EXTERNAL_ID_REQUIRES_SOURCE",
            title="Invalid upload",
            detail="external_id requires source_id: without it, nothing can be deduplicated.",
        )
    try:
        accepted = await service.accept(
            principal,
            control,
            space_id=space_id,
            source_id=source_id,
            external_id=external_id,
            locale=locale,
            idempotency_key=idempotency_key,
            upload=file,
            filename=file.filename,
            content_type=file.content_type,
            content_length=file.size,
            trace_id=str(getattr(request.state, "request_id", "upload-request")),
        )
    except AuthorizationError:
        return _problem(
            request,
            status=403,
            code="UPLOAD_TARGET_FORBIDDEN",
            title="Forbidden",
            detail="The target knowledge space is not available to this principal.",
        )
    except UploadPolicyError as error:
        return _problem(
            request,
            status=error.status,
            code=error.code,
            title="Invalid upload",
            detail=error.detail,
        )
    except UploadIdempotencyConflict:
        return _problem(
            request,
            status=409,
            code="IDEMPOTENCY_KEY_REUSED",
            title="Idempotency key conflict",
            detail="The idempotency key was already used with a different request.",
        )
    except (BlobStorageError, OSError, SQLAlchemyError):
        return _problem(
            request,
            status=503,
            code="UPLOAD_UNAVAILABLE",
            title="Upload unavailable",
            detail="The upload could not be stored or scheduled.",
        )
    return AcceptedJob(job_id=accepted.job_id, status_url=accepted.status_url)


__all__ = ["create_upload", "router"]
