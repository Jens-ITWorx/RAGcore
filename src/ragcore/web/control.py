"""Server-rendered control-plane administration screens."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from ragcore.api.v1.control.dependencies import (
    get_control_application,
    get_credential_service,
    get_principal,
)
from ragcore.api.v1.uploads.dependencies import get_upload_service
from ragcore.application.control.api import ControlPlaneApplication
from ragcore.application.identity.credentials import ServiceAccountCredentialService
from ragcore.application.storage import BlobStorageError
from ragcore.domain.authorization import AuthorizationError, Principal
from ragcore.domain.control import DataPolicy, Scope
from ragcore.domain.identity import CredentialError
from ragcore.infrastructure.connectors.upload import (
    UploadIdempotencyConflict,
    UploadPolicyError,
    UploadService,
)
from ragcore.web.shell import shell_context

_TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATE_DIR))
router = APIRouter(prefix="/admin/control", tags=["control-admin"])
_PRINCIPAL_DEPENDENCY = Depends(get_principal)
_CONTROL_DEPENDENCY = Depends(get_control_application)
_CREDENTIAL_SERVICE_DEPENDENCY = Depends(get_credential_service)
_UPLOAD_SERVICE_DEPENDENCY = Depends(get_upload_service)
_NAME_FORM = Form(min_length=1, max_length=120)
_SCOPES_FORM = Form(min_length=1)
_SLUG_FORM = Form(min_length=1, max_length=64)
_RETENTION_DAYS_FORM = Form(default=None, gt=0)
_FILE_FORM = File()


def _context(
    request: Request,
    *,
    title: str,
    active_nav: str,
    principal: Principal | None = None,
    **values: object,
) -> dict[str, object]:
    return {
        "request": request,
        "title": title,
        **shell_context(request, principal, active_nav=active_nav),
        **values,
    }


def _forbidden(
    request: Request, title: str, *, active_nav: str, principal: Principal
) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="error.html",
        context=_context(
            request,
            title=title,
            active_nav=active_nav,
            principal=principal,
            state="forbidden",
            message="You are not authorized to manage this control-plane resource.",
        ),
        status_code=403,
    )


def _error(request: Request, title: str, *, active_nav: str, principal: Principal) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="error.html",
        context=_context(
            request,
            title=title,
            active_nav=active_nav,
            principal=principal,
            state="error",
            message="The control-plane data could not be loaded. Try again later.",
        ),
        status_code=503,
    )


def _parse_scopes(values: Iterable[str]) -> frozenset[Scope]:
    try:
        return frozenset(Scope(value) for value in values)
    except ValueError as error:
        raise CredentialError("one or more requested scopes are invalid") from error


@router.get("/applications", response_class=HTMLResponse)
async def applications_page(
    request: Request,
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    service: ControlPlaneApplication = _CONTROL_DEPENDENCY,
) -> HTMLResponse:
    try:
        applications = await service.list_applications(principal)
    except AuthorizationError:
        return _forbidden(request, "Applications", active_nav="applications", principal=principal)
    except SQLAlchemyError:
        return _error(request, "Applications", active_nav="applications", principal=principal)
    return templates.TemplateResponse(
        request=request,
        name="applications.html",
        context=_context(
            request,
            title="Applications",
            active_nav="applications",
            principal=principal,
            applications=applications,
            empty=not applications,
        ),
    )


@router.get("/applications/{application_id}/credentials/new", response_class=HTMLResponse)
async def credential_form(
    request: Request,
    application_id: UUID,
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    service: ControlPlaneApplication = _CONTROL_DEPENDENCY,
) -> HTMLResponse:
    try:
        application = await service.get_application(principal, application_id)
    except AuthorizationError:
        return _forbidden(
            request, "Issue credential", active_nav="applications", principal=principal
        )
    except LookupError:
        return templates.TemplateResponse(
            request=request,
            name="error.html",
            context=_context(
                request,
                title="Issue credential",
                active_nav="applications",
                principal=principal,
                state="empty",
                message="Application not found.",
            ),
            status_code=404,
        )
    return templates.TemplateResponse(
        request=request,
        name="credential_form.html",
        context=_context(
            request,
            title="Issue credential",
            active_nav="applications",
            principal=principal,
            breadcrumbs=(
                ("Applications", "/admin/control/applications"),
                (application.name, None),
                ("Issue credential", None),
            ),
            application=application,
            scopes=sorted(Scope, key=lambda item: item.value),
        ),
    )


@router.post("/applications/{application_id}/credentials", response_class=HTMLResponse)
async def issue_credential(
    request: Request,
    application_id: UUID,
    name: str = _NAME_FORM,
    scopes: list[str] = _SCOPES_FORM,
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    service: ControlPlaneApplication = _CONTROL_DEPENDENCY,
    credential_service: ServiceAccountCredentialService = _CREDENTIAL_SERVICE_DEPENDENCY,
) -> HTMLResponse:
    try:
        service_account = await service.create_service_account(
            principal,
            application_id=application_id,
            name=name,
            scopes=_parse_scopes(scopes),
        )
        issued = await credential_service.issue(
            service_account,
            scopes=_parse_scopes(scopes),
        )
    except AuthorizationError:
        return _forbidden(
            request, "Issue credential", active_nav="applications", principal=principal
        )
    except LookupError:
        return templates.TemplateResponse(
            request=request,
            name="error.html",
            context=_context(
                request,
                title="Issue credential",
                active_nav="applications",
                principal=principal,
                state="empty",
                message="Application not found.",
            ),
            status_code=404,
        )
    except (CredentialError, ValueError):
        return templates.TemplateResponse(
            request=request,
            name="error.html",
            context=_context(
                request,
                title="Issue credential",
                active_nav="applications",
                principal=principal,
                state="error",
                message="The credential could not be issued with those values.",
            ),
            status_code=400,
        )
    return templates.TemplateResponse(
        request=request,
        name="credential_issued.html",
        context=_context(
            request,
            title="Credential issued",
            active_nav="applications",
            principal=principal,
            breadcrumbs=(
                ("Applications", "/admin/control/applications"),
                ("Credential issued", None),
            ),
            token=issued.token,
            token_prefix=issued.credential.token_prefix,
            application_name=name,
        ),
        status_code=201,
    )


@router.get("/spaces", response_class=HTMLResponse)
async def spaces_page(
    request: Request,
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    service: ControlPlaneApplication = _CONTROL_DEPENDENCY,
) -> HTMLResponse:
    try:
        spaces = await service.list_spaces(principal)
    except AuthorizationError:
        return _forbidden(request, "Knowledge spaces", active_nav="spaces", principal=principal)
    except SQLAlchemyError:
        return _error(request, "Knowledge spaces", active_nav="spaces", principal=principal)
    return templates.TemplateResponse(
        request=request,
        name="spaces.html",
        context=_context(
            request,
            title="Knowledge spaces",
            active_nav="spaces",
            principal=principal,
            spaces=spaces,
            empty=not spaces,
        ),
    )


@router.get("/spaces/new", response_class=HTMLResponse)
async def new_space_form(
    request: Request,
    principal: Principal = _PRINCIPAL_DEPENDENCY,
) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="space_form.html",
        context=_context(
            request,
            title="New knowledge space",
            active_nav="spaces",
            principal=principal,
            breadcrumbs=(
                ("Knowledge spaces", "/admin/control/spaces"),
                ("New knowledge space", None),
            ),
            data_policies=list(DataPolicy),
            form_error=None,
        ),
    )


@router.post("/spaces", response_class=HTMLResponse, response_model=None)
async def create_space(
    request: Request,
    name: str = _NAME_FORM,
    slug: str = _SLUG_FORM,
    data_policy: str = Form(default=DataPolicy.LOCAL_ONLY.value),
    retention_days: int | None = _RETENTION_DAYS_FORM,
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    service: ControlPlaneApplication = _CONTROL_DEPENDENCY,
) -> HTMLResponse | RedirectResponse:
    try:
        parsed_policy = DataPolicy(data_policy)
    except ValueError:
        parsed_policy = DataPolicy.LOCAL_ONLY
    try:
        await service.create_space(
            principal,
            slug=slug,
            display_name=name,
            data_policy=parsed_policy,
            retention_days=retention_days or 90,
        )
    except AuthorizationError:
        return _forbidden(request, "New knowledge space", active_nav="spaces", principal=principal)
    except (LookupError, ValueError):
        return templates.TemplateResponse(
            request=request,
            name="space_form.html",
            context=_context(
                request,
                title="New knowledge space",
                active_nav="spaces",
                principal=principal,
                breadcrumbs=(
                    ("Knowledge spaces", "/admin/control/spaces"),
                    ("New knowledge space", None),
                ),
                data_policies=list(DataPolicy),
                form_error=(
                    "That slug must be lowercase letters, numbers and single hyphens, "
                    "and the name cannot be empty."
                ),
            ),
            status_code=400,
        )
    except IntegrityError:
        return templates.TemplateResponse(
            request=request,
            name="space_form.html",
            context=_context(
                request,
                title="New knowledge space",
                active_nav="spaces",
                principal=principal,
                breadcrumbs=(
                    ("Knowledge spaces", "/admin/control/spaces"),
                    ("New knowledge space", None),
                ),
                data_policies=list(DataPolicy),
                form_error="A knowledge space with that slug already exists.",
            ),
            status_code=400,
        )
    return RedirectResponse("/admin/control/spaces", status_code=303)


@router.post("/spaces/{space_id}/activate", response_class=HTMLResponse, response_model=None)
async def activate_space(
    request: Request,
    space_id: UUID,
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    service: ControlPlaneApplication = _CONTROL_DEPENDENCY,
) -> HTMLResponse | RedirectResponse:
    try:
        await service.activate_space(principal, space_id)
    except AuthorizationError:
        return _forbidden(request, "Knowledge spaces", active_nav="spaces", principal=principal)
    except LookupError:
        return templates.TemplateResponse(
            request=request,
            name="error.html",
            context=_context(
                request,
                title="Knowledge spaces",
                active_nav="spaces",
                principal=principal,
                state="empty",
                message="Knowledge space not found.",
                return_url="/admin/control/spaces",
                return_label="Return to knowledge spaces",
            ),
            status_code=404,
        )
    return RedirectResponse("/admin/control/spaces", status_code=303)


@router.post("/spaces/{space_id}/deactivate", response_class=HTMLResponse, response_model=None)
async def deactivate_space(
    request: Request,
    space_id: UUID,
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    service: ControlPlaneApplication = _CONTROL_DEPENDENCY,
) -> HTMLResponse | RedirectResponse:
    try:
        await service.deactivate_space(principal, space_id)
    except AuthorizationError:
        return _forbidden(request, "Knowledge spaces", active_nav="spaces", principal=principal)
    except LookupError:
        return templates.TemplateResponse(
            request=request,
            name="error.html",
            context=_context(
                request,
                title="Knowledge spaces",
                active_nav="spaces",
                principal=principal,
                state="empty",
                message="Knowledge space not found.",
                return_url="/admin/control/spaces",
                return_label="Return to knowledge spaces",
            ),
            status_code=404,
        )
    return RedirectResponse("/admin/control/spaces", status_code=303)


@router.get("/spaces/{space_id}/grants", response_class=HTMLResponse)
async def grants_page(
    request: Request,
    space_id: UUID,
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    service: ControlPlaneApplication = _CONTROL_DEPENDENCY,
) -> HTMLResponse:
    try:
        spaces = await service.list_spaces(principal)
    except AuthorizationError:
        return _forbidden(request, "Grants", active_nav="spaces", principal=principal)
    except SQLAlchemyError:
        return _error(request, "Grants", active_nav="spaces", principal=principal)
    space = next((item for item in spaces if item.id == space_id), None)
    if space is None:
        return templates.TemplateResponse(
            request=request,
            name="error.html",
            context=_context(
                request,
                title="Grants",
                active_nav="spaces",
                principal=principal,
                state="empty",
                message="Knowledge space not found.",
                return_url="/admin/control/spaces",
                return_label="Return to knowledge spaces",
            ),
            status_code=404,
        )
    try:
        grants = await service.list_space_grants(principal, space_id)
    except AuthorizationError:
        return _forbidden(request, "Grants", active_nav="spaces", principal=principal)
    except SQLAlchemyError:
        return _error(request, "Grants", active_nav="spaces", principal=principal)
    return templates.TemplateResponse(
        request=request,
        name="grants.html",
        context=_context(
            request,
            title="Grants",
            active_nav="spaces",
            principal=principal,
            breadcrumbs=(
                ("Knowledge spaces", "/admin/control/spaces"),
                (space.name, None),
                ("Grants", None),
            ),
            space=space,
            grants=grants,
            empty=not grants,
        ),
    )


@router.get("/spaces/{space_id}/documents", response_class=HTMLResponse)
async def documents_page(
    request: Request,
    space_id: UUID,
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    service: ControlPlaneApplication = _CONTROL_DEPENDENCY,
) -> HTMLResponse:
    try:
        spaces = await service.list_spaces(principal)
    except AuthorizationError:
        return _forbidden(request, "Documents", active_nav="spaces", principal=principal)
    except SQLAlchemyError:
        return _error(request, "Documents", active_nav="spaces", principal=principal)
    space = next((item for item in spaces if item.id == space_id), None)
    if space is None:
        return templates.TemplateResponse(
            request=request,
            name="error.html",
            context=_context(
                request,
                title="Documents",
                active_nav="spaces",
                principal=principal,
                state="empty",
                message="Knowledge space not found.",
                return_url="/admin/control/spaces",
                return_label="Return to knowledge spaces",
            ),
            status_code=404,
        )
    try:
        documents = await service.list_space_documents_with_status(principal, space_id)
    except AuthorizationError:
        return _forbidden(request, "Documents", active_nav="spaces", principal=principal)
    except SQLAlchemyError:
        return _error(request, "Documents", active_nav="spaces", principal=principal)
    return templates.TemplateResponse(
        request=request,
        name="documents.html",
        context=_context(
            request,
            title="Documents",
            active_nav="spaces",
            principal=principal,
            breadcrumbs=(
                ("Knowledge spaces", "/admin/control/spaces"),
                (space.name, None),
                ("Documents", None),
            ),
            space=space,
            documents=documents,
            empty=not documents,
        ),
    )


@router.get("/spaces/{space_id}/documents/upload", response_class=HTMLResponse)
async def upload_form(
    request: Request,
    space_id: UUID,
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    service: ControlPlaneApplication = _CONTROL_DEPENDENCY,
) -> HTMLResponse:
    try:
        spaces = await service.list_spaces(principal)
    except AuthorizationError:
        return _forbidden(request, "Upload document", active_nav="spaces", principal=principal)
    except SQLAlchemyError:
        return _error(request, "Upload document", active_nav="spaces", principal=principal)
    space = next((item for item in spaces if item.id == space_id), None)
    if space is None:
        return templates.TemplateResponse(
            request=request,
            name="error.html",
            context=_context(
                request,
                title="Upload document",
                active_nav="spaces",
                principal=principal,
                state="empty",
                message="Knowledge space not found.",
                return_url="/admin/control/spaces",
                return_label="Return to knowledge spaces",
            ),
            status_code=404,
        )
    return templates.TemplateResponse(
        request=request,
        name="upload_form.html",
        context=_context(
            request,
            title="Upload document",
            active_nav="spaces",
            principal=principal,
            breadcrumbs=(
                ("Knowledge spaces", "/admin/control/spaces"),
                (space.name, f"/admin/control/spaces/{space.id}/documents"),
                ("Upload document", None),
            ),
            space=space,
            form_error=None,
        ),
    )


@router.post(
    "/spaces/{space_id}/documents/upload", response_class=HTMLResponse, response_model=None
)
async def create_document_upload(
    request: Request,
    space_id: UUID,
    file: UploadFile = _FILE_FORM,
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    control: ControlPlaneApplication = _CONTROL_DEPENDENCY,
    upload_service: UploadService = _UPLOAD_SERVICE_DEPENDENCY,
) -> HTMLResponse:
    try:
        spaces = await control.list_spaces(principal)
    except AuthorizationError:
        return _forbidden(request, "Upload document", active_nav="spaces", principal=principal)
    except SQLAlchemyError:
        return _error(request, "Upload document", active_nav="spaces", principal=principal)
    space = next((item for item in spaces if item.id == space_id), None)
    if space is None:
        return templates.TemplateResponse(
            request=request,
            name="error.html",
            context=_context(
                request,
                title="Upload document",
                active_nav="spaces",
                principal=principal,
                state="empty",
                message="Knowledge space not found.",
                return_url="/admin/control/spaces",
                return_label="Return to knowledge spaces",
            ),
            status_code=404,
        )
    breadcrumbs = (
        ("Knowledge spaces", "/admin/control/spaces"),
        (space.name, f"/admin/control/spaces/{space.id}/documents"),
        ("Upload document", None),
    )
    try:
        await upload_service.accept(
            principal,
            control,
            space_id=space_id,
            source_id=None,
            idempotency_key=str(uuid4()),
            upload=file,
            filename=file.filename,
            content_type=file.content_type,
            content_length=file.size,
            trace_id=str(getattr(request.state, "request_id", "web-upload")),
        )
    except AuthorizationError:
        return _forbidden(request, "Upload document", active_nav="spaces", principal=principal)
    except UploadPolicyError as error:
        return templates.TemplateResponse(
            request=request,
            name="upload_form.html",
            context=_context(
                request,
                title="Upload document",
                active_nav="spaces",
                principal=principal,
                breadcrumbs=breadcrumbs,
                space=space,
                form_error=error.detail,
            ),
            status_code=error.status,
        )
    except UploadIdempotencyConflict:
        return templates.TemplateResponse(
            request=request,
            name="upload_form.html",
            context=_context(
                request,
                title="Upload document",
                active_nav="spaces",
                principal=principal,
                breadcrumbs=breadcrumbs,
                space=space,
                form_error="That upload is already being processed. Try again in a moment.",
            ),
            status_code=409,
        )
    except (BlobStorageError, OSError, SQLAlchemyError):
        return _error(request, "Upload document", active_nav="spaces", principal=principal)
    return templates.TemplateResponse(
        request=request,
        name="upload_accepted.html",
        context=_context(
            request,
            title="Upload accepted",
            active_nav="spaces",
            principal=principal,
            breadcrumbs=breadcrumbs,
            space=space,
            filename=file.filename or "The file",
        ),
        status_code=202,
    )


@router.get("/policies", response_class=HTMLResponse)
async def policies_page(
    request: Request,
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    service: ControlPlaneApplication = _CONTROL_DEPENDENCY,
) -> HTMLResponse:
    try:
        policies = await service.list_policies(principal)
    except AuthorizationError:
        return _forbidden(request, "Policies", active_nav="policies", principal=principal)
    except SQLAlchemyError:
        return _error(request, "Policies", active_nav="policies", principal=principal)
    return templates.TemplateResponse(
        request=request,
        name="policies.html",
        context=_context(
            request,
            title="Policies",
            active_nav="policies",
            principal=principal,
            policies=policies,
            empty=not policies,
        ),
    )


__all__ = ["router"]
