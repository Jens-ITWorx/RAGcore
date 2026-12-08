"""Versioned control-plane HTTP routes."""

from __future__ import annotations

from datetime import UTC, datetime
from hashlib import sha256
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Query, Request
from fastapi.responses import JSONResponse

from ragcore.api.v1.control.dependencies import (
    get_control_application,
    get_credential_service,
    get_principal,
)
from ragcore.api.v1.control.schemas import (
    ApplicationCreate,
    ApplicationPage,
    ApplicationResponse,
    CredentialIssued,
    CredentialIssueRequest,
    KnowledgeSpaceCreate,
    KnowledgeSpacePage,
    KnowledgeSpaceResponse,
    PolicyCreate,
    PolicyPage,
    PolicyResponse,
    PrincipalType,
    ProblemDetails,
    SpaceGrantCreate,
    SpaceGrantResponse,
)
from ragcore.application.control.api import ControlPlaneApplication
from ragcore.application.identity.credentials import ServiceAccountCredentialService
from ragcore.domain.authorization import AuthorizationError, Principal
from ragcore.domain.control import Application, Grant, KnowledgeSpace, Policy, Role, UserGrant
from ragcore.domain.identity import CredentialError

router = APIRouter(prefix="/v1", tags=["control"])
_PRINCIPAL_DEPENDENCY = Depends(get_principal)
_CONTROL_DEPENDENCY = Depends(get_control_application)
_CREDENTIAL_SERVICE_DEPENDENCY = Depends(get_credential_service)


def _trace_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", "control-request"))


def _problem(
    request: Request,
    *,
    status: int,
    code: str,
    title: str,
    detail: str,
    errors: list[dict[str, str]] | None = None,
) -> JSONResponse:
    body = ProblemDetails(
        type=f"https://ragcore.example.test/problems/{code.lower()}",
        title=title,
        status=status,
        code=code,
        detail=detail,
        trace_id=_trace_id(request),
        errors=errors or [],
    )
    return JSONResponse(
        status_code=status,
        media_type="application/problem+json",
        content=body.model_dump(mode="json"),
    )


def _page[T](
    items: tuple[T, ...], cursor: str | None, limit: int
) -> tuple[tuple[T, ...], str | None]:
    try:
        offset = int(cursor) if cursor is not None else 0
    except ValueError:
        raise ValueError("invalid cursor") from None
    if offset < 0:
        raise ValueError("invalid cursor")
    page = items[offset : offset + limit]
    next_cursor = str(offset + limit) if offset + limit < len(items) else None
    return page, next_cursor


def _application_response(entity: Application) -> ApplicationResponse:
    return ApplicationResponse(
        id=entity.id,
        workspace_id=entity.workspace_id,
        slug=entity.slug,
        display_name=entity.name,
        scopes=list(entity.scopes),
        default_space_ids=list(entity.default_knowledge_space_ids),
        status="active" if entity.active else "disabled",
        created_at=datetime.now(UTC),
    )


def _space_response(entity: KnowledgeSpace) -> KnowledgeSpaceResponse:
    return KnowledgeSpaceResponse(
        id=entity.id,
        workspace_id=entity.workspace_id,
        slug=entity.slug,
        display_name=entity.name,
        data_policy=entity.data_policy,
        retention_days=entity.retention_days,
        status="active" if entity.active else "disabled",
        created_at=datetime.now(UTC),
    )


def _policy_response(entity: Policy) -> PolicyResponse:
    return PolicyResponse(
        id=entity.id,
        workspace_id=entity.workspace_id,
        knowledge_space_id=entity.knowledge_space_id,
        operation=entity.operation,
        required_scopes=list(entity.required_scopes),
        active=entity.active,
        created_at=datetime.now(UTC),
    )


def _fingerprint(payload: object) -> str:
    return sha256(repr(payload).encode("utf-8")).hexdigest()


def _idempotency_replay(
    request: Request, principal: Principal, key: str, payload: object
) -> tuple[JSONResponse | None, str]:
    cache = getattr(request.app.state, "idempotency", {})
    existing = cache.get((principal.id, key))
    fingerprint = _fingerprint((request.method, request.url.path, payload))
    if existing is None:
        return None, fingerprint
    if existing[0] != fingerprint:
        return _problem(
            request,
            status=409,
            code="IDEMPOTENCY_KEY_REUSED",
            title="Idempotency key conflict",
            detail="The idempotency key was already used with a different request.",
        ), fingerprint
    return JSONResponse(status_code=200, content=existing[1]), fingerprint


def _remember(
    request: Request, principal: Principal, key: str, fingerprint: str, payload: object
) -> None:
    cache = getattr(request.app.state, "idempotency", None)
    if cache is not None:
        cache[(principal.id, key)] = (fingerprint, payload)


@router.get(
    "/applications",
    response_model=ApplicationPage,
    responses={401: {"model": ProblemDetails}, 403: {"model": ProblemDetails}},
)
async def list_applications(
    request: Request,
    cursor: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    service: ControlPlaneApplication = _CONTROL_DEPENDENCY,
) -> ApplicationPage | JSONResponse:
    try:
        entities = await service.list_applications(principal)
        page, next_cursor = _page(entities, cursor, limit)
    except AuthorizationError as error:
        return _problem(request, status=403, code=error.code, title="Forbidden", detail=str(error))
    except ValueError:
        return _problem(
            request,
            status=400,
            code="INVALID_CURSOR",
            title="Invalid cursor",
            detail="The cursor is invalid.",
        )
    return ApplicationPage(
        items=[_application_response(item) for item in page], next_cursor=next_cursor
    )


@router.post(
    "/applications",
    response_model=ApplicationResponse,
    status_code=201,
    responses={
        400: {"model": ProblemDetails},
        403: {"model": ProblemDetails},
        409: {"model": ProblemDetails},
    },
)
async def create_application(
    request: Request,
    body: ApplicationCreate,
    idempotency_key: Annotated[str, Header(alias="Idempotency-Key", min_length=16, max_length=128)],
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    service: ControlPlaneApplication = _CONTROL_DEPENDENCY,
) -> ApplicationResponse | JSONResponse:
    replay, fingerprint = _idempotency_replay(
        request, principal, idempotency_key, body.model_dump(mode="json")
    )
    if replay is not None:
        return replay
    try:
        entity = await service.create_application(
            principal,
            slug=body.slug,
            display_name=body.display_name,
            default_space_ids=frozenset(body.default_space_ids),
            scopes=frozenset(body.scopes),
        )
    except AuthorizationError as error:
        return _problem(request, status=403, code=error.code, title="Forbidden", detail=str(error))
    except LookupError:
        return _problem(
            request,
            status=404,
            code="WORKSPACE_NOT_FOUND",
            title="Workspace not found",
            detail="The workspace was not found.",
        )
    except ValueError as error:
        return _problem(
            request,
            status=400,
            code="INVALID_APPLICATION",
            title="Invalid application",
            detail=str(error),
        )
    response = _application_response(entity)
    _remember(request, principal, idempotency_key, fingerprint, response.model_dump(mode="json"))
    return response


@router.post(
    "/applications/{application_id}/credentials",
    response_model=CredentialIssued,
    status_code=201,
    responses={
        400: {"model": ProblemDetails},
        403: {"model": ProblemDetails},
        404: {"model": ProblemDetails},
        409: {"model": ProblemDetails},
    },
)
async def issue_application_credential(
    request: Request,
    application_id: UUID,
    body: CredentialIssueRequest,
    idempotency_key: Annotated[str, Header(alias="Idempotency-Key", min_length=16, max_length=128)],
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    service: ControlPlaneApplication = _CONTROL_DEPENDENCY,
    credential_service: ServiceAccountCredentialService = _CREDENTIAL_SERVICE_DEPENDENCY,
) -> CredentialIssued | JSONResponse:
    replay, fingerprint = _idempotency_replay(
        request, principal, idempotency_key, body.model_dump(mode="json")
    )
    if replay is not None:
        return replay
    try:
        service_account = await service.create_service_account(
            principal,
            application_id=application_id,
            name=body.name,
            scopes=frozenset(body.scopes),
        )
        issued = await credential_service.issue(
            service_account, scopes=body.scopes, expires_at=body.expires_at
        )
    except AuthorizationError as error:
        return _problem(request, status=403, code=error.code, title="Forbidden", detail=str(error))
    except LookupError:
        return _problem(
            request,
            status=404,
            code="RESOURCE_NOT_FOUND",
            title="Resource not found",
            detail="The requested resource was not found.",
        )
    except (CredentialError, ValueError) as error:
        return _problem(
            request,
            status=400,
            code="INVALID_CREDENTIAL",
            title="Invalid credential",
            detail=str(error),
        )
    response = CredentialIssued(
        id=issued.credential.id,
        token=issued.token,
        token_prefix=issued.credential.token_prefix,
        scopes=list(issued.credential.scopes),
        created_at=issued.credential.created_at,
        expires_at=issued.credential.expires_at,
    )
    _remember(request, principal, idempotency_key, fingerprint, response.model_dump(mode="json"))
    return response


@router.get("/knowledge-spaces", response_model=KnowledgeSpacePage)
async def list_knowledge_spaces(
    request: Request,
    cursor: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    service: ControlPlaneApplication = _CONTROL_DEPENDENCY,
) -> KnowledgeSpacePage | JSONResponse:
    try:
        entities = await service.list_spaces(principal)
        page, next_cursor = _page(entities, cursor, limit)
    except AuthorizationError as error:
        return _problem(request, status=403, code=error.code, title="Forbidden", detail=str(error))
    except ValueError:
        return _problem(
            request,
            status=400,
            code="INVALID_CURSOR",
            title="Invalid cursor",
            detail="The cursor is invalid.",
        )
    return KnowledgeSpacePage(
        items=[_space_response(item) for item in page], next_cursor=next_cursor
    )


@router.post("/knowledge-spaces", response_model=KnowledgeSpaceResponse, status_code=201)
async def create_knowledge_space(
    request: Request,
    body: KnowledgeSpaceCreate,
    idempotency_key: Annotated[str, Header(alias="Idempotency-Key", min_length=16, max_length=128)],
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    service: ControlPlaneApplication = _CONTROL_DEPENDENCY,
) -> KnowledgeSpaceResponse | JSONResponse:
    replay, fingerprint = _idempotency_replay(
        request, principal, idempotency_key, body.model_dump(mode="json")
    )
    if replay is not None:
        return replay
    try:
        entity = await service.create_space(
            principal,
            slug=body.slug,
            display_name=body.display_name,
            data_policy=body.data_policy,
            retention_days=body.retention_days,
        )
    except AuthorizationError as error:
        return _problem(request, status=403, code=error.code, title="Forbidden", detail=str(error))
    except (LookupError, ValueError) as error:
        return _problem(
            request,
            status=400,
            code="INVALID_KNOWLEDGE_SPACE",
            title="Invalid knowledge space",
            detail=str(error),
        )
    response = _space_response(entity)
    _remember(request, principal, idempotency_key, fingerprint, response.model_dump(mode="json"))
    return response


@router.post(
    "/knowledge-spaces/{space_id}/grants",
    response_model=SpaceGrantResponse,
    status_code=201,
)
async def create_space_grant(
    request: Request,
    space_id: UUID,
    body: SpaceGrantCreate,
    idempotency_key: Annotated[str, Header(alias="Idempotency-Key", min_length=16, max_length=128)],
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    service: ControlPlaneApplication = _CONTROL_DEPENDENCY,
) -> SpaceGrantResponse | JSONResponse:
    replay, fingerprint = _idempotency_replay(
        request, principal, idempotency_key, body.model_dump(mode="json")
    )
    if replay is not None:
        return replay
    if body.principal_type is PrincipalType.ROLE:
        return _problem(
            request,
            status=400,
            code="UNSUPPORTED_PRINCIPAL_TYPE",
            title="Unsupported principal type",
            detail="Role grants are not available in this control-plane release.",
        )
    role = (
        Role.SPACE_MANAGER
        if "manage_space" in body.permissions
        else Role.EDITOR
        if any(item in body.permissions for item in ("context", "answer", "manage_sources"))
        else Role.VIEWER
    )
    try:
        grant: Grant | UserGrant
        if body.principal_type is PrincipalType.APPLICATION:
            grant = await service.create_application_grant(
                principal, space_id=space_id, application_id=body.principal_id, role=role
            )
        else:
            grant = await service.create_user_grant(
                principal, space_id=space_id, user_id=body.principal_id, role=role
            )
    except AuthorizationError as error:
        return _problem(request, status=403, code=error.code, title="Forbidden", detail=str(error))
    except LookupError:
        return _problem(
            request,
            status=404,
            code="RESOURCE_NOT_FOUND",
            title="Resource not found",
            detail="The requested resource was not found.",
        )
    except ValueError as error:
        return _problem(
            request, status=400, code="INVALID_GRANT", title="Invalid grant", detail=str(error)
        )
    response = SpaceGrantResponse(
        id=grant.id,
        space_id=grant.knowledge_space_id,
        principal_type=body.principal_type,
        principal_id=body.principal_id,
        permissions=body.permissions,
        created_at=datetime.now(UTC),
    )
    _remember(request, principal, idempotency_key, fingerprint, response.model_dump(mode="json"))
    return response


@router.get("/policies", response_model=PolicyPage)
async def list_policies(
    request: Request,
    cursor: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    service: ControlPlaneApplication = _CONTROL_DEPENDENCY,
) -> PolicyPage | JSONResponse:
    try:
        entities = await service.list_policies(principal)
        page, next_cursor = _page(entities, cursor, limit)
    except AuthorizationError as error:
        return _problem(request, status=403, code=error.code, title="Forbidden", detail=str(error))
    except ValueError:
        return _problem(
            request,
            status=400,
            code="INVALID_CURSOR",
            title="Invalid cursor",
            detail="The cursor is invalid.",
        )
    return PolicyPage(items=[_policy_response(item) for item in page], next_cursor=next_cursor)


@router.post("/policies", response_model=PolicyResponse, status_code=201)
async def create_policy(
    request: Request,
    body: PolicyCreate,
    idempotency_key: Annotated[str, Header(alias="Idempotency-Key", min_length=16, max_length=128)],
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    service: ControlPlaneApplication = _CONTROL_DEPENDENCY,
) -> PolicyResponse | JSONResponse:
    replay, fingerprint = _idempotency_replay(
        request, principal, idempotency_key, body.model_dump(mode="json")
    )
    if replay is not None:
        return replay
    try:
        entity = await service.create_policy(
            principal,
            operation=body.operation,
            knowledge_space_id=body.knowledge_space_id,
            required_scopes=frozenset(body.required_scopes),
        )
    except AuthorizationError as error:
        return _problem(request, status=403, code=error.code, title="Forbidden", detail=str(error))
    except LookupError:
        return _problem(
            request,
            status=404,
            code="RESOURCE_NOT_FOUND",
            title="Resource not found",
            detail="The requested resource was not found.",
        )
    except ValueError as error:
        return _problem(
            request, status=400, code="INVALID_POLICY", title="Invalid policy", detail=str(error)
        )
    response = _policy_response(entity)
    _remember(request, principal, idempotency_key, fingerprint, response.model_dump(mode="json"))
    return response


__all__ = ["router"]
