"""Server-rendered Sources screens: the registry as a first-class Control
Plane concept (list, detail with configuration/documents/sync history, create,
edit, sync, pause/resume, delete).

Every read and mutation goes through ``SourceManagementService`` (workspace
scoping, ``SOURCE_MANAGE`` authorization, secret-free config validation,
``SOURCE_CHANGED`` audit events); this module only renders and maps errors.
Destructive actions are plain POST forms with a ``data-confirm`` prompt and
no hover-only affordances.

Only Folder and Git sources can be created here, and both name a path on the
server, so both need ``FILESYSTEM_SOURCE_MANAGE`` on top of ``SOURCE_MANAGE``.
The screens hide what a principal may not do -- but hiding is only courtesy:
the service authorizes every create and every edit independently, so posting
the form directly is refused just the same. ``can_manage`` still governs the
per-source lifecycle actions (sync, pause, resume, delete), which re-run an
already-approved configuration rather than choosing a new path.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, cast
from urllib.parse import urlencode
from uuid import UUID

from fastapi import APIRouter, Depends, Form, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.api.v1.control.dependencies import (
    ControlAPIProblem,
    get_control_session,
    get_principal,
)
from ragcore.application.audit import AuditEventService
from ragcore.application.authorization import AuthorizationService
from ragcore.application.documents import DocumentListFilter
from ragcore.application.jobs import JobService
from ragcore.application.sources import (
    SourceListFilter,
    SourceManagementService,
    SourceRegistryError,
    SourceStatus,
    SourceSyncOutcome,
)
from ragcore.application.sources.scheduler import due_at
from ragcore.config import get_settings
from ragcore.domain.authorization import AuthorizationError, Principal, ResourceNotFound
from ragcore.domain.control import Role
from ragcore.domain.sources import ConnectorKind, SourceSyncState
from ragcore.infrastructure.database.audit import SessionScopedAuditEventRepository
from ragcore.infrastructure.database.content import PostgresDocumentRepository
from ragcore.infrastructure.database.control import ControlPlaneRepository
from ragcore.infrastructure.database.jobs import PostgresJobRepository
from ragcore.infrastructure.database.sources import PostgresSourceRegistry
from ragcore.web.shell import shell_context

_TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATE_DIR))
router = APIRouter(prefix="/admin/sources", tags=["sources-admin"])

_CREATABLE_KINDS = (ConnectorKind.FOLDER, ConnectorKind.GIT)
_TRUST_LEVELS = ("trusted_internal", "trusted_external", "unverified", "user_uploaded", "internet")
# Every sync state gets a badge, including the ones that mean "not finished"
# and "finished badly". A state with no entry here would render as no badge at
# all, which an operator reads as "nothing to see" -- the precise lie that
# saying "completed" before the child ingestions reported used to tell.
_SYNC_BADGES: dict[SourceSyncState, tuple[str, str]] = {
    SourceSyncState.SCHEDULED: ("Sync queued", "info"),
    SourceSyncState.SCANNING: ("Syncing", "info"),
    SourceSyncState.APPLYING: ("Syncing", "info"),
    SourceSyncState.VALIDATING: ("Syncing", "info"),
    SourceSyncState.AWAITING_INGEST: ("Indexing", "info"),
    SourceSyncState.COMPLETED: ("Last sync ok", "ok"),
    SourceSyncState.COMPLETED_WITH_FAILURES: ("Last sync incomplete", "warn"),
    SourceSyncState.FAILED: ("Last sync failed", "error"),
}
_RUN_BADGES: dict[SourceSyncOutcome, tuple[str, str]] = {
    SourceSyncOutcome.RUNNING: ("Syncing", "info"),
    SourceSyncOutcome.AWAITING_INGEST: ("Indexing child jobs", "info"),
    SourceSyncOutcome.COMPLETED: ("Completed", "ok"),
    SourceSyncOutcome.COMPLETED_WITH_FAILURES: ("Completed with failures", "warn"),
    SourceSyncOutcome.FAILED: ("Failed", "error"),
}
_KIND_LABELS = {
    ConnectorKind.UPLOAD: "Upload",
    ConnectorKind.FOLDER: "Folder",
    ConnectorKind.GIT: "Git repository",
    ConnectorKind.WEBSITE: "Website",
}
_NOTICES = {
    "created": "Source created.",
    "updated": "Source updated.",
    "sync_requested": "Sync requested — the worker will pick it up shortly.",
    "paused": "Source paused. It will not sync until resumed.",
    "resumed": "Source resumed.",
    "deleted": "Source deleted; its documents were retired.",
}


async def get_source_management(
    request: Request,
    session: Annotated[AsyncSession, Depends(get_control_session)],
) -> SourceManagementService:
    factory = getattr(request.app.state, "session_factory", None)
    if not isinstance(factory, async_sessionmaker):
        raise ControlAPIProblem(
            503, "SOURCES_UNAVAILABLE", "Sources unavailable", "The source registry is unavailable."
        )
    typed_factory = cast(async_sessionmaker[AsyncSession], factory)
    return SourceManagementService(
        registry=PostgresSourceRegistry(typed_factory),
        authorization=AuthorizationService(),
        control=ControlPlaneRepository(session),
        documents=PostgresDocumentRepository(typed_factory),
        jobs=JobService(PostgresJobRepository(typed_factory)),
        audit=AuditEventService(SessionScopedAuditEventRepository(typed_factory)),
        allowed_roots=get_settings().source_roots,
    )


_PRINCIPAL = Depends(get_principal)
_SERVICE = Depends(get_source_management)


def _context(
    request: Request,
    *,
    title: str,
    principal: Principal,
    breadcrumbs: tuple[tuple[str, str | None], ...] = (),
    **values: object,
) -> dict[str, object]:
    return {
        "request": request,
        "title": title,
        **shell_context(request, principal, active_nav="sources", breadcrumbs=breadcrumbs),
        "kind_labels": {kind.value: label for kind, label in _KIND_LABELS.items()},
        "sync_badges": {state.value: badge for state, badge in _SYNC_BADGES.items()},
        "run_badges": {outcome.value: badge for outcome, badge in _RUN_BADGES.items()},
        **values,
    }


def _error_page(
    request: Request,
    principal: Principal,
    *,
    state: str,
    message: str,
    status_code: int,
    title: str = "Sources",
) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="error.html",
        context=_context(
            request,
            title=title,
            principal=principal,
            state=state,
            message=message,
            return_url="/admin/sources",
            return_label="Return to sources",
        ),
        status_code=status_code,
    )


def _forbidden(request: Request, principal: Principal) -> HTMLResponse:
    return _error_page(
        request,
        principal,
        state="forbidden",
        message="You are not authorized to manage sources in this workspace.",
        status_code=403,
    )


def _not_found(request: Request, principal: Principal) -> HTMLResponse:
    return _error_page(
        request, principal, state="empty", message="Source not found.", status_code=404
    )


def _unavailable(request: Request, principal: Principal) -> HTMLResponse:
    return _error_page(
        request,
        principal,
        state="error",
        message="The source registry could not be loaded. Try again later.",
        status_code=503,
    )



_MIN_SYNC_INTERVAL_MINUTES = 5
_MAX_SYNC_INTERVAL_MINUTES = 30 * 24 * 60


def _parse_sync_interval(raw: str) -> int | None:
    """Minutes on the form, seconds in the model, blank means manual.

    Blank has to keep meaning "only when I ask": that is what every source did
    before there was a scheduler, and an empty field must never be read as a
    request to start reading someone's filesystem on a timer.
    """

    text = raw.strip()
    if not text:
        return None
    try:
        minutes = int(text)
    except ValueError as error:
        raise SourceRegistryError("sync interval must be a whole number of minutes") from error
    seconds = minutes * 60
    # SourceRecord enforces this too. Here it is enforced in the unit the
    # operator actually typed, so the form can say "at least 5 minutes"
    # instead of quoting a bound in seconds they never entered.
    if not _MIN_SYNC_INTERVAL_MINUTES <= minutes <= _MAX_SYNC_INTERVAL_MINUTES:
        raise SourceRegistryError(
            f"sync interval must be between {_MIN_SYNC_INTERVAL_MINUTES} minutes "
            f"and {_MAX_SYNC_INTERVAL_MINUTES // (24 * 60)} days"
        )
    return seconds


def _trace_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", "") or "")


@router.get("", response_class=HTMLResponse)
async def sources_page(
    request: Request,
    principal: Principal = _PRINCIPAL,
    service: SourceManagementService = _SERVICE,
    q: Annotated[str | None, Query(max_length=200)] = None,
    kind: Annotated[str | None, Query(max_length=16)] = None,
    status: Annotated[str | None, Query(max_length=16)] = None,
    space_id: Annotated[UUID | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    notice: Annotated[str | None, Query(max_length=32)] = None,
) -> HTMLResponse:
    try:
        selected_kind = ConnectorKind(kind) if kind else None
    except ValueError:
        selected_kind = None
    try:
        selected_status = SourceStatus(status) if status else None
    except ValueError:
        selected_status = None
    filters = SourceListFilter(
        space_id=space_id,
        kind=selected_kind,
        status=selected_status,
        search=q or None,
        limit=limit,
        offset=offset,
    )
    try:
        page, counts, spaces = await service.list_sources(principal, filters)
    except AuthorizationError:
        return _forbidden(request, principal)
    except SQLAlchemyError:
        return _unavailable(request, principal)
    query = urlencode(
        [
            (key, value)
            for key, value in (
                ("q", q or ""),
                ("kind", selected_kind.value if selected_kind else ""),
                ("status", selected_status.value if selected_status else ""),
                ("space_id", str(space_id) if space_id else ""),
            )
            if value
        ]
    )
    return templates.TemplateResponse(
        request=request,
        name="sources/list.html",
        context=_context(
            request,
            title="Sources",
            principal=principal,
            page=page,
            counts=counts,
            spaces=spaces,
            filters={
                "q": q or "",
                "kind": selected_kind.value if selected_kind else "",
                "status": selected_status.value if selected_status else "",
                "space_id": str(space_id) if space_id else "",
            },
            ignored_filters=[
                label
                for label, raw, parsed in (
                    ("type", kind, selected_kind),
                    ("status", status, selected_status),
                )
                if raw and parsed is None
            ],
            query=query,
            kinds=[(kind_.value, _KIND_LABELS[kind_]) for kind_ in ConnectorKind],
            statuses=[(item.value, item.value.title()) for item in SourceStatus],
            can_manage=service.can_manage(principal),
            can_manage_filesystem=service.can_manage_filesystem_sources(principal),
            notice=_NOTICES.get(notice or ""),
        ),
    )


@router.get("/new", response_class=HTMLResponse)
async def new_source_form(
    request: Request,
    principal: Principal = _PRINCIPAL,
    service: SourceManagementService = _SERVICE,
) -> HTMLResponse:
    # Every kind offered by this form reads the server's filesystem, so the
    # form itself is behind the filesystem permission.
    if not service.can_manage(principal) or not service.can_manage_filesystem_sources(principal):
        return _forbidden(request, principal)
    try:
        _, _, spaces = await service.list_sources(principal, SourceListFilter(limit=1))
    except AuthorizationError:
        return _forbidden(request, principal)
    except SQLAlchemyError:
        return _unavailable(request, principal)
    return _render_form(request, principal, spaces=spaces, values={}, form_error=None)


def _render_form(
    request: Request,
    principal: Principal,
    *,
    spaces: dict[UUID, str],
    values: dict[str, str],
    form_error: str | None,
    source_id: UUID | None = None,
    status_code: int = 200,
) -> HTMLResponse:
    title = "Edit source" if source_id else "Add source"
    crumbs: tuple[tuple[str, str | None], ...] = (("Sources", "/admin/sources"), (title, None))
    return templates.TemplateResponse(
        request=request,
        name="sources/form.html",
        context=_context(
            request,
            title=title,
            principal=principal,
            breadcrumbs=crumbs,
            spaces=sorted(spaces.items(), key=lambda item: item[1].lower()),
            values=values,
            form_error=form_error,
            source_id=source_id,
            kinds=[(kind.value, _KIND_LABELS[kind]) for kind in _CREATABLE_KINDS],
            trust_levels=_TRUST_LEVELS,
        ),
        status_code=status_code,
    )


@router.post("", response_class=HTMLResponse, response_model=None)
async def create_source(
    request: Request,
    principal: Principal = _PRINCIPAL,
    service: SourceManagementService = _SERVICE,
    name: Annotated[str, Form(min_length=1, max_length=120)] = "",
    kind: Annotated[str, Form(max_length=16)] = "folder",
    space_id: Annotated[UUID | None, Form()] = None,
    root: Annotated[str, Form(max_length=1024)] = "",
    repository: Annotated[str, Form(max_length=2048)] = "",
    ref: Annotated[str, Form(max_length=256)] = "",
    checkout_root: Annotated[str, Form(max_length=1024)] = "",
    include: Annotated[str, Form(max_length=4096)] = "",
    exclude: Annotated[str, Form(max_length=4096)] = "",
    trust_level: Annotated[str, Form(max_length=32)] = "trusted_internal",
    sync_interval_minutes: Annotated[str, Form(max_length=16)] = "",
) -> HTMLResponse | RedirectResponse:
    values = {
        "name": name,
        "kind": kind,
        "space_id": str(space_id) if space_id else "",
        "sync_interval_minutes": sync_interval_minutes,
        "root": root,
        "repository": repository,
        "ref": ref,
        "checkout_root": checkout_root,
        "include": include,
        "exclude": exclude,
        "trust_level": trust_level,
    }
    try:
        _, _, spaces = await service.list_sources(principal, SourceListFilter(limit=1))
    except AuthorizationError:
        return _forbidden(request, principal)
    except SQLAlchemyError:
        return _unavailable(request, principal)
    try:
        connector_kind = ConnectorKind(kind)
        if connector_kind not in _CREATABLE_KINDS:
            raise SourceRegistryError("this source kind cannot be created here")
        if space_id is None:
            raise SourceRegistryError("choose the knowledge space this source feeds")
        created = await service.create_source(
            principal,
            name=name,
            kind=connector_kind,
            space_id=space_id,
            config_values=values,
            trace_id=_trace_id(request),
            sync_interval_seconds=_parse_sync_interval(sync_interval_minutes),
        )
    except AuthorizationError:
        return _forbidden(request, principal)
    except (SourceRegistryError, ValueError) as error:
        return _render_form(
            request, principal, spaces=spaces, values=values, form_error=str(error), status_code=400
        )
    except SQLAlchemyError:
        return _unavailable(request, principal)
    return RedirectResponse(f"/admin/sources/{created.id}?notice=created", status_code=303)


@router.get("/{source_id}", response_class=HTMLResponse)
async def source_detail(
    request: Request,
    source_id: UUID,
    principal: Principal = _PRINCIPAL,
    service: SourceManagementService = _SERVICE,
    notice: Annotated[str | None, Query(max_length=32)] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 25,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> HTMLResponse:
    try:
        overview = await service.get_source(principal, source_id)
        runs = await service.sync_history(principal, source_id, limit=20)
        documents = await service.documents_of(
            principal, source_id, DocumentListFilter(limit=limit, offset=offset)
        )
    except ResourceNotFound:
        return _not_found(request, principal)
    except AuthorizationError:
        return _forbidden(request, principal)
    except SQLAlchemyError:
        return _unavailable(request, principal)
    source = overview.source
    reachable_job_ids: set[UUID] = set()
    repository = getattr(request.app.state, "job_repository", None)
    if repository is not None and principal.roles.intersection(
        {Role.PLATFORM_ADMIN, Role.WORKSPACE_ADMIN}
    ):
        for entry in overview.failed_items:
            if entry.last_failure_job_id is None:
                continue
            try:
                job = await repository.get_owned(
                    entry.last_failure_job_id,
                    workspace_id=principal.workspace_id,
                )
            except SQLAlchemyError:
                job = None
            if job is not None and job.workspace_id == principal.workspace_id:
                reachable_job_ids.add(entry.last_failure_job_id)
    return templates.TemplateResponse(
        request=request,
        name="sources/detail.html",
        context=_context(
            request,
            title=source.name,
            principal=principal,
            breadcrumbs=(("Sources", "/admin/sources"), (source.name, None)),
            source=source,
            next_sync_due=due_at(source),
            overview=overview,
            runs=runs,
            documents=documents,
            reachable_job_ids=reachable_job_ids,
            can_manage=service.can_manage(principal),
            can_manage_filesystem=service.can_manage_filesystem_sources(principal),
            notice=_NOTICES.get(notice or ""),
            config_rows=_config_rows(source.config),
        ),
    )


def _joined(value: object) -> str:
    if isinstance(value, list | tuple):
        return ", ".join(str(item) for item in value)
    return ""


def _config_rows(config: object) -> list[tuple[str, str]]:
    if not isinstance(config, dict):
        return []
    rows: list[tuple[str, str]] = []
    for key in sorted(config):
        value = config[key]
        if isinstance(value, list | tuple):
            rendered = ", ".join(str(item) for item in value) or "—"
        elif isinstance(value, bool):
            rendered = "yes" if value else "no"
        else:
            rendered = str(value)
        rows.append((key.replace("_", " "), rendered))
    return rows


@router.get("/{source_id}/edit", response_class=HTMLResponse)
async def edit_source_form(
    request: Request,
    source_id: UUID,
    principal: Principal = _PRINCIPAL,
    service: SourceManagementService = _SERVICE,
) -> HTMLResponse:
    if not service.can_manage(principal):
        return _forbidden(request, principal)
    try:
        overview = await service.get_source(principal, source_id)
        _, _, spaces = await service.list_sources(principal, SourceListFilter(limit=1))
    except ResourceNotFound:
        return _not_found(request, principal)
    except AuthorizationError:
        return _forbidden(request, principal)
    except SQLAlchemyError:
        return _unavailable(request, principal)
    source = overview.source
    # Editing a Folder or Git source is how an existing, already-approved
    # source gets repointed at a different directory -- the same capability as
    # creating one, so it is behind the same permission.
    if source.kind.reads_server_filesystem and not service.can_manage_filesystem_sources(
        principal
    ):
        return _forbidden(request, principal)
    config = dict(source.config)
    values = {
        "name": source.name,
        "kind": source.kind.value,
        "space_id": str(source.space_id),
        "root": str(config.get("root", "")),
        "repository": str(config.get("repository", "")),
        "ref": str(config.get("ref", "")),
        "checkout_root": str(config.get("checkout_root", "")),
        "include": _joined(config.get("include")),
        "exclude": _joined(config.get("exclude")),
        "trust_level": str(config.get("trust_level", "trusted_internal")),
    }
    return _render_form(
        request, principal, spaces=spaces, values=values, form_error=None, source_id=source_id
    )


@router.post("/{source_id}/edit", response_class=HTMLResponse, response_model=None)
async def update_source(
    request: Request,
    source_id: UUID,
    principal: Principal = _PRINCIPAL,
    service: SourceManagementService = _SERVICE,
    name: Annotated[str, Form(min_length=1, max_length=120)] = "",
    root: Annotated[str, Form(max_length=1024)] = "",
    repository: Annotated[str, Form(max_length=2048)] = "",
    ref: Annotated[str, Form(max_length=256)] = "",
    checkout_root: Annotated[str, Form(max_length=1024)] = "",
    include: Annotated[str, Form(max_length=4096)] = "",
    exclude: Annotated[str, Form(max_length=4096)] = "",
    trust_level: Annotated[str, Form(max_length=32)] = "trusted_internal",
    sync_interval_minutes: Annotated[str, Form(max_length=16)] = "",
) -> HTMLResponse | RedirectResponse:
    values = {
        "name": name,
        "sync_interval_minutes": sync_interval_minutes,
        "root": root,
        "repository": repository,
        "ref": ref,
        "checkout_root": checkout_root,
        "include": include,
        "exclude": exclude,
        "trust_level": trust_level,
    }
    try:
        overview = await service.get_source(principal, source_id)
        _, _, spaces = await service.list_sources(principal, SourceListFilter(limit=1))
        values["kind"] = overview.source.kind.value
        values["space_id"] = str(overview.source.space_id)
        await service.update_source(
            principal,
            source_id,
            name=name,
            config_values=values,
            trace_id=_trace_id(request),
            sync_interval_seconds=_parse_sync_interval(sync_interval_minutes),
        )
    except ResourceNotFound:
        return _not_found(request, principal)
    except AuthorizationError:
        return _forbidden(request, principal)
    except (SourceRegistryError, ValueError) as error:
        return _render_form(
            request,
            principal,
            spaces=spaces,
            values=values,
            form_error=str(error),
            source_id=source_id,
            status_code=400,
        )
    except SQLAlchemyError:
        return _unavailable(request, principal)
    return RedirectResponse(f"/admin/sources/{source_id}?notice=updated", status_code=303)


async def _action(
    request: Request,
    principal: Principal,
    service: SourceManagementService,
    source_id: UUID,
    action: str,
) -> HTMLResponse | RedirectResponse:
    trace_id = _trace_id(request)
    try:
        if action == "sync":
            await service.request_sync(principal, source_id, trace_id=trace_id)
            notice = "sync_requested"
        elif action == "pause":
            await service.set_status(principal, source_id, SourceStatus.PAUSED, trace_id=trace_id)
            notice = "paused"
        elif action == "resume":
            await service.set_status(principal, source_id, SourceStatus.ACTIVE, trace_id=trace_id)
            notice = "resumed"
        elif action == "delete":
            await service.set_status(principal, source_id, SourceStatus.DELETED, trace_id=trace_id)
            return RedirectResponse("/admin/sources?notice=deleted", status_code=303)
        else:
            return _not_found(request, principal)
    except ResourceNotFound:
        return _not_found(request, principal)
    except AuthorizationError:
        return _forbidden(request, principal)
    except SourceRegistryError as error:
        return _error_page(request, principal, state="error", message=str(error), status_code=409)
    except SQLAlchemyError:
        return _unavailable(request, principal)
    return RedirectResponse(f"/admin/sources/{source_id}?notice={notice}", status_code=303)


@router.post("/{source_id}/sync", response_class=HTMLResponse, response_model=None)
async def sync_source(
    request: Request,
    source_id: UUID,
    principal: Principal = _PRINCIPAL,
    service: SourceManagementService = _SERVICE,
) -> HTMLResponse | RedirectResponse:
    return await _action(request, principal, service, source_id, "sync")


@router.post("/{source_id}/pause", response_class=HTMLResponse, response_model=None)
async def pause_source(
    request: Request,
    source_id: UUID,
    principal: Principal = _PRINCIPAL,
    service: SourceManagementService = _SERVICE,
) -> HTMLResponse | RedirectResponse:
    return await _action(request, principal, service, source_id, "pause")


@router.post("/{source_id}/resume", response_class=HTMLResponse, response_model=None)
async def resume_source(
    request: Request,
    source_id: UUID,
    principal: Principal = _PRINCIPAL,
    service: SourceManagementService = _SERVICE,
) -> HTMLResponse | RedirectResponse:
    return await _action(request, principal, service, source_id, "resume")


@router.post("/{source_id}/delete", response_class=HTMLResponse, response_model=None)
async def delete_source(
    request: Request,
    source_id: UUID,
    principal: Principal = _PRINCIPAL,
    service: SourceManagementService = _SERVICE,
) -> HTMLResponse | RedirectResponse:
    return await _action(request, principal, service, source_id, "delete")


__all__ = ["get_source_management", "router"]
