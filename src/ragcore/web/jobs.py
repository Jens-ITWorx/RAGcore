"""Server-rendered ingestion-jobs screens: real queue state, never fabricated,
and never state from another tenant.

Jobs are cross-*space* infrastructure but never cross-*workspace*: the queue
has no per-space scoping, so the screens are limited to the administrative and
audit roles that already see cross-space operational state elsewhere in the
Control Plane -- but every one of those roles except Platform Admin is bound
to a single workspace, and the queue must respect that.

Scope is decided once, in :func:`_scope_of`, and then handed to the repository
as a query predicate. It is deliberately not a filter applied to rows that
have already been fetched: a listing that reads every tenant's jobs and hides
some in the template still put them in this process, in its logs and in its
timing. The same predicate governs the listing, the status counters, the
source-name enrichment, the detail page and the retry mutation, so there is
one answer to "whose jobs are these?" rather than five.

Legacy jobs (``workspace_id IS NULL`` -- enqueued before ownership was a
column, and not backfillable from trustworthy data) fail closed: they are
invisible and immutable for every workspace-scoped principal, and only a
platform administrator can see or retry them. There is deliberately no
``payload.get("workspace_id") or principal.workspace_id`` fallback anywhere;
that pattern hands an unowned job to whoever happens to be looking.

The operator's own filters go the same way. Status and operation are compiled
into the same statement as the scope, and the screen shows one ``LIMIT``/
``OFFSET`` page of what matched. Filtering a fetched page in Python -- which
is what this screen used to do on top of a fixed ``LIMIT 100`` -- answers a
different question than the one asked: a workspace with more than a page of
traffic got "no jobs match" for a failed job that was simply older than the
hundredth most recently touched one.

The five counters above the table stay scope-wide summaries, deliberately
unaffected by the filter: they are the queue's state, and the table below is
the current query into it. The screen says which is which.

Payloads are never rendered wholesale -- only the operational fields
(operation, what it concerns, status, attempts, timing, sanitized error code
and the content-free failure code the worker recorded).

Retry is a real backend capability (``PostgresJobRepository.requeue``) and is
offered only for jobs that are terminal *and* whose last failure was
retryable; it is audited as an ``ADMIN_ACTION``, and a refused cross-tenant
attempt is audited as a ``SECURITY_FAILURE``.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, cast
from urllib.parse import urlencode
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.api.v1.control.dependencies import get_principal
from ragcore.application.audit import AuditEventService
from ragcore.application.authorization import AuthorizationService
from ragcore.application.documents import DocumentRepository
from ragcore.application.indexes.rebuild_job import INDEX_REBUILD_OPERATION
from ragcore.application.jobs.models import Job, JobAttempt, JobListFilter, JobStatus
from ragcore.domain.audit import AuditEventType
from ragcore.domain.authorization import Permission, Principal
from ragcore.domain.control import Role
from ragcore.infrastructure.database.audit import SessionScopedAuditEventRepository
from ragcore.infrastructure.database.content import PostgresDocumentRepository
from ragcore.infrastructure.database.sources import PostgresSourceRegistry
from ragcore.web.shell import shell_context

_TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATE_DIR))
router = APIRouter(prefix="/admin", tags=["jobs"])
_PRINCIPAL_DEPENDENCY = Depends(get_principal)

_ALLOWED_ROLES = frozenset({Role.PLATFORM_ADMIN, Role.WORKSPACE_ADMIN, Role.AUDITOR})
_RETRY_ROLES = frozenset({Role.PLATFORM_ADMIN, Role.WORKSPACE_ADMIN})
# Jobs a platform administrator starts for the whole platform. The queue has
# no global scope, so they are owned by that administrator's workspace; but
# starting one again is the same platform-only decision as starting it, not
# something that workspace's own admins may do.
_PLATFORM_OPERATIONS = frozenset({INDEX_REBUILD_OPERATION})
_PAGE_SIZE = 50


def _scope_of(principal: Principal) -> UUID | None:
    """The job scope this principal may query.

    ``None`` means the platform-global scope, and only a platform
    administrator ever receives it. Every other principal -- Workspace Admin,
    Auditor, anyone added later -- gets their own workspace id, which the
    repository turns into ``workspace_id = :id``. That predicate excludes
    legacy unowned jobs by construction, because SQL equality never matches
    NULL.
    """

    if Role.PLATFORM_ADMIN in principal.roles:
        return None
    return principal.workspace_id


def _scope_label(principal: Principal) -> str:
    """What the screen says it is showing. Never a hidden scope: an operator
    who cannot tell whether a count covers one tenant or all of them cannot
    act on it."""

    return "All workspaces" if _scope_of(principal) is None else "This workspace"


async def _record_denial(
    request: Request, principal: Principal, *, job_id: UUID, action: str
) -> None:
    """Audit a refused job access or mutation attempt.

    The reason is ``not_owned_or_absent`` on purpose. Distinguishing "belongs
    to another tenant" from "does not exist" would need the unscoped read this
    whole change exists to remove, and the route deliberately answers both the
    same way; the audit trail says exactly as much as the route knows.

    Only identifiers and the outcome are recorded. The point of the refusal is
    that this principal learns nothing about the job, and an audit record that
    quoted its payload would leak precisely what the denial withheld.
    """

    factory = getattr(request.app.state, "session_factory", None)
    if not isinstance(factory, async_sessionmaker):
        return
    with contextlib.suppress(SQLAlchemyError):
        await AuditEventService(
            SessionScopedAuditEventRepository(cast(async_sessionmaker[AsyncSession], factory))
        ).record(
            workspace_id=principal.workspace_id,
            event_type=AuditEventType.SECURITY_FAILURE,
            trace_id=str(getattr(request.state, "request_id", "") or job_id),
            actor_id=principal.id,
            resource_type="job",
            resource_id=job_id,
            details={"action": action, "outcome": "denied", "reason": "not_owned_or_absent"},
        )


STATUS_LABELS: dict[JobStatus, str] = {
    JobStatus.READY: "Queued",
    JobStatus.LEASED: "Running",
    JobStatus.SUCCEEDED: "Succeeded",
    JobStatus.RETRY_WAIT: "Retrying",
    JobStatus.TERMINAL: "Failed",
}
OPERATION_LABELS: dict[str, str] = {
    "ingest_upload": "Ingest document",
    "sync_source": "Sync source",
}
_RETRYABLE_ERROR_CODES = frozenset({"retryable_error", "max_attempts_exceeded"})


@dataclass(frozen=True, slots=True)
class JobRow:
    job: Job
    status_label: str
    operation_label: str
    subject: str
    source_name: str | None
    source_id: UUID | None
    source_linkable: bool
    document_id: UUID | None
    queued_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    duration_seconds: float | None
    failure_code: str | None
    retryable: bool

    @property
    def age(self) -> str:
        return _age(self.queued_at, datetime.now(UTC))


def _age(reference: datetime, now: datetime) -> str:
    seconds = max(0, int((now - reference).total_seconds()))
    if seconds < 60:
        return f"{seconds}s ago"
    if seconds < 3600:
        return f"{seconds // 60}m ago"
    if seconds < 86400:
        return f"{seconds // 3600}h ago"
    return f"{seconds // 86400}d ago"


def _subject(job: Job) -> str:
    payload = job.payload
    if job.operation == "ingest_upload":
        return str(payload.get("original_name") or payload.get("external_id") or job.target_key)
    if job.operation == "sync_source":
        return "Source reconciliation"
    return job.target_key


def _source_id(job: Job) -> UUID | None:
    raw = job.payload.get("source_id")
    if not raw:
        return None
    try:
        return UUID(str(raw))
    except ValueError:
        return None


def _failure_code(job: Job) -> str | None:
    code = job.last_error_details.get("failure_code") if job.last_error_details else None
    return str(code) if code else None


def _may_retry(principal: Principal, job: Job) -> bool:
    if not principal.roles.intersection(_RETRY_ROLES):
        return False
    return job.operation not in _PLATFORM_OPERATIONS or Role.PLATFORM_ADMIN in principal.roles


def _retryable(job: Job) -> bool:
    return job.status is JobStatus.TERMINAL and (job.last_error_code in _RETRYABLE_ERROR_CODES)


def _row(
    job: Job,
    attempts: tuple[JobAttempt, ...],
    sources: dict[UUID, str],
    *,
    principal: Principal,
    document_id: UUID | None = None,
) -> JobRow:
    started = attempts[0].leased_at if attempts else None
    finished = next(
        (attempt.finished_at for attempt in reversed(attempts) if attempt.finished_at), None
    )
    duration = (finished - started).total_seconds() if started and finished else None
    source_id = _source_id(job)
    source_linkable = bool(
        source_id is not None
        and source_id in sources
        and job.workspace_id is not None
        and AuthorizationService().can(
            principal,
            Permission.SPACE_READ,
            resource_workspace_id=job.workspace_id,
        )
    )
    return JobRow(
        job=job,
        status_label=STATUS_LABELS.get(job.status, job.status.value),
        operation_label=OPERATION_LABELS.get(job.operation, job.operation),
        subject=_subject(job),
        source_name=sources.get(source_id) if source_id else None,
        source_id=source_id,
        source_linkable=source_linkable,
        document_id=document_id,
        queued_at=job.available_at,
        started_at=started,
        finished_at=finished,
        duration_seconds=duration,
        failure_code=_failure_code(job),
        retryable=_retryable(job),
    )


def _context(
    request: Request,
    principal: Principal,
    *,
    title: str,
    breadcrumbs: tuple[tuple[str, str | None], ...] = (),
    extra: Mapping[str, object] | None = None,
    **values: object,
) -> dict[str, object]:
    return {
        "request": request,
        "title": title,
        **shell_context(request, principal, active_nav="jobs", breadcrumbs=breadcrumbs),
        **(extra or {}),
        **values,
    }


def _forbidden(
    request: Request, principal: Principal, title: str = "Ingestion Jobs"
) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="error.html",
        context=_context(
            request,
            principal,
            title=title,
            state="forbidden",
            message="You are not authorized to view ingestion jobs.",
            return_url="/admin/dashboard",
            return_label="Return to dashboard",
        ),
        status_code=403,
    )


async def _source_names(
    request: Request, jobs: list[Job], *, workspace_id: UUID | None
) -> dict[UUID, str]:
    """Resolve source ids to names *within the caller's scope*.

    Defence in depth: the jobs are already scoped, so in a healthy database
    every source id here belongs to the caller anyway. But the ids come out of
    a JSON payload, which nothing constrains -- a legacy or corrupted payload
    can name a source from another tenant, and resolving it unscoped would
    print that tenant's source name on this page. An id that the scope does
    not own simply resolves to no name, and the row shows the id it always
    would have shown.
    """

    factory = getattr(request.app.state, "session_factory", None)
    source_ids = tuple({_source_id(job) for job in jobs if _source_id(job) is not None})
    if not isinstance(factory, async_sessionmaker) or not source_ids:
        return {}
    try:
        registry = PostgresSourceRegistry(cast(async_sessionmaker[AsyncSession], factory))
        records = await registry.get_sources(
            tuple(item for item in source_ids if item), workspace_id=workspace_id
        )
    except SQLAlchemyError:
        return {}
    return {source_id: record.name for source_id, record in records.items()}


async def _linked_document_id(
    request: Request, principal: Principal, job: Job
) -> UUID | None:
    """Resolve one ingest job to the document it actually produced.

    The lookup uses the same persisted identity tuple as the ingest handler and
    always includes the job's authoritative workspace column. A malformed or
    foreign repository result is treated as no link, never as a reason to show
    another tenant's document.
    """

    if (
        job.operation != "ingest_upload"
        or job.workspace_id is None
        or not AuthorizationService().can(
            principal,
            Permission.DOCUMENT_READ,
            resource_workspace_id=job.workspace_id,
        )
    ):
        return None
    external_id = job.payload.get("external_id") or job.payload.get("original_name")
    if not external_id:
        return None
    source_id = _source_id(job)
    source_key = str(source_id) if source_id is not None else job.target_key
    repository = getattr(request.app.state, "document_repository", None)
    if repository is None:
        factory = getattr(request.app.state, "session_factory", None)
        if not isinstance(factory, async_sessionmaker):
            return None
        repository = PostgresDocumentRepository(
            cast(async_sessionmaker[AsyncSession], factory)
        )
    try:
        document = await cast(DocumentRepository, repository).get_document_by_source(
            job.workspace_id, source_key, str(external_id)
        )
    except SQLAlchemyError:
        return None
    if document is None or document.workspace_id != job.workspace_id:
        return None
    return document.id


def _selected_status(value: str | None) -> JobStatus | None:
    """The requested status, or nothing at all.

    An unrecognised value is dropped rather than passed on: it cannot match
    any row, and a predicate that matches nothing renders as "no jobs match",
    which is a lie about the queue rather than about the request.
    """

    try:
        return JobStatus(value) if value else None
    except ValueError:
        return None


def _selected_operation(value: str | None) -> str | None:
    """The requested operation, restricted to the ones this runtime runs."""

    return value if value in OPERATION_LABELS else None


@router.get("/jobs", response_class=HTMLResponse)
async def jobs_page(
    request: Request,
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    status: Annotated[str | None, Query(max_length=16)] = None,
    operation: Annotated[str | None, Query(max_length=64)] = None,
    notice: Annotated[str | None, Query(max_length=32)] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = _PAGE_SIZE,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> HTMLResponse:
    if not principal.roles.intersection(_ALLOWED_ROLES):
        return _forbidden(request, principal)
    scope = _scope_of(principal)
    selected_status = _selected_status(status)
    selected_operation = _selected_operation(operation)
    # The filter travels into the query, so the screen must echo back what it
    # actually applied -- an ignored value left in the form would claim a
    # filter the results were never narrowed by.
    filters = JobListFilter(
        status=selected_status,
        operation=selected_operation,
        limit=limit,
        offset=offset,
    )
    query = urlencode(
        [
            (key, value)
            for key, value in (
                ("status", selected_status.value if selected_status else ""),
                ("operation", selected_operation or ""),
            )
            if value
        ]
    )
    # A value the query could not use is said out loud rather than quietly
    # dropped: "no filter" and "a filter I ignored" produce very different row
    # sets, and an operator who thinks they filtered by something is reading
    # the wrong list.
    ignored = [
        name
        for name, raw, parsed in (
            ("status", status, selected_status),
            ("type", operation, selected_operation),
        )
        if raw and parsed is None
    ]
    base: dict[str, object] = dict(
        filters={
            "status": selected_status.value if selected_status else "",
            "operation": selected_operation or "",
        },
        ignored_filters=ignored,
        query=query,
        status_options=[(item.value, label) for item, label in STATUS_LABELS.items()],
        operation_options=list(OPERATION_LABELS.items()),
        notice={"retried": "Job requeued; the worker will pick it up shortly."}.get(notice or ""),
        can_retry=bool(principal.roles.intersection(_RETRY_ROLES)),
        can_open_sources=AuthorizationService().can(
            principal,
            Permission.SPACE_READ,
            resource_workspace_id=principal.workspace_id,
        ),
        can_open_documents=AuthorizationService().can(
            principal,
            Permission.DOCUMENT_READ,
            resource_workspace_id=principal.workspace_id,
        ),
        scope_label=_scope_label(principal),
    )
    unavailable = _context(
        request,
        principal,
        title="Ingestion Jobs",
        available=False,
        rows=(),
        counts={},
        page=None,
        extra=base,
    )
    repository = getattr(request.app.state, "job_repository", None)
    if repository is None:
        return templates.TemplateResponse(
            request=request, name="jobs/list.html", context=unavailable
        )
    try:
        page = await repository.list_jobs(workspace_id=scope, filters=filters)
        counts = await repository.status_counts(workspace_id=scope)
    except SQLAlchemyError:
        return templates.TemplateResponse(
            request=request, name="jobs/list.html", context=unavailable
        )
    jobs = list(page.items)
    sources = await _source_names(request, jobs, workspace_id=scope)
    rows = tuple(_row(job, (), sources, principal=principal) for job in jobs)
    summary = {
        "queued": counts.get(JobStatus.READY.value, 0),
        "running": counts.get(JobStatus.LEASED.value, 0),
        "retrying": counts.get(JobStatus.RETRY_WAIT.value, 0),
        "succeeded": counts.get(JobStatus.SUCCEEDED.value, 0),
        "failed": counts.get(JobStatus.TERMINAL.value, 0),
    }
    return templates.TemplateResponse(
        request=request,
        name="jobs/list.html",
        context=_context(
            request,
            principal,
            title="Ingestion Jobs",
            available=True,
            rows=rows,
            counts=summary,
            page=page,
            extra=base,
        ),
    )


@router.get("/jobs/{job_id}", response_class=HTMLResponse)
async def job_detail(
    request: Request,
    job_id: UUID,
    principal: Principal = _PRINCIPAL_DEPENDENCY,
    notice: Annotated[str | None, Query(max_length=32)] = None,
) -> HTMLResponse:
    if not principal.roles.intersection(_ALLOWED_ROLES):
        return _forbidden(request, principal, title="Job")
    scope = _scope_of(principal)
    repository = getattr(request.app.state, "job_repository", None)
    job = None
    attempts: tuple[JobAttempt, ...] = ()
    if repository is not None:
        try:
            # Ownership decides whether the row is read at all. The previous
            # form read the job unscoped and then compared
            # ``payload["workspace_id"] or principal.workspace_id`` -- which
            # accepted every job whose payload simply had no owner.
            job = await repository.get_owned(job_id, workspace_id=scope)
            if job is not None and hasattr(repository, "list_attempts"):
                attempts = await repository.list_attempts(job_id)
        except SQLAlchemyError:
            job = None
    if job is None:
        if repository is not None:
            await _record_denial(request, principal, job_id=job_id, action="job_detail")
        return templates.TemplateResponse(
            request=request,
            name="error.html",
            context=_context(
                request,
                principal,
                title="Job",
                state="empty",
                message="Job not found.",
                return_url="/admin/jobs",
                return_label="Return to jobs",
            ),
            status_code=404,
        )
    sources = await _source_names(request, [job], workspace_id=scope)
    row = _row(
        job,
        attempts,
        sources,
        principal=principal,
        document_id=await _linked_document_id(request, principal, job),
    )
    safe_payload = {
        key: value
        for key, value in job.payload.items()
        if key
        in {
            "original_name",
            "external_id",
            "media_type",
            "content_length",
            "space_id",
            "source_id",
            "revision",
            "trust_level",
            "locale",
        }
        and value is not None
    }
    return templates.TemplateResponse(
        request=request,
        name="jobs/detail.html",
        context=_context(
            request,
            principal,
            title=f"{row.operation_label} · {row.subject}",
            breadcrumbs=(("Ingestion Jobs", "/admin/jobs"), (row.subject, None)),
            row=row,
            attempts=attempts,
            safe_payload=safe_payload,
            can_retry=_may_retry(principal, job) and row.retryable,
            notice={"retried": "Job requeued; the worker will pick it up shortly."}.get(
                notice or ""
            ),
            error_details={
                key: value
                for key, value in (job.last_error_details or {}).items()
                if key in {"failure_code", "code", "operation", "exception_type", "status", "kind"}
            },
        ),
    )


@router.post("/jobs/{job_id}/retry", response_class=HTMLResponse, response_model=None)
async def retry_job(
    request: Request,
    job_id: UUID,
    principal: Principal = _PRINCIPAL_DEPENDENCY,
) -> HTMLResponse | RedirectResponse:
    if not principal.roles.intersection(_RETRY_ROLES):
        return _forbidden(request, principal, title="Job")
    scope = _scope_of(principal)
    repository = getattr(request.app.state, "job_repository", None)
    if repository is None or not hasattr(repository, "requeue"):
        return templates.TemplateResponse(
            request=request,
            name="error.html",
            context=_context(
                request,
                principal,
                title="Job",
                state="error",
                message="The job store does not support requeueing in this deployment.",
                return_url="/admin/jobs",
                return_label="Return to jobs",
            ),
            status_code=503,
        )
    try:
        # Two gates, both required. Ownership first, and it answers exactly
        # like a missing job so a foreign id is never confirmed; only then the
        # state-transition rule, which is an ordinary operator error.
        job = await repository.get_owned(job_id, workspace_id=scope)
        if job is None:
            await _record_denial(request, principal, job_id=job_id, action="job_retry")
            return templates.TemplateResponse(
                request=request,
                name="error.html",
                context=_context(
                    request,
                    principal,
                    title="Job",
                    state="empty",
                    message="Job not found.",
                    return_url="/admin/jobs",
                    return_label="Return to jobs",
                ),
                status_code=404,
            )
        if not _may_retry(principal, job):
            await _record_denial(request, principal, job_id=job_id, action="job_retry")
            return _forbidden(request, principal, title="Job")
        if not _retryable(job):
            return templates.TemplateResponse(
                request=request,
                name="error.html",
                context=_context(
                    request,
                    principal,
                    title="Job",
                    state="error",
                    message=(
                        "Only terminally failed jobs whose last failure was retryable "
                        "can be requeued."
                    ),
                    return_url=f"/admin/jobs/{job_id}",
                    return_label="Return to job",
                ),
                status_code=409,
            )
        # The scope travels into the UPDATE as well: the check above and the
        # write below are separate statements, and only the predicate on the
        # write itself makes the mutation impossible to race across tenants.
        requeued = await repository.requeue(job_id, workspace_id=scope, now=datetime.now(UTC))
    except SQLAlchemyError:
        return templates.TemplateResponse(
            request=request,
            name="error.html",
            context=_context(
                request,
                principal,
                title="Job",
                state="error",
                message="The job could not be requeued. Try again later.",
                return_url=f"/admin/jobs/{job_id}",
                return_label="Return to job",
            ),
            status_code=503,
        )
    if requeued is None:
        return templates.TemplateResponse(
            request=request,
            name="error.html",
            context=_context(
                request,
                principal,
                title="Job",
                state="error",
                message=(
                    "The job changed before it could be requeued. Refresh the job "
                    "and retry only if it is still eligible."
                ),
                return_url=f"/admin/jobs/{job_id}",
                return_label="Return to job",
            ),
            status_code=409,
        )
    factory = getattr(request.app.state, "session_factory", None)
    if isinstance(factory, async_sessionmaker):
        with contextlib.suppress(SQLAlchemyError):
            await AuditEventService(
                SessionScopedAuditEventRepository(cast(async_sessionmaker[AsyncSession], factory))
            ).record(
                workspace_id=principal.workspace_id,
                event_type=AuditEventType.ADMIN_ACTION,
                trace_id=str(getattr(request.state, "request_id", "") or job_id),
                actor_id=principal.id,
                resource_type="job",
                resource_id=job_id,
                details={"action": "job_requeued", "operation": requeued.operation},
            )
    return RedirectResponse(f"/admin/jobs/{job_id}?notice=retried", status_code=303)


__all__ = ["router"]
