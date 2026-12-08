"""What the jobs screen asks for, and what its links carry forward.

The repository-level proof that filtering happens in SQL lives in
``tests/integration/jobs/test_job_listing_filters.py``. This is the other
half: that the *route* pushes the operator's filter down instead of narrowing
rows it already fetched, and that navigating a page does not silently drop the
filter the operator is looking at.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from fastapi.testclient import TestClient

from ragcore.api.v1.control.dependencies import get_principal
from ragcore.application.jobs import Job, JobListFilter, JobListPage, JobStatus
from ragcore.domain.authorization import Principal, PrincipalType
from ragcore.domain.control import Role
from ragcore.main import create_app

WORKSPACE = uuid4()
NOW = datetime(2026, 8, 20, 9, 0, tzinfo=UTC)


def _job(index: int, *, status: JobStatus, operation: str) -> Job:
    return Job(
        id=uuid4(),
        workspace_id=WORKSPACE,
        job_key=f"job-{index}",
        operation=operation,
        target_key="blob:abc",
        profile_version="upload-v1",
        payload={"original_name": f"document-{index}.md"},
        status=status,
        available_at=NOW - timedelta(minutes=index),
        trace_id=f"trace-{index}",
    )


class RecordingJobRepository:
    """A store big enough that a page is not the whole result set."""

    def __init__(self) -> None:
        self.jobs = [
            _job(
                index,
                status=JobStatus.TERMINAL if index % 2 else JobStatus.READY,
                operation="sync_source" if index % 3 == 0 else "ingest_upload",
            )
            for index in range(120)
        ]
        self.filters: list[JobListFilter] = []

    async def list_jobs(
        self, *, workspace_id: UUID | None, filters: JobListFilter
    ) -> JobListPage:
        self.filters.append(filters)
        matching = [
            job
            for job in self.jobs
            if (workspace_id is None or job.workspace_id == workspace_id)
            and (filters.status is None or job.status is filters.status)
            and (filters.operation is None or job.operation == filters.operation)
        ]
        return JobListPage(
            items=tuple(matching[filters.offset : filters.offset + filters.limit]),
            total=len(matching),
            limit=filters.limit,
            offset=filters.offset,
        )

    async def status_counts(self, *, workspace_id: UUID | None) -> dict[str, int]:
        counts: dict[str, int] = {}
        for job in self.jobs:
            counts[job.status.value] = counts.get(job.status.value, 0) + 1
        return counts

    async def get_owned(self, job_id: UUID, *, workspace_id: UUID | None) -> Job | None:
        return next((job for job in self.jobs if job.id == job_id), None)


def _client() -> tuple[TestClient, RecordingJobRepository]:
    app = create_app()
    repository = RecordingJobRepository()
    app.dependency_overrides[get_principal] = lambda: Principal(
        uuid4(), WORKSPACE, PrincipalType.HUMAN, frozenset({Role.WORKSPACE_ADMIN})
    )
    app.state.job_repository = repository
    app.state.session_factory = None
    return TestClient(app), repository


def test_the_filter_reaches_the_query_rather_than_the_rendered_page() -> None:
    client, repository = _client()

    response = client.get("/admin/jobs?status=terminal&operation=sync_source")

    assert response.status_code == 200
    applied = repository.filters[-1]
    assert applied.status is JobStatus.TERMINAL
    assert applied.operation == "sync_source"
    # Every rendered row really is a match: nothing was fetched and hidden.
    assert "No jobs match" not in response.text
    assert 'data-operations-journey="source-to-search"' in response.text
    assert 'data-mobile-records="jobs"' in response.text


def test_a_page_beyond_the_first_is_a_different_query_not_a_longer_one() -> None:
    client, repository = _client()

    response = client.get("/admin/jobs?status=terminal&offset=50&limit=50")

    assert response.status_code == 200
    applied = repository.filters[-1]
    assert (applied.offset, applied.limit) == (50, 50)
    assert applied.status is JobStatus.TERMINAL
    # Sixty terminal jobs, fifty per page: page two exists and says so.
    assert "Showing 51\u201360 of 60" in response.text


def test_pagination_links_keep_the_active_filter() -> None:
    client, _ = _client()

    response = client.get("/admin/jobs?status=terminal&operation=sync_source&limit=10")

    # The "next page" link must carry both filters, or paging silently widens
    # the result set the operator is reading. Every separator in that href is
    # an escaped entity: a bare "&" in an attribute is invalid HTML, and the
    # only reason it survives today is that no browser happens to read
    # "&limit" as a character reference.
    assert (
        "status=terminal&amp;operation=sync_source&amp;offset=10&amp;limit=10" in response.text
    )
    assert "Showing 1\u201310 of 20" in response.text


def test_an_unusable_filter_value_is_reported_not_silently_dropped() -> None:
    client, repository = _client()

    response = client.get("/admin/jobs?status=failed")

    assert response.status_code == 200
    assert repository.filters[-1].status is None
    assert "Unrecognised status filter ignored" in response.text
