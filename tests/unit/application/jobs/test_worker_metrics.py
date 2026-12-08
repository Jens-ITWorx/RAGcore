"""JobWorker: ingestion job outcomes and claim age are really recorded."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.resources import Resource

from ragcore.application.jobs.models import (
    Job,
    JobClaim,
    JobContext,
    JobError,
    RetryableJobError,
    TerminalJobError,
)
from ragcore.application.jobs.worker import JobWorker
from ragcore.platform.telemetry import TelemetryMetrics


def _telemetry() -> tuple[TelemetryMetrics, InMemoryMetricReader]:
    reader = InMemoryMetricReader()
    provider = MeterProvider(
        resource=Resource.create({"service.name": "test"}), metric_readers=[reader]
    )
    return TelemetryMetrics(meter_provider=provider), reader


def _metric_points(reader: InMemoryMetricReader, name: str) -> list[object]:
    data = reader.get_metrics_data()
    if data is None:
        return []
    for resource_metric in data.resource_metrics:
        for scope_metric in resource_metric.scope_metrics:
            for metric in scope_metric.metrics:
                if metric.name == name:
                    return list(metric.data.data_points)
    return []


class _FakeJobRepository:
    """Enough of ``JobRepository`` for one claim/complete or claim/fail cycle."""

    def __init__(self, job: Job) -> None:
        self._job = job
        self._claimed = False
        self.completed: list[JobClaim] = []
        self.failed: list[tuple[JobClaim, JobError]] = []

    async def enqueue(self, job: Job) -> Job:
        raise NotImplementedError

    async def claim_next(
        self, worker_id: str, *, now: datetime, lease_duration: timedelta
    ) -> JobClaim | None:
        if self._claimed:
            return None
        self._claimed = True
        return JobClaim(
            job=self._job, worker_id=worker_id, attempt_number=1, lease_until=now + lease_duration
        )

    async def heartbeat(
        self, claim: JobClaim, *, now: datetime, lease_duration: timedelta
    ) -> bool:
        return True

    async def complete(self, claim: JobClaim, *, now: datetime) -> None:
        self.completed.append(claim)

    async def fail(
        self,
        claim: JobClaim,
        error: JobError,
        *,
        now: datetime,
        retry_after: timedelta = timedelta(0),
    ) -> None:
        self.failed.append((claim, error))


def _job(*, available_at: datetime) -> Job:
    return Job(
        id=uuid4(),
        job_key=f"job-{uuid4()}",
        operation="ingest_upload",
        target_key="target",
        profile_version="v1",
        available_at=available_at,
    )


async def test_successful_job_records_claimed_age_and_succeeded_result() -> None:
    telemetry, reader = _telemetry()
    available_at = datetime.now(UTC) - timedelta(seconds=5)
    repository = _FakeJobRepository(_job(available_at=available_at))

    async def handler(ctx: JobContext) -> None:
        return None

    worker = JobWorker(
        repository, {"ingest_upload": handler}, worker_id="worker-1", metrics=telemetry
    )
    assert await worker.run_once() is True

    age_points = _metric_points(reader, "ragcore_job_age_seconds")
    assert len(age_points) == 1
    assert age_points[0].sum == pytest.approx(5.0, abs=1.0)

    result_points = _metric_points(reader, "ragcore_ingestion_job_result_total")
    assert len(result_points) == 1
    assert dict(result_points[0].attributes) == {
        "operation": "ingest_upload",
        "result": "succeeded",
    }
    assert repository.completed


async def test_retryable_failure_records_retryable_failed_result() -> None:
    telemetry, reader = _telemetry()
    repository = _FakeJobRepository(_job(available_at=datetime.now(UTC)))

    async def handler(ctx: JobContext) -> None:
        raise RetryableJobError("transient", retry_after_seconds=1.0)

    worker = JobWorker(
        repository, {"ingest_upload": handler}, worker_id="worker-1", metrics=telemetry
    )
    assert await worker.run_once() is True

    result_points = _metric_points(reader, "ragcore_ingestion_job_result_total")
    assert len(result_points) == 1
    assert dict(result_points[0].attributes) == {
        "operation": "ingest_upload",
        "result": "retryable_failed",
    }
    assert repository.failed


async def test_terminal_failure_records_terminal_failed_result() -> None:
    telemetry, reader = _telemetry()
    repository = _FakeJobRepository(_job(available_at=datetime.now(UTC)))

    async def handler(ctx: JobContext) -> None:
        raise TerminalJobError("unrecoverable")

    worker = JobWorker(
        repository, {"ingest_upload": handler}, worker_id="worker-1", metrics=telemetry
    )
    assert await worker.run_once() is True

    result_points = _metric_points(reader, "ragcore_ingestion_job_result_total")
    assert len(result_points) == 1
    assert dict(result_points[0].attributes) == {
        "operation": "ingest_upload",
        "result": "terminal_failed",
    }
