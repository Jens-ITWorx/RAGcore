"""A slow or unreachable citation registry must never hold a response hostage.

Citation *presentation* (title, source name, locator, revision) is enrichment
on top of an already correct retrieval result; the machine contract (ids,
version, excerpt, checksum, source URI) is complete without it. A lookup that
does not answer within its bound degrades to no enrichment instead of blocking
until the database driver gives up.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest

from ragcore.api.v1.search.presentation import (
    CitationDetails,
    CitationDocumentDetail,
    CitationPresenter,
)
from ragcore.domain.citations import Citation
from ragcore.infrastructure.retrieval.citations import TimeBoundedCitationDetailLookup

DOCUMENT_ID = uuid4()


def _citation() -> Citation:
    return Citation.create(
        workspace_id=uuid4(),
        space_id=uuid4(),
        document_id=DOCUMENT_ID,
        document_version_id=uuid4(),
        chunk_id=uuid4(),
        parent_chunk_id=None,
        location={"page_start": 2},
        excerpt="Restart the payment service after a failover.",
        source_uri=f"ragcore://source/{uuid4()}",
        acquired_at=datetime(2026, 10, 1, tzinfo=UTC),
        retrieval_run_id=uuid4(),
        index_alias="rag_dense_hybrid_active",
        profile_version="hybrid-v1",
    )


class HangingLookup:
    """Behaves like a lookup against an unreachable PostgreSQL: never answers."""

    def __init__(self) -> None:
        self.cancelled = False

    async def lookup(self, document_ids: set[UUID], version_ids: set[UUID]) -> CitationDetails:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        raise AssertionError("unreachable")


class QuickLookup:
    async def lookup(self, document_ids: set[UUID], version_ids: set[UUID]) -> CitationDetails:
        return CitationDetails(
            documents={
                DOCUMENT_ID: CitationDocumentDetail(
                    document_id=DOCUMENT_ID,
                    title="Payment runbook",
                    locator="runbooks/payment.md",
                    source_id=None,
                    source_name="Ops wiki",
                    source_kind="folder",
                )
            }
        )


async def test_hanging_lookup_is_cut_off_at_its_bound_and_cancelled() -> None:
    inner = HangingLookup()
    bounded = TimeBoundedCitationDetailLookup(inner, timeout_seconds=0.05)
    started = time.perf_counter()
    details = await bounded.lookup({DOCUMENT_ID}, set())
    assert time.perf_counter() - started < 1.0
    assert details == CitationDetails()
    assert inner.cancelled is True


async def test_timeout_is_logged_as_a_stable_event_without_identifiers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    bounded = TimeBoundedCitationDetailLookup(HangingLookup(), timeout_seconds=0.01)
    with caplog.at_level(logging.WARNING):
        await bounded.lookup({DOCUMENT_ID}, set())
    record = next(r for r in caplog.records if r.getMessage() == "citation_detail_lookup_timeout")
    assert record.__dict__.get("event") == "citation_detail_lookup_timeout"
    assert str(DOCUMENT_ID) not in caplog.text


async def test_answering_lookup_passes_details_through_unchanged() -> None:
    bounded = TimeBoundedCitationDetailLookup(QuickLookup(), timeout_seconds=1.0)
    details = await bounded.lookup({DOCUMENT_ID}, set())
    assert details.documents[DOCUMENT_ID].source_name == "Ops wiki"


async def test_presenter_keeps_the_machine_contract_when_the_registry_hangs() -> None:
    presenter = CitationPresenter(
        TimeBoundedCitationDetailLookup(HangingLookup(), timeout_seconds=0.05)
    )
    citation = _citation()
    started = time.perf_counter()
    presented = await presenter.present([citation])
    assert time.perf_counter() - started < 1.0
    assert presented[0].id == citation.id
    assert presented[0].document_version_id == citation.document_version_id
    assert presented[0].excerpt_sha256 == citation.excerpt_checksum
    assert presented[0].source_name is None  # enrichment absent, never invented


@pytest.mark.parametrize("bad", [0, -1.0, float("inf"), float("nan")])
def test_timeout_must_be_a_positive_finite_bound(bad: float) -> None:
    with pytest.raises(ValueError):
        TimeBoundedCitationDetailLookup(QuickLookup(), timeout_seconds=bad)
