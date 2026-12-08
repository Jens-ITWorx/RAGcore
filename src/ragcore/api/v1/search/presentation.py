"""Human-useful citation presentation on top of the immutable ``Citation``.

A ``Citation`` is the machine contract: version-pinned identifiers, a
checksummed excerpt and the stable internal ``ragcore://source/<uuid>``
locator. Callers (and the Control Plane) also need to *read* a citation:
which source, which item in that source, which revision, which page or lines.
``CitationPresenter`` resolves that once per response through a batched,
authorization-neutral lookup (documents the caller already retrieved through
an authorized search -- it never widens what is visible) and renders it into
``CitationResponse`` including a deterministic ``display`` string such as::

    Network Design.pdf · p. 18 · Firewall Segmentation
    infrastructure/runbooks/backup.md · commit 3fc821a · lines 118-143

The chain source -> item -> version -> chunk -> location stays recoverable:
``source_id``/``source_uri`` name the source, ``locator`` the item within it,
``document_version_id`` + ``revision`` the version, ``id``/``excerpt_sha256``
the chunk, and section/page/line fields the location.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol
from uuid import UUID

from ragcore.api.v1.search.schemas import CitationResponse
from ragcore.domain.citations import Citation

_REVISION_DISPLAY_CHARS = 7


@dataclass(frozen=True, slots=True)
class CitationDocumentDetail:
    """What the registry knows about one cited document's source and item."""

    document_id: UUID
    title: str
    locator: str | None
    source_id: UUID | None
    source_name: str | None
    source_kind: str | None


@dataclass(frozen=True, slots=True)
class CitationDetails:
    documents: Mapping[UUID, CitationDocumentDetail] = field(default_factory=dict)
    revisions: Mapping[UUID, str | None] = field(default_factory=dict)


class CitationDetailLookup(Protocol):
    async def lookup(self, document_ids: set[UUID], version_ids: set[UUID]) -> CitationDetails: ...


def _positive_int(location: Mapping[str, int | str], name: str) -> int | None:
    value = location.get(name)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    return None


def _display(
    *,
    title: str,
    locator: str | None,
    source_kind: str | None,
    revision: str | None,
    section: str | None,
    page_start: int | None,
    page_end: int | None,
    line_start: int | None,
    line_end: int | None,
) -> str:
    parts: list[str] = []
    # Connector-backed items are best named by their path; uploads by title.
    if source_kind in {"git", "folder"} and locator:
        parts.append(locator)
    else:
        parts.append(title)
    if revision:
        parts.append(f"commit {revision[:_REVISION_DISPLAY_CHARS]}")
    if page_start is not None:
        if page_end is not None and page_end != page_start:
            parts.append(f"pp. {page_start}-{page_end}")
        else:
            parts.append(f"p. {page_start}")
    if section:
        parts.append(section)
    if line_start is not None:
        if line_end is not None and line_end != line_start:
            parts.append(f"lines {line_start}-{line_end}")
        else:
            parts.append(f"line {line_start}")
    return " · ".join(part for part in parts if part)


def citation_response(
    citation: Citation,
    *,
    title: str | None = None,
    detail: CitationDocumentDetail | None = None,
    revision: str | None = None,
) -> CitationResponse:
    """Render one citation. ``title`` wins when the caller already has it (the
    search executor does); otherwise the registry detail's title; otherwise the
    internal locator, so the response is never blank."""

    location = citation.location
    section_value = location.get("section")
    section = section_value if isinstance(section_value, str) else None
    page_start = _positive_int(location, "page_start")
    page_end = _positive_int(location, "page_end")
    line_start = _positive_int(location, "line_start")
    line_end = _positive_int(location, "line_end")
    resolved_title = title or (detail.title if detail else None) or citation.source_uri
    locator = detail.locator if detail else None
    source_kind = detail.source_kind if detail else None
    return CitationResponse(
        id=citation.id,
        document_id=citation.document_id,
        document_version_id=citation.document_version_id,
        title=resolved_title,
        section=section,
        page_start=page_start,
        page_end=page_end,
        line_start=line_start,
        line_end=line_end,
        excerpt=citation.excerpt,
        excerpt_sha256=citation.excerpt_checksum,
        source_uri=citation.source_uri,
        source_id=detail.source_id if detail else _source_id_from_uri(citation.source_uri),
        source_name=detail.source_name if detail else None,
        source_kind=source_kind,
        locator=locator,
        revision=revision,
        display=_display(
            title=resolved_title,
            locator=locator,
            source_kind=source_kind,
            revision=revision,
            section=section,
            page_start=page_start,
            page_end=page_end,
            line_start=line_start,
            line_end=line_end,
        ),
    )


def _source_id_from_uri(source_uri: str) -> UUID | None:
    prefix = "ragcore://source/"
    if not source_uri.startswith(prefix):
        return None
    try:
        return UUID(source_uri[len(prefix) :])
    except ValueError:
        return None


class CitationPresenter:
    """Batch-resolve registry details for a response's citations."""

    def __init__(self, lookup: CitationDetailLookup | None = None) -> None:
        self._lookup = lookup

    async def details_for(self, citations: Sequence[Citation]) -> CitationDetails:
        if self._lookup is None or not citations:
            return CitationDetails()
        try:
            return await self._lookup.lookup(
                {citation.document_id for citation in citations},
                {citation.document_version_id for citation in citations},
            )
        except Exception:
            # Presentation must never take a correct retrieval result down
            # with it; the machine contract (ids, uri, excerpt) stays intact.
            return CitationDetails()

    async def present(
        self,
        citations: Sequence[Citation],
        *,
        titles: Mapping[UUID, str] | None = None,
    ) -> list[CitationResponse]:
        details = await self.details_for(citations)
        return [
            citation_response(
                citation,
                title=(titles or {}).get(citation.document_id),
                detail=details.documents.get(citation.document_id),
                revision=details.revisions.get(citation.document_version_id),
            )
            for citation in citations
        ]


__all__ = [
    "CitationDetailLookup",
    "CitationDetails",
    "CitationDocumentDetail",
    "CitationPresenter",
    "citation_response",
]
