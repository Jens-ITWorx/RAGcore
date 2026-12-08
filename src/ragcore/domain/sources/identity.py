"""Canonical source identity.

A *source* is the thing content comes from: a sync client's wiki export, a
mounted folder, a Git repository, or the ad hoc uploads made into one
knowledge space. Every document, every indexed chunk, every citation and every
``source_ids`` retrieval filter must refer to a source by **one** identifier:
the source record's UUID. This module is the only place that identifier is
derived, so ingest, authoritative rebuild, retrieval filtering and the Control
Plane can never disagree about which source a piece of content belongs to.

Two cases exist:

* A caller (sync client, connector, registry) names the source explicitly by
  UUID -- that UUID *is* the canonical source id. It is never re-derived.
* An ad hoc upload into a knowledge space names no source. Such uploads
  belong to the space's built-in **Uploads** source, whose id is derived
  deterministically from the space id, so every ad hoc upload into the same
  space shares one stable source identity (filterable, listable, citable).

``source_id_from_key`` exists for the one legacy shape that persists: a
document's ``source_key`` is either the explicit source UUID (as text) or,
for ad hoc uploads, the content digest that keeps each upload a distinct
document. The canonical source id is recoverable from that key plus the
space, which is what the backfill migration and every legacy constructor use.
"""

from __future__ import annotations

from uuid import NAMESPACE_URL, UUID, uuid5

_UPLOADS_SOURCE_NAMESPACE = "ragcore:source:uploads:"


def upload_source_id(space_id: UUID) -> UUID:
    """The stable id of a knowledge space's built-in Uploads source."""

    return uuid5(NAMESPACE_URL, f"{_UPLOADS_SOURCE_NAMESPACE}{space_id}")


def source_id_from_key(source_key: str, *, space_id: UUID) -> UUID:
    """Recover the canonical source id from a document's ``source_key``.

    An explicit source UUID round-trips unchanged; any other key (today: the
    content digest of an ad hoc upload) belongs to the space's Uploads source.
    """

    try:
        return UUID(source_key)
    except ValueError:
        return upload_source_id(space_id)


def is_upload_source(source_id: UUID, *, space_id: UUID) -> bool:
    return source_id == upload_source_id(space_id)


__all__ = ["is_upload_source", "source_id_from_key", "upload_source_id"]
