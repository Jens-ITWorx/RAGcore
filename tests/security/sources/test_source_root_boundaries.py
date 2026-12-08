"""The allowlist at the two boundaries that surround the connectors.

The connectors enforce it against the real filesystem before every read; these
are the two places that decide a path may be *stored* and *built into a
connector* at all. Both must fail closed on their own -- neither is allowed to
rely on the other having checked.
"""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest

from ragcore.application.jobs import TerminalJobError
from ragcore.application.sources import (
    SourceRecord,
    SourceRegistryError,
    SourceStatus,
    build_source_config,
)
from ragcore.domain.sources import ConnectorKind
from ragcore.infrastructure.ingestion.sync_handler import build_connector

pytestmark = pytest.mark.security

_ALLOWED = (Path("/mnt/rag-sources"),)


# -- the Control Plane boundary: what may be stored --------------------------


def test_a_folder_root_inside_an_allowed_root_is_accepted() -> None:
    config = build_source_config(
        ConnectorKind.FOLDER, {"root": "/mnt/rag-sources/runbooks"}, allowed_roots=_ALLOWED
    )

    assert str(config["root"]).replace("\\", "/") == "/mnt/rag-sources/runbooks"


@pytest.mark.parametrize("root", ["/etc", "/app", "/var/lib/postgresql/data"])
def test_a_folder_root_outside_every_allowed_root_is_refused(root: str) -> None:
    with pytest.raises(SourceRegistryError, match="outside every allowed source root"):
        build_source_config(ConnectorKind.FOLDER, {"root": root}, allowed_roots=_ALLOWED)


def test_no_configured_roots_means_no_folder_source_can_be_created() -> None:
    """The default is fail closed: a deployment that never named a root does
    not get an implicit one, least of all ``/``."""

    with pytest.raises(SourceRegistryError, match="no allowed source roots"):
        build_source_config(
            ConnectorKind.FOLDER, {"root": "/mnt/rag-sources/runbooks"}, allowed_roots=()
        )


def test_a_git_checkout_root_answers_to_the_same_allowlist() -> None:
    """The checkout root is an operator-supplied server-side path the worker
    runs git against -- the same exposure a folder root is."""

    with pytest.raises(SourceRegistryError, match="outside every allowed source root"):
        build_source_config(
            ConnectorKind.GIT,
            {"repository": "local", "ref": "main", "checkout_root": "/app"},
            allowed_roots=_ALLOWED,
        )


def test_an_upload_source_needs_no_root() -> None:
    """Uploads are fed by callers, never read from the server's filesystem, so
    the allowlist has nothing to say about them."""

    assert build_source_config(ConnectorKind.UPLOAD, {}, allowed_roots=()) == {
        "origin": "control-plane",
        "trust_level": "trusted_internal",
    }


# -- the worker boundary: what may be built into a connector -----------------


def _record(kind: ConnectorKind, config: dict[str, object]) -> SourceRecord:
    return SourceRecord(
        id=uuid4(),
        workspace_id=uuid4(),
        space_id=uuid4(),
        name="Runbooks",
        kind=kind,
        status=SourceStatus.ACTIVE,
        config=config,
    )


def test_a_stored_source_outside_the_allowlist_fails_terminally() -> None:
    """A record stored before the allowlist was tightened must not be retried
    forever: no number of attempts turns a path an operator disallowed into
    one they allowed."""

    source = _record(ConnectorKind.FOLDER, {"root": "/etc"})

    with pytest.raises(TerminalJobError, match="outside every allowed source root"):
        build_connector(source, allowed_roots=_ALLOWED)


def test_a_stored_source_inside_the_allowlist_builds_a_connector() -> None:
    source = _record(ConnectorKind.FOLDER, {"root": "/mnt/rag-sources/runbooks"})

    connector = build_connector(source, allowed_roots=_ALLOWED)

    assert connector.allowed_roots == _ALLOWED  # type: ignore[attr-defined]


def test_the_worker_fails_closed_when_no_roots_are_configured() -> None:
    source = _record(ConnectorKind.FOLDER, {"root": "/mnt/rag-sources/runbooks"})

    with pytest.raises(TerminalJobError, match="outside every allowed source root"):
        build_connector(source, allowed_roots=())


def test_a_pattern_filtered_connector_still_carries_the_allowlist() -> None:
    """Wrapping must not lose the check: the inner connector is the one that
    reads, and it is the one that has to hold the roots."""

    source = _record(
        ConnectorKind.FOLDER,
        {"root": "/mnt/rag-sources/runbooks", "include": ["*.md"]},
    )

    connector = build_connector(source, allowed_roots=_ALLOWED)

    assert connector._inner.allowed_roots == _ALLOWED  # type: ignore[attr-defined]
