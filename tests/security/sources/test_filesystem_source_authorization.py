"""Who may point the worker at the server's own filesystem.

The allowlist (``RAGCORE_SOURCE_ROOTS``, tested next door) answers *which*
paths may ever be read. This module answers the separate question of *who* may
choose among them. Both gates are required and neither substitutes for the
other:

* a principal without ``FILESYSTEM_SOURCE_MANAGE`` is refused even for a path
  squarely inside an allowed root;
* a principal *with* it is refused for a path outside every root.

The chosen policy is the smallest one that closes the multi-workspace hole:
the allowed roots are a single deployment-wide list, so a path inside them may
belong to another tenant's corpus. Until roots are per-workspace, choosing one
is a deployment decision, and only ``PLATFORM_ADMIN`` holds the permission.
Ordinary content curation (``SOURCE_MANAGE``, held by Editors and Space
Managers) is untouched -- only the filesystem-backed kinds are narrowed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from ragcore.application.authorization import AuthorizationService
from ragcore.application.sources import SourceManagementService, SourceRegistryError
from ragcore.domain.authorization import (
    ROLE_PERMISSIONS,
    Permission,
    PermissionDenied,
    Principal,
    PrincipalType,
)
from ragcore.domain.control import KnowledgeSpace, Role
from ragcore.domain.sources import FILESYSTEM_BACKED_KINDS, ConnectorKind

pytestmark = pytest.mark.security

WORKSPACE_ID = uuid4()
SPACE_ID = uuid4()
_ALLOWED = (Path("/mnt/rag-sources"),)


def _principal(*roles: Role) -> Principal:
    return Principal(uuid4(), WORKSPACE_ID, PrincipalType.HUMAN, frozenset(roles))


@dataclass
class FakeRegistry:
    created: list[object] = field(default_factory=list)

    async def create_source(self, record: object) -> object:
        self.created.append(record)
        return record

    async def update_source(self, record: object) -> object:
        self.created.append(record)
        return record

    async def get_owned_source(
        self, source_id: UUID, *, workspace_id: UUID, space_id: UUID | None = None
    ) -> object | None:
        return None

    async def list_failed_items(self, source_id: UUID, *, limit: int = 20) -> tuple[object, ...]:
        return ()


class FakeControl:
    async def list_spaces(self, workspace_id: UUID) -> tuple[KnowledgeSpace, ...]:
        return (
            KnowledgeSpace(
                id=SPACE_ID, workspace_id=WORKSPACE_ID, name="Runbooks", slug="runbooks"
            ),
        )


class FakeDocuments:
    async def count_documents_by_source(self, source_ids: tuple[UUID, ...]) -> dict[UUID, int]:
        return {}


def _service() -> tuple[SourceManagementService, FakeRegistry]:
    registry = FakeRegistry()
    return (
        SourceManagementService(
            registry=registry,  # type: ignore[arg-type]
            authorization=AuthorizationService(),
            control=FakeControl(),  # type: ignore[arg-type]
            documents=FakeDocuments(),  # type: ignore[arg-type]
            allowed_roots=_ALLOWED,
        ),
        registry,
    )


async def _create(principal: Principal, kind: ConnectorKind) -> object:
    service, registry = _service()
    values = {
        "root": "/mnt/rag-sources/runbooks",
        "repository": "https://example.invalid/repo.git",
        "ref": "a" * 40,
        "checkout_root": "/mnt/rag-sources/checkouts",
    }
    created = await service.create_source(
        principal,
        name="Runbooks",
        kind=kind,
        space_id=SPACE_ID,
        config_values=values,
        trace_id="trace-fs",
    )
    assert registry.created
    return created


# -- the permission matrix itself -------------------------------------------


def test_only_the_platform_administrator_holds_the_filesystem_permission() -> None:
    holders = {
        role
        for role, permissions in ROLE_PERMISSIONS.items()
        if Permission.FILESYSTEM_SOURCE_MANAGE in permissions
    }

    assert holders == {Role.PLATFORM_ADMIN}


def test_ordinary_source_management_is_not_narrowed() -> None:
    """Only the sensitive kinds are restricted. Curating content -- including
    upload sources -- stays exactly as available as it was."""

    for role in (Role.EDITOR, Role.SPACE_MANAGER, Role.WORKSPACE_ADMIN):
        assert Permission.SOURCE_MANAGE in ROLE_PERMISSIONS[role]


def test_the_filesystem_backed_kinds_are_the_ones_that_read_the_host() -> None:
    assert frozenset({ConnectorKind.FOLDER, ConnectorKind.GIT}) == FILESYSTEM_BACKED_KINDS
    assert ConnectorKind.FOLDER.reads_server_filesystem
    assert ConnectorKind.GIT.reads_server_filesystem
    assert not ConnectorKind.UPLOAD.reads_server_filesystem


# -- creation ---------------------------------------------------------------


@pytest.mark.parametrize("role", [Role.EDITOR, Role.SPACE_MANAGER, Role.WORKSPACE_ADMIN])
@pytest.mark.parametrize("kind", sorted(FILESYSTEM_BACKED_KINDS))
async def test_a_role_without_the_permission_cannot_create_a_filesystem_source(
    role: Role, kind: ConnectorKind
) -> None:
    """Refused for a path that is *inside* an allowed root, so the refusal can
    only be the authorization gate and not the allowlist."""

    with pytest.raises(PermissionDenied):
        await _create(_principal(role), kind)


@pytest.mark.parametrize("kind", sorted(FILESYSTEM_BACKED_KINDS))
async def test_the_platform_administrator_can_create_a_filesystem_source(
    kind: ConnectorKind,
) -> None:
    created = await _create(_principal(Role.PLATFORM_ADMIN), kind)

    assert created.kind is kind


async def test_a_viewer_cannot_create_any_source_at_all() -> None:
    from ragcore.domain.authorization import ResourceNotFound

    with pytest.raises((PermissionDenied, ResourceNotFound)):
        await _create(_principal(Role.VIEWER), ConnectorKind.FOLDER)


# -- authorization does not replace the sandbox -----------------------------


@pytest.mark.parametrize("root", ["/etc", "/app", "/var/lib/postgresql/data", "/"])
async def test_the_platform_administrator_is_still_bound_by_the_allowed_roots(
    root: str,
) -> None:
    """Role and sandbox are independent gates. Holding the strongest
    permission in the system does not widen the paths the deployment approved.
    """

    service, _ = _service()

    with pytest.raises(SourceRegistryError, match="outside every allowed source root"):
        await service.create_source(
            _principal(Role.PLATFORM_ADMIN),
            name="Escape",
            kind=ConnectorKind.FOLDER,
            space_id=SPACE_ID,
            config_values={"root": root},
            trace_id="trace-fs",
        )


async def test_with_no_configured_roots_even_the_platform_administrator_is_refused() -> None:
    service = SourceManagementService(
        registry=FakeRegistry(),  # type: ignore[arg-type]
        authorization=AuthorizationService(),
        control=FakeControl(),  # type: ignore[arg-type]
        documents=FakeDocuments(),  # type: ignore[arg-type]
        allowed_roots=(),
    )

    with pytest.raises(SourceRegistryError, match="no allowed source roots"):
        await service.create_source(
            _principal(Role.PLATFORM_ADMIN),
            name="Runbooks",
            kind=ConnectorKind.FOLDER,
            space_id=SPACE_ID,
            config_values={"root": "/mnt/rag-sources/runbooks"},
            trace_id="trace-fs",
        )


# -- the capability probe the screens use -----------------------------------


def test_can_manage_filesystem_sources_matches_the_permission() -> None:
    service, _ = _service()

    assert service.can_manage_filesystem_sources(_principal(Role.PLATFORM_ADMIN))
    for role in (Role.WORKSPACE_ADMIN, Role.SPACE_MANAGER, Role.EDITOR, Role.VIEWER):
        assert not service.can_manage_filesystem_sources(_principal(role))
        # ...while ordinary source management is untouched for the roles that
        # legitimately curate content.
    assert service.can_manage(_principal(Role.EDITOR))
    assert service.can_manage(_principal(Role.WORKSPACE_ADMIN))
