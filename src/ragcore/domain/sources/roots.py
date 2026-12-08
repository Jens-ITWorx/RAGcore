"""Allowed filesystem roots for filesystem-backed sources.

A Folder (or Git checkout) source hands the worker a *server-side* path to
read. Rejecting traversal, symlinks and relative paths -- which the connectors
already do -- only proves the path is well formed; it says nothing about the
path being one an operator ever intended RAGcore to read. Without an explicit
allowlist, anyone who may create a source can point the worker at ``/etc``,
``/app`` or a database volume.

This module is the one place that decides whether a requested path is inside
an operator-configured root. It is deliberately pure (no settings, no I/O in
the lexical form) so the same rule runs at three places:

* the Control Plane boundary, when a source is created or updated -- lexical
  only, because the API container legitimately may not have the mount;
* the worker, when the connector is built from a stored record;
* the connector itself, immediately before every filesystem read -- fully
  resolved, so a symlink swapped in after validation cannot widen access.

Containment is decided on *path components*, never on string prefixes: the
allowed root ``/mnt/rag`` does not contain ``/mnt/rag-secret``. Comparison
runs through ``os.path.normcase``, which is identity on POSIX and case-folds
on Windows, so a case-insensitive filesystem cannot be used to slip past a
root while a case-sensitive one keeps its exact semantics.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from pathlib import Path, PurePath

from ragcore.domain.sources.entities import SourceValidationError, is_rooted_path


class SourceRootError(SourceValidationError):
    """Raised when a filesystem source path is outside every allowed root."""


def _canonical(value: Path | str, field_name: str) -> PurePath:
    """The comparison form of one path: absolute, non-traversing, normcased."""

    text = str(value)
    if not text or "\x00" in text:
        raise SourceRootError(f"{field_name} must be a non-empty NUL-free path")
    if not is_rooted_path(text):
        raise SourceRootError(f"{field_name} must be an absolute path")
    if ".." in Path(text).parts:
        raise SourceRootError(f"{field_name} must not traverse with '..'")
    return PurePath(os.path.normcase(os.path.normpath(text)))


def _contains(root: PurePath, candidate: PurePath) -> bool:
    return candidate == root or candidate.is_relative_to(root)


def normalize_allowed_roots(values: Iterable[Path | str]) -> tuple[Path, ...]:
    """Validate operator-configured roots once, at startup.

    Each root must be an absolute, non-traversing path that is not itself a
    filesystem root -- allowing ``/`` would make the allowlist meaningless.
    """

    roots: list[Path] = []
    for value in values:
        canonical = _canonical(value, "allowed source root")
        if len(canonical.parts) <= 1:
            raise SourceRootError("an allowed source root must not be a filesystem root")
        normalized = Path(os.path.normpath(str(value)))
        if normalized not in roots:
            roots.append(normalized)
    return tuple(roots)


def assert_within_allowed_roots(
    requested: Path | str,
    allowed_roots: Sequence[Path],
    *,
    field_name: str = "root",
) -> Path:
    """Lexical containment: the check that works without touching the disk.

    Used at the Control Plane boundary, where the mount need not exist on the
    API host. Fails closed: with no configured roots nothing is allowed.
    """

    if not allowed_roots:
        raise SourceRootError(
            f"no allowed source roots are configured, so {field_name} cannot be accepted"
        )
    candidate = _canonical(requested, field_name)
    for root in allowed_roots:
        if _contains(_canonical(root, "allowed source root"), candidate):
            # Returned verbatim on purpose: the stored configuration must keep
            # the operator's own (POSIX, deployment-shaped) spelling, which a
            # Windows-side ``normpath`` would rewrite into something the Linux
            # worker could not open.
            return Path(requested)
    raise SourceRootError(f"{field_name} is outside every allowed source root")


def resolve_within_allowed_roots(
    requested: Path | str,
    allowed_roots: Sequence[Path],
    *,
    field_name: str = "root",
) -> Path:
    """Filesystem-truth containment: both sides resolved, symlinks followed.

    Used by the worker/connector immediately before reading. A path that
    passes the lexical check but *resolves* outside every root (a symlink
    planted inside an allowed root, a bind mount, a swapped directory) is
    rejected here.
    """

    assert_within_allowed_roots(requested, allowed_roots, field_name=field_name)
    try:
        resolved = Path(requested).resolve(strict=True)
    except OSError as error:
        raise SourceRootError(f"{field_name} cannot be resolved") from error
    candidate = _canonical(resolved, field_name)
    for root in allowed_roots:
        try:
            resolved_root = Path(root).resolve(strict=True)
        except OSError:
            # A root that is not mounted here cannot contain anything; the
            # other configured roots still get their chance.
            continue
        if _contains(_canonical(resolved_root, "allowed source root"), candidate):
            return resolved
    raise SourceRootError(f"{field_name} resolves outside every allowed source root")


__all__ = [
    "SourceRootError",
    "assert_within_allowed_roots",
    "normalize_allowed_roots",
    "resolve_within_allowed_roots",
]
