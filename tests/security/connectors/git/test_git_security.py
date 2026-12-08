"""Adversarial tests for Git connector content and execution boundaries."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from uuid import uuid4

import pytest

from ragcore.domain.sources import GitSourceConfig, SourceItem
from ragcore.infrastructure.connectors.git import GitConnector, GitPathError


def git(root: Path, *arguments: str) -> str:
    git_executable = shutil.which("git")
    if git_executable is None:
        raise RuntimeError("git is required for this integration test")
    result = subprocess.run(  # noqa: S603 - test arguments are passed without a shell
        [git_executable, *arguments],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def repository_with_untrusted_content(tmp_path: Path) -> tuple[Path, str, Path]:
    root = tmp_path / "repository"
    root.mkdir()
    git(root, "init", "--quiet")
    git(root, "config", "user.email", "tests@example.invalid")
    git(root, "config", "user.name", "RAGCore Tests")
    (root / ".env").write_text("TOKEN=not-for-ingestion\n", encoding="utf-8")
    (root / "secret.txt").write_text("password=not-for-ingestion\n", encoding="utf-8")
    (root / "binary.bin").write_bytes(b"safe prefix\x00binary")
    executable = root / "run.sh"
    executable.write_text("#!/bin/sh\necho should-not-run\n", encoding="utf-8")
    executable.chmod(0o755)
    git(root, "add", ".")
    git(root, "commit", "--quiet", "-m", "untrusted")
    marker = root / "hook-ran.txt"
    hook = root / ".git" / "hooks" / "pre-commit"
    hook.write_text(f"#!/bin/sh\ntouch {marker}\n", encoding="utf-8")
    hook.chmod(0o755)
    return root, git(root, "rev-parse", "HEAD"), marker


def current(root: Path, commit: str) -> GitConnector:
    # These tests are about untrusted *repository content*; the checkout is
    # configured as its own allowed root so the allowlist (covered separately
    # in tests/security/sources) never masks what they are checking.
    return GitConnector(
        uuid4(),
        GitSourceConfig("local-checkout", commit, root.resolve()),
        allowed_roots=(root.resolve(),),
    )


@pytest.mark.security
@pytest.mark.anyio
async def test_binary_secret_and_executable_patterns_are_excluded_without_running_hooks(
    tmp_path: Path,
) -> None:
    root, commit, marker = repository_with_untrusted_content(tmp_path)
    result = await current(root, commit).scan()

    assert result.items == ()
    assert not marker.exists()


@pytest.mark.security
@pytest.mark.anyio
async def test_forged_path_or_commit_provenance_is_denied(tmp_path: Path) -> None:
    root, commit, _ = repository_with_untrusted_content(tmp_path)
    connector = current(root, commit)
    item = SourceItem(
        source_id=connector.source_id,
        external_id=f"{commit}:../outside.txt",
        locator="../outside.txt",
        name="outside.txt",
        metadata={"commit": commit, "path": "../outside.txt", "object_id": "0" * 40},
    )

    with pytest.raises(GitPathError):
        await connector.acquire(item)
