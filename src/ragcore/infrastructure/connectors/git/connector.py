"""Read-only Git connector using pinned local object database reads only.

The pinned ref, the object ids and the blob contents are all treated as
untrusted; so is the ``checkout_root`` itself. A well-formed absolute path is
not the same thing as a path an operator intended RAGcore to read, so the root
must additionally be inside the deployment's configured ``allowed_roots`` --
re-checked, both sides fully resolved, at the start of every operation that
reaches the repository, rather than once at construction.
"""

from __future__ import annotations

import asyncio
import hashlib
import mimetypes
import os
import re
import shutil
import stat
import subprocess
from collections.abc import AsyncIterator, Iterator, Sequence
from pathlib import Path, PurePosixPath
from typing import Final
from uuid import UUID

from ragcore.application.sources import SourceConnector
from ragcore.domain.sources import (
    Acquisition,
    GitSourceConfig,
    ScanResult,
    SourceCursor,
    SourceFingerprint,
    SourceItem,
    SourceRootError,
    SourceValidationError,
    resolve_within_allowed_roots,
)

_DEFAULT_MAX_ITEMS: Final = 256
_DEFAULT_MAX_FILE_BYTES: Final = 5 * 1024 * 1024
_READ_CHUNK_BYTES: Final = 1024 * 1024
_COMMIT_PATTERN = re.compile(r"[0-9a-fA-F]{40,64}\Z")
_OBJECT_PATTERN = re.compile(r"[0-9a-fA-F]{40,64}\Z")
_SECRET_PATH = re.compile(
    r"(?:^|/)(?:\.env(?:\..*)?|id_rsa(?:\..*)?|credentials(?:\..*)?|secrets?(?:\..*)?|.*\.(?:pem|key|p12))\Z",
    re.IGNORECASE,
)
_SECRET_CONTENT = re.compile(
    rb"(?:-----BEGIN [^-]* PRIVATE KEY-----|AKIA[0-9A-Z]{16}|"
    rb"(?:password|passwd|secret|token|api[_-]?key)\s*[:=]\s*\S+)",
    re.IGNORECASE,
)
_LANGUAGES: Final[dict[str, str]] = {
    ".c": "c",
    ".cpp": "cpp",
    ".cs": "csharp",
    ".go": "go",
    ".h": "c",
    ".hpp": "cpp",
    ".java": "java",
    ".js": "javascript",
    ".jsx": "javascript",
    ".json": "json",
    ".md": "markdown",
    ".php": "php",
    ".py": "python",
    ".rb": "ruby",
    ".rs": "rust",
    ".sh": "shell",
    ".sql": "sql",
    ".toml": "toml",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".xml": "xml",
    ".yaml": "yaml",
    ".yml": "yaml",
}


class GitConnectorError(RuntimeError):
    """Base error for failed or unsafe Git connector operations."""


class GitPathError(GitConnectorError):
    """Raised when a repository path is not a safe relative path."""


class GitConnector(SourceConnector):
    """Read blobs from a pinned local commit without checkout or execution."""

    def __init__(
        self,
        source_id: UUID,
        config: GitSourceConfig,
        *,
        allowed_roots: Sequence[Path],
        max_items: int = _DEFAULT_MAX_ITEMS,
        max_file_bytes: int = _DEFAULT_MAX_FILE_BYTES,
        command_timeout_seconds: float = 10.0,
    ) -> None:
        if not isinstance(source_id, UUID):
            raise ValueError("source_id must be a UUID")
        if max_items < 1 or max_file_bytes < 1:
            raise ValueError("Git connector limits must be positive")
        if command_timeout_seconds <= 0:
            raise ValueError("command_timeout_seconds must be positive")
        self.source_id = source_id
        self.config = config
        # The checkout root is an operator-supplied *server-side* path this
        # connector runs git against, so it is exactly the same exposure a
        # folder root is and answers to the same allowlist. Required, so no
        # call site can construct a connector that skips the check.
        self.allowed_roots = tuple(allowed_roots)
        self.max_items = max_items
        self.max_file_bytes = max_file_bytes
        self.command_timeout_seconds = command_timeout_seconds

    async def scan(self, cursor: SourceCursor | None = None) -> ScanResult:
        """List allowlisted text blobs from the configured pinned commit."""

        commit = await asyncio.to_thread(self._resolve_commit)
        cursor_path = self._cursor_path(cursor, commit)
        items: list[SourceItem] = []
        has_more = False
        for mode, entry_type, object_id, path in await asyncio.to_thread(
            lambda: tuple(self._tree_entries(commit))
        ):
            if entry_type != "blob" or self._is_executable(mode) or self._secret_path(path):
                continue
            if cursor_path is not None and path <= cursor_path:
                continue
            if len(items) >= self.max_items:
                has_more = True
                break
            item = await asyncio.to_thread(self._item, commit, mode, object_id, path)
            if item is not None:
                items.append(item)
        next_cursor = SourceCursor(items[-1].external_id) if has_more and items else None
        return ScanResult(
            tuple(items),
            next_cursor,
            complete=not has_more and cursor_path is None,
        )

    async def acquire(self, item: SourceItem) -> Acquisition:
        """Acquire one pinned blob as bytes, never executing repository content."""

        if item.source_id != self.source_id:
            raise SourceValidationError("source item belongs to another source")
        commit = await asyncio.to_thread(self._resolve_commit)
        path = self._item_path(item, commit)
        object_id = await asyncio.to_thread(self._resolve_object, commit, path)
        expected_object = item.metadata.get("object_id")
        if expected_object != object_id:
            raise GitConnectorError("Git item provenance changed")
        content = await asyncio.to_thread(self._blob_bytes, object_id)
        fingerprint = SourceFingerprint(
            item.metadata.get("sha256", hashlib.sha256(content).hexdigest())
        )

        async def stream() -> AsyncIterator[bytes]:
            for offset in range(0, len(content), _READ_CHUNK_BYTES):
                yield content[offset : offset + _READ_CHUNK_BYTES]

        return Acquisition(
            stream=stream(),
            source_item=item,
            fingerprint=fingerprint,
            media_type=item.media_type,
            original_name=item.name,
            size_bytes=len(content),
        )

    def fingerprint(self, item: SourceItem) -> SourceFingerprint:
        """Return the content SHA-256 captured for the pinned blob."""

        if item.source_id != self.source_id:
            raise SourceValidationError("source item belongs to another source")
        stored = item.metadata.get("sha256")
        if stored is not None:
            return SourceFingerprint(stored)
        commit = self._resolve_commit()
        path = self._item_path(item, commit)
        object_id = self._resolve_object(commit, path)
        return SourceFingerprint(hashlib.sha256(self._blob_bytes(object_id)).hexdigest())

    def should_acquire(self, item: SourceItem, known_fingerprint: SourceFingerprint | None) -> bool:
        """Return false when an incremental scan has the same content hash."""

        return known_fingerprint is None or self.fingerprint(item).value != known_fingerprint.value

    def _item(self, commit: str, mode: str, object_id: str, path: str) -> SourceItem | None:
        if not self._safe_path(path) or self._is_executable(mode):
            return None
        content = self._blob_bytes(object_id)
        if not self._is_text(content) or _SECRET_CONTENT.search(content):
            return None
        language = self._language(path)
        suffix = PurePosixPath(path).suffix.lower()
        media_type = mimetypes.guess_type(path)[0] or ("text/plain" if language else None)
        return SourceItem(
            source_id=self.source_id,
            external_id=f"{commit}:{path}",
            locator=path,
            name=PurePosixPath(path).name,
            media_type=media_type,
            size_bytes=len(content),
            modified_at=None,
            metadata={
                "commit": commit,
                "language": language or "text",
                "object_id": object_id,
                "path": path,
                "repository": self.config.repository,
                "sha256": hashlib.sha256(content).hexdigest(),
                "suffix": suffix,
            },
        )

    def _tree_entries(self, commit: str) -> Iterator[tuple[str, str, str, str]]:
        raw = self._git("ls-tree", "-r", "-z", "--full-tree", commit)
        for entry in raw.split(b"\0"):
            if not entry:
                continue
            try:
                header, raw_path = entry.split(b"\t", 1)
                mode, entry_type, object_id = header.decode("ascii").split(" ")
                path = raw_path.decode("utf-8")
            except (UnicodeDecodeError, ValueError) as error:
                raise GitConnectorError("Git tree contains an invalid entry") from error
            if not self._safe_path(path):
                raise GitPathError("Git tree contains an unsafe path")
            if not _OBJECT_PATTERN.fullmatch(object_id):
                raise GitConnectorError("Git tree contains an invalid object id")
            yield mode, entry_type, object_id, path

    def _resolve_commit(self) -> str:
        self._assert_checkout_root()
        ref = f"{self.config.pinned_ref}^{{commit}}"
        resolved = self._git("rev-parse", "--verify", "--end-of-options", ref)
        commit = resolved.decode("ascii").strip().lower()
        if _COMMIT_PATTERN.fullmatch(commit) is None:
            raise GitConnectorError("Git ref did not resolve to a commit")
        return commit

    def _resolve_object(self, commit: str, path: str) -> str:
        resolved = self._git("rev-parse", "--verify", "--end-of-options", f"{commit}:{path}")
        object_id = resolved.decode("ascii").strip().lower()
        if _OBJECT_PATTERN.fullmatch(object_id) is None:
            raise GitConnectorError("Git path did not resolve to a blob")
        object_type = self._git("cat-file", "-t", object_id).decode("ascii").strip()
        if object_type != "blob":
            raise GitConnectorError("Git path is not a blob")
        return object_id

    def _blob_bytes(self, object_id: str) -> bytes:
        size_raw = self._git("cat-file", "-s", object_id)
        try:
            size = int(size_raw.decode("ascii").strip())
        except (UnicodeDecodeError, ValueError) as error:
            raise GitConnectorError("Git object size is invalid") from error
        if size > self.max_file_bytes:
            raise GitConnectorError("Git blob exceeds the configured size limit")
        content = self._git("cat-file", "blob", object_id)
        if len(content) != size:
            raise GitConnectorError("Git blob size changed during read")
        return content

    def _git(self, *arguments: str) -> bytes:
        git_executable = shutil.which("git")
        if git_executable is None:
            raise GitConnectorError("Git command was unavailable")
        environment = {
            "PATH": os.environ.get("PATH", ""),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_NOGLOBAL": "1",
            "GIT_OPTIONAL_LOCKS": "0",
            "GIT_TERMINAL_PROMPT": "0",
        }
        try:
            result = subprocess.run(  # noqa: S603 - shell=False and fixed executable
                [git_executable, *arguments],
                cwd=self.config.checkout_root,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                check=False,
                shell=False,
                timeout=self.command_timeout_seconds,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise GitConnectorError("Git command was unavailable or timed out") from error
        if result.returncode != 0:
            raise GitConnectorError("Git command failed")
        return result.stdout

    def _assert_checkout_root(self) -> None:
        root = self.config.checkout_root
        try:
            root_stat = root.lstat()
            resolved = root.resolve(strict=True)
        except OSError as error:
            raise GitConnectorError("Git checkout root is unavailable") from error
        if stat.S_ISLNK(root_stat.st_mode) or not stat.S_ISDIR(root_stat.st_mode):
            raise GitPathError("Git checkout root must be a regular directory")
        if resolved != root:
            raise GitPathError("Git checkout root must not resolve through a symlink")
        # ``_resolve_commit`` is the first thing scan, acquire and fingerprint
        # each do, so this runs before any git subprocess touches the
        # repository -- and it runs again on the next call, so the answer is
        # about the filesystem as it is now, not as it was at construction.
        try:
            resolve_within_allowed_roots(
                resolved, self.allowed_roots, field_name="Git checkout root"
            )
        except SourceRootError as error:
            raise GitPathError("Git checkout root is not an allowed source root") from error

    def _item_path(self, item: SourceItem, commit: str) -> str:
        path = item.locator
        if item.metadata.get("commit") != commit or item.metadata.get("path") != path:
            raise GitConnectorError("Git item provenance does not match the pinned commit")
        if not self._safe_path(path):
            raise GitPathError("Git item path is unsafe")
        return path

    @staticmethod
    def _safe_path(path: str) -> bool:
        candidate = PurePosixPath(path)
        return (
            bool(path)
            and not candidate.is_absolute()
            and "\\" not in path
            and not any(part in {"", ".", ".."} for part in candidate.parts)
        )

    @staticmethod
    def _secret_path(path: str) -> bool:
        return bool(_SECRET_PATH.search(path))

    @staticmethod
    def _is_executable(mode: str) -> bool:
        try:
            return bool(int(mode, 8) & stat.S_IXUSR)
        except ValueError:
            return True

    @staticmethod
    def _is_text(content: bytes) -> bool:
        if b"\0" in content[:8192]:
            return False
        try:
            content.decode("utf-8")
        except UnicodeDecodeError:
            return False
        return True

    @staticmethod
    def _language(path: str) -> str | None:
        return _LANGUAGES.get(PurePosixPath(path).suffix.lower())

    @staticmethod
    def _cursor_path(cursor: SourceCursor | None, commit: str) -> str | None:
        if cursor is None or not cursor.value:
            return None
        prefix = f"{commit}:"
        if not cursor.value.startswith(prefix):
            raise GitConnectorError("Git cursor does not match the pinned commit")
        path = cursor.value[len(prefix) :]
        if not GitConnector._safe_path(path):
            raise GitPathError("Git cursor path is unsafe")
        return path


ReadOnlyGitConnector = GitConnector

__all__ = ["GitConnector", "GitConnectorError", "GitPathError", "ReadOnlyGitConnector"]
