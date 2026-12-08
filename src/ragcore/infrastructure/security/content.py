"""Fail-closed MIME and archive security classification.

``ContentSecurityGateService`` is the parser boundary of normal ingestion:
the worker runs every acquired blob through it before any parser sees the
bytes. It does not duplicate the upload API's request-time policy (filename,
extension, declared MIME, size, magic prefix); it adds what only the full
content can tell -- MIME sniffing against the declared type, malformed or
NUL-laden "text", and bounded inspection of ZIP/GZIP/TAR containers
(including the ZIP-based Office formats) against zip-bomb style depth, ratio
and size attacks -- and it quarantines fail-closed.

``production_content_security_policy()`` derives its allowed media types and
extension mapping from the *same* upload-type table the upload API enforces,
so the gate can never silently reject a type the product accepts (or accept
one it does not).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import mimetypes
import tarfile
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from ragcore.application.security import (
    ContentSecurityRequest,
    QuarantineReason,
    SecurityDecision,
    SecurityDisposition,
)
from ragcore.application.security.ports import SecurityAuditPort
from ragcore.domain.audit import AuditEventType
from ragcore.infrastructure.connectors.upload.policy import allowed_upload_types

_DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_PPTX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
_XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
_OFFICE_CONTAINERS: dict[str, tuple[str, str]] = {
    # extension -> (mime, required member prefix inside the ZIP container)
    ".docx": (_DOCX_MIME, "word/"),
    ".pptx": (_PPTX_MIME, "ppt/"),
    ".xlsx": (_XLSX_MIME, "xl/"),
}
_DEFAULT_ALLOWED = frozenset(
    {
        "application/gzip",
        "application/json",
        "application/pdf",
        "application/zip",
        "application/x-tar",
        "text/csv",
        "text/markdown",
        "text/plain",
        _DOCX_MIME,
    }
)
_DEFAULT_EXTENSION_MIMES: dict[str, frozenset[str]] = {
    ".csv": frozenset({"text/csv"}),
    ".docx": frozenset({_DOCX_MIME}),
    ".json": frozenset({"application/json"}),
    ".md": frozenset({"text/markdown", "text/plain"}),
    ".pdf": frozenset({"application/pdf"}),
    ".txt": frozenset({"text/plain"}),
    ".gz": frozenset({"application/gzip"}),
    ".zip": frozenset({"application/zip"}),
    ".tar": frozenset({"application/x-tar"}),
}
_ARCHIVE_MIMES = frozenset(
    {"application/gzip", "application/zip", "application/x-tar", _DOCX_MIME, _PPTX_MIME, _XLSX_MIME}
)
_TEXT_EQUIVALENTS = frozenset({"text/plain", "text/markdown"})


@dataclass(frozen=True, slots=True)
class ContentSecurityPolicy:
    """Bounded content and archive policy with conservative defaults."""

    max_bytes: int = 50 * 1024 * 1024
    max_archive_depth: int = 3
    max_archive_members: int = 10_000
    max_archive_ratio: float = 100.0
    max_archive_uncompressed_bytes: int = 200 * 1024 * 1024
    allowed_media_types: frozenset[str] = _DEFAULT_ALLOWED
    extension_media_types: Mapping[str, frozenset[str]] = field(
        default_factory=lambda: dict(_DEFAULT_EXTENSION_MIMES)
    )

    def __post_init__(self) -> None:
        if self.max_bytes < 1 or self.max_archive_depth < 0 or self.max_archive_members < 1:
            raise ValueError("content security limits must be positive")
        if self.max_archive_ratio <= 0 or self.max_archive_uncompressed_bytes < 1:
            raise ValueError("archive security limits must be positive")
        if not self.allowed_media_types:
            raise ValueError("at least one media type must be allowed")


def production_content_security_policy(
    *, max_bytes: int = 50 * 1024 * 1024
) -> ContentSecurityPolicy:
    """The gate policy normal ingestion runs with: exactly the extension/MIME
    table the upload API accepts (rich types only when Docling is installed),
    so the two halves of the boundary can never disagree."""

    upload_types = allowed_upload_types()
    allowed = frozenset(mime for mimes in upload_types.values() for mime in mimes)
    return ContentSecurityPolicy(
        max_bytes=max_bytes,
        allowed_media_types=allowed,
        extension_media_types=dict(upload_types),
    )


class ContentSecurityGateService:
    """Inspect acquired bytes; quarantine fail-closed; audit every quarantine."""

    def __init__(
        self,
        audit: SecurityAuditPort,
        *,
        policy: ContentSecurityPolicy | None = None,
    ) -> None:
        self._audit = audit
        self._policy = policy or ContentSecurityPolicy()

    async def inspect(self, request: ContentSecurityRequest) -> SecurityDecision:
        decision = self._classify(request)
        if decision.is_quarantined:
            await self._audit.record(
                workspace_id=request.workspace_id,
                event_type=AuditEventType.SECURITY_FAILURE,
                trace_id=request.trace_id,
                correlation_id=request.correlation_id,
                resource_type="content_security",
                resource_id=request.source_id,
                details={
                    "decision": decision.disposition.value,
                    "reason": decision.reason.value if decision.reason else "accepted",
                    "declared_media_type": request.declared_media_type,
                    "detected_media_type": decision.detected_media_type or "unknown",
                    "size_bytes": decision.size_bytes,
                    "sha256": decision.sha256,
                },
            )
        return decision

    def _classify(self, request: ContentSecurityRequest) -> SecurityDecision:
        content = request.content
        digest = hashlib.sha256(content).hexdigest()
        declared = request.declared_media_type.split(";", 1)[0].strip().lower()
        detected = self._sniff_media_type(content, request.original_name, declared)
        reason: QuarantineReason | None = None
        if len(content) > self._policy.max_bytes:
            reason = QuarantineReason.SIZE_LIMIT
        elif declared not in self._policy.allowed_media_types:
            reason = QuarantineReason.DISALLOWED_MEDIA_TYPE
        elif not self._mime_matches(declared, detected, request.original_name):
            reason = QuarantineReason.MIME_MISMATCH
        elif detected in _ARCHIVE_MIMES or self._looks_like_archive(content):
            reason = self._archive_reason(content, detected, request.original_name)
        disposition = SecurityDisposition.QUARANTINED if reason else SecurityDisposition.ACCEPTED
        return SecurityDecision(
            disposition=disposition,
            reason=reason,
            detected_media_type=detected,
            size_bytes=len(content),
            sha256=digest,
            _safe_content=content if reason is None else None,
        )

    def _sniff_media_type(self, content: bytes, name: str, declared: str = "") -> str | None:
        extension = self._extension(name)
        if content.startswith(b"%PDF-"):
            return "application/pdf"
        if content.startswith(b"PK\x03\x04"):
            container = _OFFICE_CONTAINERS.get(extension)
            if container is not None and self._is_office_container(content, container[1]):
                return container[0]
            return "application/zip"
        if content.startswith(b"\x1f\x8b"):
            return "application/gzip"
        if self._is_tar(content):
            return "application/x-tar"
        if b"\x00" in content[:8192]:
            return "application/octet-stream"
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            return "application/octet-stream"
        if extension == ".json":
            try:
                json.loads(text)
            except (json.JSONDecodeError, UnicodeDecodeError):
                return "text/plain"
            return "application/json"
        extension_types = self._policy.extension_media_types.get(extension)
        if extension_types is not None:
            # Valid text whose extension the policy knows: the declared type is
            # the honest detection when it is one the extension allows (a
            # ``.py`` declared text/plain, a ``.html`` declared text/html);
            # otherwise fall back to the extension's primary type so the
            # mismatch check can reject it.
            if declared in extension_types:
                return declared
            return sorted(extension_types)[0]
        return mimetypes.guess_type(name)[0] or "text/plain"

    def _mime_matches(self, declared: str, detected: str | None, name: str) -> bool:
        extension = self._extension(name)
        extension_types = self._policy.extension_media_types.get(extension)
        if extension_types is not None and declared not in extension_types:
            return False
        if detected is None:
            return False
        if declared == detected:
            return True
        return {declared, detected} <= _TEXT_EQUIVALENTS

    def _archive_reason(
        self, content: bytes, detected: str | None, name: str
    ) -> QuarantineReason | None:
        try:
            return self._inspect_archive(content, detected, name, depth=1)
        except (OSError, EOFError, RuntimeError, ValueError, tarfile.TarError, zipfile.BadZipFile):
            return QuarantineReason.ARCHIVE_INVALID

    def _inspect_archive(
        self, content: bytes, media_type: str | None, name: str, *, depth: int
    ) -> QuarantineReason | None:
        if depth > self._policy.max_archive_depth:
            return QuarantineReason.ARCHIVE_DEPTH_LIMIT
        if media_type == "application/gzip" or content.startswith(b"\x1f\x8b"):
            compressed = max(len(content), 1)
            with gzip.GzipFile(fileobj=io.BytesIO(content)) as handle:
                expanded = handle.read(self._policy.max_archive_uncompressed_bytes + 1)
            if len(expanded) > self._policy.max_archive_uncompressed_bytes:
                return QuarantineReason.ARCHIVE_SIZE_LIMIT
            if len(expanded) / compressed > self._policy.max_archive_ratio:
                return QuarantineReason.ARCHIVE_RATIO_LIMIT
            return None
        if media_type in {
            "application/zip",
            _DOCX_MIME,
            _PPTX_MIME,
            _XLSX_MIME,
        } or content.startswith(b"PK\x03\x04"):
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                if len(archive.infolist()) > self._policy.max_archive_members:
                    return QuarantineReason.ARCHIVE_SIZE_LIMIT
                total_size = 0
                total_compressed = 0
                nested: list[tuple[bytes, str]] = []
                for info in archive.infolist():
                    if not self._safe_archive_name(info.filename) or self._zip_symlink(info):
                        return QuarantineReason.ARCHIVE_INVALID
                    total_size += info.file_size
                    total_compressed += info.compress_size
                    if total_size > self._policy.max_archive_uncompressed_bytes:
                        return QuarantineReason.ARCHIVE_SIZE_LIMIT
                    if info.compress_size == 0 and info.file_size:
                        return QuarantineReason.ARCHIVE_RATIO_LIMIT
                    if (
                        info.compress_size
                        and info.file_size / info.compress_size > self._policy.max_archive_ratio
                    ):
                        return QuarantineReason.ARCHIVE_RATIO_LIMIT
                    if self._archive_member(info.filename):
                        with archive.open(info) as handle:
                            nested.append(
                                (
                                    handle.read(self._policy.max_archive_uncompressed_bytes + 1),
                                    info.filename,
                                )
                            )
                if (
                    total_compressed
                    and total_size / total_compressed > self._policy.max_archive_ratio
                ):
                    return QuarantineReason.ARCHIVE_RATIO_LIMIT
                if total_size > self._policy.max_archive_uncompressed_bytes:
                    return QuarantineReason.ARCHIVE_SIZE_LIMIT
                for nested_content, nested_name in nested:
                    if len(nested_content) > self._policy.max_archive_uncompressed_bytes:
                        return QuarantineReason.ARCHIVE_SIZE_LIMIT
                    nested_type = self._sniff_media_type(nested_content, nested_name)
                    nested_reason = self._inspect_archive(
                        nested_content, nested_type, nested_name, depth=depth + 1
                    )
                    if nested_reason:
                        return nested_reason
            return None
        if media_type == "application/x-tar" or self._is_tar(content):
            with tarfile.open(fileobj=io.BytesIO(content), mode="r:*") as archive:
                total_size = 0
                tar_nested: list[tuple[bytes, str]] = []
                for tar_info in archive.getmembers():
                    if not self._safe_archive_name(tar_info.name) or not tar_info.isreg():
                        return QuarantineReason.ARCHIVE_INVALID
                    total_size += tar_info.size
                    if total_size > self._policy.max_archive_uncompressed_bytes:
                        return QuarantineReason.ARCHIVE_SIZE_LIMIT
                    if self._archive_member(tar_info.name):
                        member = archive.extractfile(tar_info)
                        if member is None:
                            return QuarantineReason.ARCHIVE_INVALID
                        tar_nested.append(
                            (
                                member.read(self._policy.max_archive_uncompressed_bytes + 1),
                                tar_info.name,
                            )
                        )
                if total_size / max(len(content), 1) > self._policy.max_archive_ratio:
                    return QuarantineReason.ARCHIVE_RATIO_LIMIT
                for nested_content, nested_name in tar_nested:
                    if len(nested_content) > self._policy.max_archive_uncompressed_bytes:
                        return QuarantineReason.ARCHIVE_SIZE_LIMIT
                    nested_type = self._sniff_media_type(nested_content, nested_name)
                    nested_reason = self._inspect_archive(
                        nested_content, nested_type, nested_name, depth=depth + 1
                    )
                    if nested_reason:
                        return nested_reason
            return None
        return None

    @staticmethod
    def _extension(name: str) -> str:
        return PurePosixPath(name).suffix.lower()

    @staticmethod
    def _safe_archive_name(name: str) -> bool:
        path = PurePosixPath(name)
        return (
            bool(name)
            and not path.is_absolute()
            and "\\" not in name
            and not any(part in {"", ".", ".."} for part in path.parts)
        )

    @staticmethod
    def _zip_symlink(info: zipfile.ZipInfo) -> bool:
        return (info.external_attr >> 16) & 0o170000 == 0o120000

    @staticmethod
    def _archive_member(name: str) -> bool:
        return PurePosixPath(name).suffix.lower() in {
            ".gz",
            ".tgz",
            ".tar",
            ".zip",
            ".docx",
            ".pptx",
            ".xlsx",
        }

    @staticmethod
    def _looks_like_archive(content: bytes) -> bool:
        return content.startswith((b"PK\x03\x04", b"\x1f\x8b"))

    @staticmethod
    def _is_tar(content: bytes) -> bool:
        if len(content) < 512:
            return False
        return content[257:262] == b"ustar"

    @staticmethod
    def _is_office_container(content: bytes, member_prefix: str) -> bool:
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                names = set(archive.namelist())
        except zipfile.BadZipFile:
            return False
        return "[Content_Types].xml" in names and any(
            name.startswith(member_prefix) for name in names
        )


__all__ = [
    "ContentSecurityGateService",
    "ContentSecurityPolicy",
    "production_content_security_policy",
]
