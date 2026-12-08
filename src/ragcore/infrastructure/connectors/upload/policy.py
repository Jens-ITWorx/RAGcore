"""Bounded and content-aware policy for user supplied uploads."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

from ragcore.infrastructure.parsers.docling_runtime import docling_available
from ragcore.infrastructure.parsers.text import CODE_SUFFIXES

DEFAULT_UPLOAD_MAX_BYTES = 50 * 1024 * 1024
_CHUNK_SIZE = 1024 * 1024
_SNIFF_SIZE = 4096

_TEXT_TYPES: dict[str, frozenset[str]] = {
    ".csv": frozenset({"text/csv"}),
    ".json": frozenset({"application/json"}),
    ".md": frozenset({"text/markdown", "text/plain"}),
    ".txt": frozenset({"text/plain"}),
    ".yaml": frozenset({"text/yaml", "text/plain"}),
    ".yml": frozenset({"text/yaml", "text/plain"}),
    ".toml": frozenset({"application/toml", "text/plain"}),
    ".log": frozenset({"text/x-log", "text/plain"}),
    # Source files ride the same UTF-8 policy; the parser router picks
    # CodeParser by suffix, so text/plain is the honest transport type.
    **{suffix: frozenset({"text/plain"}) for suffix in CODE_SUFFIXES},
}
# Rich types are only accepted when the Docling runtime that parses them is
# actually installed in this deployment -- accepting an upload the worker can
# never parse would be fake support.
_RICH_TYPES: dict[str, frozenset[str]] = {
    ".pdf": frozenset({"application/pdf"}),
    ".docx": frozenset({"application/vnd.openxmlformats-officedocument.wordprocessingml.document"}),
    ".pptx": frozenset(
        {"application/vnd.openxmlformats-officedocument.presentationml.presentation"}
    ),
    ".xlsx": frozenset({"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}),
    ".html": frozenset({"text/html"}),
}
_ZIP_CONTAINER_EXTENSIONS = frozenset({".docx", ".pptx", ".xlsx"})
_TEXT_EXTENSIONS = frozenset(_TEXT_TYPES) | {".html"}


def allowed_upload_types() -> dict[str, frozenset[str]]:
    """Extension -> accepted MIME types, honest about runtime parser support."""

    if docling_available():
        return {**_TEXT_TYPES, **_RICH_TYPES}
    return dict(_TEXT_TYPES)


class UploadReader(Protocol):
    async def read(self, size: int = -1) -> bytes: ...


class UploadPolicyError(ValueError):
    """Safe client-facing upload policy failure."""

    def __init__(self, code: str, detail: str, *, status: int) -> None:
        super().__init__(detail)
        self.code = code
        self.status = status
        self.detail = detail


@dataclass(frozen=True, slots=True)
class UploadMetadata:
    """Validated metadata needed before consuming the upload stream."""

    filename: str
    media_type: str
    content_length: int
    extension: str


class UploadPolicy:
    """Enforce conservative extension, MIME and bounded-stream rules."""

    def __init__(self, *, max_bytes: int = DEFAULT_UPLOAD_MAX_BYTES) -> None:
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self.max_bytes = max_bytes

    def validate_metadata(
        self,
        filename: str | None,
        content_type: str | None,
        content_length: int | None,
    ) -> UploadMetadata:
        if not filename or "\x00" in filename or "/" in filename or "\\" in filename:
            raise UploadPolicyError(
                "INVALID_UPLOAD",
                "The upload filename is invalid.",
                status=400,
            )
        if filename in {".", ".."} or ".." in filename.split("."):
            raise UploadPolicyError(
                "INVALID_UPLOAD",
                "The upload filename is invalid.",
                status=400,
            )
        if len(filename) > 255:
            raise UploadPolicyError(
                "INVALID_UPLOAD",
                "The upload filename is too long.",
                status=400,
            )
        if content_length is None or content_length < 0:
            raise UploadPolicyError(
                "INVALID_UPLOAD",
                "The upload content length is required.",
                status=400,
            )
        if content_length > self.max_bytes:
            raise UploadPolicyError(
                "UPLOAD_TOO_LARGE",
                "The upload exceeds the maximum allowed size.",
                status=413,
            )
        media_type = (content_type or "").split(";", 1)[0].strip().lower()
        extension = self._extension(filename)
        allowed_types = allowed_upload_types()
        if not media_type or extension not in allowed_types:
            raise UploadPolicyError(
                "UNSUPPORTED_MEDIA_TYPE",
                "The upload media type is not supported.",
                status=415,
            )
        if media_type not in allowed_types[extension]:
            raise UploadPolicyError(
                "UNSUPPORTED_MEDIA_TYPE",
                "The upload media type does not match its filename.",
                status=415,
            )
        return UploadMetadata(filename, media_type, content_length, extension)

    async def prepare(self, upload: UploadReader, metadata: UploadMetadata) -> AsyncIterator[bytes]:
        """Validate the prefix before handing any stream to blob storage."""

        first = await upload.read(min(_SNIFF_SIZE, metadata.content_length))
        if not isinstance(first, bytes):
            raise UploadPolicyError("INVALID_UPLOAD", "The upload stream is invalid.", status=400)
        self.validate_prefix(metadata.extension, first)
        return self._stream_from_first(upload, metadata, first)

    async def stream(self, upload: UploadReader, metadata: UploadMetadata) -> AsyncIterator[bytes]:
        """Yield at most the declared number of bytes and verify its prefix."""

        stream = await self.prepare(upload, metadata)
        async for chunk in stream:
            yield chunk

    async def _stream_from_first(
        self, upload: UploadReader, metadata: UploadMetadata, first: bytes
    ) -> AsyncIterator[bytes]:
        total = len(first)
        if total:
            yield first
        while total < metadata.content_length:
            chunk = await upload.read(min(_CHUNK_SIZE, metadata.content_length - total))
            if not isinstance(chunk, bytes):
                raise UploadPolicyError(
                    "INVALID_UPLOAD", "The upload stream is invalid.", status=400
                )
            if not chunk:
                raise UploadPolicyError(
                    "INVALID_CONTENT_LENGTH",
                    "The upload content length does not match its body.",
                    status=400,
                )
            total += len(chunk)
            if total > metadata.content_length:
                raise UploadPolicyError(
                    "INVALID_CONTENT_LENGTH",
                    "The upload content length does not match its body.",
                    status=400,
                )
            yield chunk
        extra = await upload.read(1)
        if extra:
            raise UploadPolicyError(
                "UPLOAD_TOO_LARGE",
                "The upload exceeds the maximum allowed size.",
                status=413,
            )

    @staticmethod
    def validate_prefix(extension: str, prefix: bytes) -> None:
        if extension == ".pdf" and not prefix.startswith(b"%PDF-"):
            raise UploadPolicyError(
                "UNSUPPORTED_MEDIA_TYPE",
                "The upload content does not match its media type.",
                status=415,
            )
        if extension in _ZIP_CONTAINER_EXTENSIONS and not prefix.startswith(b"PK\x03\x04"):
            raise UploadPolicyError(
                "UNSUPPORTED_MEDIA_TYPE",
                "The upload content does not match its media type.",
                status=415,
            )
        if extension in _TEXT_EXTENSIONS and b"\x00" in prefix:
            raise UploadPolicyError(
                "UNSUPPORTED_MEDIA_TYPE",
                "The upload content does not match its media type.",
                status=415,
            )

    @staticmethod
    def _extension(filename: str) -> str:
        dot = filename.rfind(".")
        return filename[dot:].lower() if dot > 0 else ""


__all__ = [
    "DEFAULT_UPLOAD_MAX_BYTES",
    "UploadMetadata",
    "UploadPolicy",
    "UploadPolicyError",
    "UploadReader",
    "allowed_upload_types",
]
