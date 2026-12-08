"""Version-pinned Docling adapter with explicit OCR selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ragcore.ingestion.parsing import (
    CanonicalArtifact,
    CanonicalBlock,
    ExtractionReport,
    ParseRequest,
    ParserFailureError,
)

DOCling_PINNED_MINOR = (2, 117)
_RICH_MEDIA_TYPES = frozenset(
    {
        "application/pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "text/html",
    }
)


class PinnedDoclingError(ParserFailureError):
    """Raised when Docling is unavailable or outside the pinned minor version."""


@dataclass(frozen=True, slots=True)
class DoclingConversion:
    blocks: tuple[CanonicalBlock, ...]
    warnings: tuple[str, ...] = ()


class DoclingBackend(Protocol):
    version: str

    async def convert(
        self, content: bytes, *, enable_ocr: bool
    ) -> DoclingConversion: ...


class DoclingParser:
    """Adapt a pinned Docling runtime without allowing it to publish directly."""

    parser_name = "docling"

    def __init__(self, backend: DoclingBackend) -> None:
        self._backend = backend
        parts = backend.version.split(".")
        try:
            version_minor = (int(parts[0]), int(parts[1]))
        except (IndexError, ValueError) as error:
            raise PinnedDoclingError("Docling backend version is malformed") from error
        if version_minor != DOCling_PINNED_MINOR:
            raise PinnedDoclingError(
                "Docling backend is outside the pinned 2.48 adapter range"
            )
        self.parser_version = backend.version

    def supports(self, request: ParseRequest) -> bool:
        return request.media_type in _RICH_MEDIA_TYPES

    async def parse(self, request: ParseRequest) -> CanonicalArtifact:
        use_ocr = request.ocr_required and not request.text_layer_present
        try:
            conversion = await self._backend.convert(
                request.content, enable_ocr=use_ocr
            )
        except PinnedDoclingError:
            raise
        except Exception as error:
            raise ParserFailureError("Docling conversion failed") from error
        return CanonicalArtifact(
            document_version_id=request.document_version_id,
            source_fingerprint=request.source_fingerprint,
            blocks=conversion.blocks,
            extraction_report=ExtractionReport(
                parser_name=self.parser_name,
                parser_version=self.parser_version,
                normalizer_profile="docling-v1",
                ocr_used=use_ocr,
                warnings=conversion.warnings,
            ),
        )


__all__ = [
    "DOCling_PINNED_MINOR",
    "DoclingConversion",
    "DoclingParser",
    "PinnedDoclingError",
]
