"""Immutable canonical parsing values and typed parser failures."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from uuid import UUID

from ragcore.domain.sources import SourceFingerprint


class CanonicalBlockKind(StrEnum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST = "list"
    TABLE = "table"
    CODE = "code"
    FORMULA = "formula"
    CAPTION = "caption"
    PAGE_BREAK = "page_break"
    ASSET_REFERENCE = "asset_reference"


class ParserError(RuntimeError):
    """Base error for a content parser boundary."""


class ParserFailureError(ParserError):
    """Raised when parsing fails before an artifact can be published."""


class ParserTimeoutError(ParserError):
    """Raised when a parser exceeds its bounded execution time."""


class UnsupportedParserError(ParserError):
    """Raised when no safe parser handles the acquired media type."""


@dataclass(frozen=True, slots=True)
class ParseRequest:
    """Bounded bytes and immutable provenance supplied to a parser."""

    document_version_id: UUID
    source_fingerprint: SourceFingerprint
    content: bytes
    media_type: str
    original_name: str
    ocr_required: bool = False
    text_layer_present: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.document_version_id, UUID):
            raise ValueError("document_version_id must be a UUID")
        if not isinstance(self.content, bytes):
            raise TypeError("content must be bytes")
        for value, name, maximum in (
            (self.media_type, "media_type", 128),
            (self.original_name, "original_name", 255),
        ):
            if (
                not isinstance(value, str)
                or not value
                or len(value) > maximum
                or "\x00" in value
            ):
                raise ValueError(f"{name} must be non-empty, bounded and NUL-free")


@dataclass(frozen=True, slots=True)
class CanonicalBlock:
    """One stable canonical structure block with source line/page location."""

    kind: CanonicalBlockKind
    structure_path: str
    content: str
    source_location: Mapping[str, int | str]
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.structure_path or not self.structure_path.startswith("/"):
            raise ValueError("structure_path must be an absolute canonical path")
        if not isinstance(self.content, str):
            raise TypeError("block content must be text")
        if not isinstance(self.source_location, Mapping):
            raise TypeError("source_location must be a mapping")

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "structure_path": self.structure_path,
            "content": self.content,
            "source_location": dict(self.source_location),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class ExtractionReport:
    """Versioned parser outcome and non-secret warnings."""

    parser_name: str
    parser_version: str
    normalizer_profile: str
    ocr_used: bool
    warnings: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "parser_name": self.parser_name,
            "parser_version": self.parser_version,
            "normalizer_profile": self.normalizer_profile,
            "ocr_used": self.ocr_used,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class CanonicalArtifact:
    """Immutable canonical artifact with source fingerprint and extraction report."""

    document_version_id: UUID
    source_fingerprint: SourceFingerprint
    blocks: tuple[CanonicalBlock, ...]
    extraction_report: ExtractionReport

    def as_dict(self) -> dict[str, object]:
        return {
            "document_version_id": str(self.document_version_id),
            "source_fingerprint": self.source_fingerprint.value,
            "blocks": [block.as_dict() for block in self.blocks],
            "extraction_report": self.extraction_report.as_dict(),
        }

    def canonical_json(self) -> bytes:
        """Return deterministic UTF-8 JSON for the immutable canonical representation."""

        return json.dumps(
            self.as_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")

    def content_hash(self) -> str:
        return hashlib.sha256(self.canonical_json()).hexdigest()


__all__ = [
    "CanonicalArtifact",
    "CanonicalBlock",
    "CanonicalBlockKind",
    "ExtractionReport",
    "ParseRequest",
    "ParserError",
    "ParserFailureError",
    "ParserTimeoutError",
    "UnsupportedParserError",
]
