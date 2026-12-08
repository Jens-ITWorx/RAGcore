"""Deterministic Markdown/text/code parser with source line locations."""

from __future__ import annotations

import re
from pathlib import PurePosixPath

from ragcore.ingestion.parsing import (
    CanonicalArtifact,
    CanonicalBlock,
    CanonicalBlockKind,
    ExtractionReport,
    ParseRequest,
    ParserFailureError,
)

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_LIST = re.compile(r"^(?:[-*+]\s+|\d+[.)]\s+)")
_TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
CODE_SUFFIXES = frozenset(
    {
        ".c",
        ".cpp",
        ".cs",
        ".go",
        ".h",
        ".hpp",
        ".java",
        ".js",
        ".jsx",
        ".php",
        ".py",
        ".rb",
        ".rs",
        ".sh",
        ".sql",
        ".ts",
        ".tsx",
    }
)
_TEXT_MEDIA_TYPES = frozenset(
    {
        "application/json",
        "text/csv",
        "text/markdown",
        "text/plain",
        "text/yaml",
        "text/x-log",
        "application/toml",
    }
)


class TextParser:
    """Parse safe text and Markdown without executing embedded content."""

    parser_name = "text-parser"
    parser_version = "1"

    def supports(self, request: ParseRequest) -> bool:
        return request.media_type in _TEXT_MEDIA_TYPES and not self._is_code(request)

    async def parse(self, request: ParseRequest) -> CanonicalArtifact:
        try:
            text = request.content.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ParserFailureError("text content is not valid UTF-8") from error
        blocks = (
            self._markdown_blocks(text)
            if self._is_markdown(request)
            else self._plain_blocks(text)
        )
        return CanonicalArtifact(
            document_version_id=request.document_version_id,
            source_fingerprint=request.source_fingerprint,
            blocks=tuple(blocks),
            extraction_report=ExtractionReport(
                parser_name=self.parser_name,
                parser_version=self.parser_version,
                normalizer_profile="text-v1",
                ocr_used=False,
            ),
        )

    def _is_code(self, request: ParseRequest) -> bool:
        return PurePosixPath(request.original_name).suffix.lower() in CODE_SUFFIXES

    @staticmethod
    def _is_markdown(request: ParseRequest) -> bool:
        return (
            PurePosixPath(request.original_name).suffix.lower() == ".md"
            or request.media_type == "text/markdown"
        )

    def _plain_blocks(self, text: str) -> list[CanonicalBlock]:
        lines = text.splitlines()
        blocks: list[CanonicalBlock] = []
        current: list[str] = []
        start = 1
        for number, line in enumerate(lines, 1):
            if line.strip():
                if not current:
                    start = number
                current.append(line)
            elif current:
                blocks.append(
                    self._block(
                        CanonicalBlockKind.PARAGRAPH,
                        "\n".join(current),
                        start,
                        number - 1,
                        len(blocks),
                    )
                )
                current = []
        if current:
            blocks.append(
                self._block(
                    CanonicalBlockKind.PARAGRAPH,
                    "\n".join(current),
                    start,
                    len(lines),
                    len(blocks),
                )
            )
        return blocks

    def _markdown_blocks(self, text: str) -> list[CanonicalBlock]:
        lines = text.splitlines()
        blocks: list[CanonicalBlock] = []
        index = 0
        while index < len(lines):
            line = lines[index]
            if not line.strip():
                index += 1
                continue
            heading = _HEADING.match(line)
            if heading:
                blocks.append(
                    self._block(
                        CanonicalBlockKind.HEADING,
                        heading.group(2),
                        index + 1,
                        index + 1,
                        len(blocks),
                        {"level": str(len(heading.group(1)))},
                    )
                )
                index += 1
                continue
            if line.startswith("```") or line.startswith("~~~"):
                marker = line[:3]
                language = line[3:].strip()
                start = index + 1
                index += 1
                code: list[str] = []
                while index < len(lines) and not lines[index].startswith(marker):
                    code.append(lines[index])
                    index += 1
                end = min(index + 1, len(lines))
                if index < len(lines):
                    index += 1
                metadata = {"language": language} if language else {}
                blocks.append(
                    self._block(
                        CanonicalBlockKind.CODE,
                        "\n".join(code),
                        start,
                        end,
                        len(blocks),
                        metadata,
                    )
                )
                continue
            if (
                index + 1 < len(lines)
                and "|" in line
                and _TABLE_SEPARATOR.match(lines[index + 1])
            ):
                start = index + 1
                table = [line, lines[index + 1]]
                index += 2
                while (
                    index < len(lines) and "|" in lines[index] and lines[index].strip()
                ):
                    table.append(lines[index])
                    index += 1
                blocks.append(
                    self._block(
                        CanonicalBlockKind.TABLE,
                        "\n".join(table),
                        start,
                        index,
                        len(blocks),
                    )
                )
                continue
            kind = (
                CanonicalBlockKind.LIST
                if _LIST.match(line)
                else CanonicalBlockKind.PARAGRAPH
            )
            start = index + 1
            paragraph = [line]
            index += 1
            while (
                index < len(lines)
                and lines[index].strip()
                and not _HEADING.match(lines[index])
            ):
                if lines[index].startswith(("```", "~~~")):
                    break
                paragraph.append(lines[index])
                index += 1
            blocks.append(
                self._block(kind, "\n".join(paragraph), start, index, len(blocks))
            )
        return blocks

    @staticmethod
    def _block(
        kind: CanonicalBlockKind,
        content: str,
        start: int,
        end: int,
        index: int,
        metadata: dict[str, str] | None = None,
    ) -> CanonicalBlock:
        return CanonicalBlock(
            kind=kind,
            structure_path=f"/blocks/{index:04d}",
            content=content,
            source_location={"line_start": start, "line_end": end},
            metadata={} if metadata is None else metadata,
        )


class CodeParser(TextParser):
    """Treat source files as one bounded code block with stable line location."""

    parser_name = "code-parser"
    parser_version = "1"

    def supports(self, request: ParseRequest) -> bool:
        return self._is_code(request)

    async def parse(self, request: ParseRequest) -> CanonicalArtifact:
        try:
            text = request.content.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ParserFailureError("source code is not valid UTF-8") from error
        line_count = max(1, len(text.splitlines()))
        language = PurePosixPath(request.original_name).suffix.lower().lstrip(".")
        block = self._block(
            CanonicalBlockKind.CODE,
            text,
            1,
            line_count,
            0,
            {"language": language} if language else None,
        )
        return CanonicalArtifact(
            document_version_id=request.document_version_id,
            source_fingerprint=request.source_fingerprint,
            blocks=(block,),
            extraction_report=ExtractionReport(
                parser_name=self.parser_name,
                parser_version=self.parser_version,
                normalizer_profile="code-v1",
                ocr_used=False,
            ),
        )


__all__ = ["CODE_SUFFIXES", "CodeParser", "TextParser"]
