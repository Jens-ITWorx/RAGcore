"""Deterministic section, symbol and table-aware chunking."""

from __future__ import annotations

import hashlib
import itertools
import re
from collections.abc import Iterable
from uuid import UUID, uuid5

from ragcore.ingestion.chunking.models import (
    PROFILE_SPECS,
    Chunk,
    ChunkingResult,
    ChunkProfile,
    ChunkProfileSpec,
)
from ragcore.ingestion.parsing import (
    CanonicalArtifact,
    CanonicalBlock,
    CanonicalBlockKind,
)

_WORD = re.compile(r"\S+")
_SYMBOL = re.compile(r"^\s*(?:async\s+def|def|class|function)\s+([A-Za-z_][\w]*)")
# Source-location keys a child chunk carries forward so a citation can point
# at the exact page/line range the chunk came from.
_LOCATION_KEYS = frozenset({"line_start", "line_end", "page_start", "page_end"})
_MAX_SECTION_CHARACTERS = 200


class StructureAwareChunker:
    """Create bounded parent/child chunks with UUIDv5 identities."""

    def chunk(
        self,
        artifact: CanonicalArtifact,
        profile: ChunkProfile | str,
    ) -> ChunkingResult:
        spec = self._profile(profile)
        groups = self._section_groups(artifact.blocks)
        chunks: list[Chunk] = []
        for group_path, blocks in groups:
            section = next(
                (
                    block.content.strip()[:_MAX_SECTION_CHARACTERS]
                    for block in blocks
                    if block.kind is CanonicalBlockKind.HEADING
                ),
                "",
            )
            parent_parts = self._split_text(
                "\n\n".join(block.content for block in blocks), spec.max_tokens
            )
            parents = [
                self._make_chunk(
                    artifact.document_version_id,
                    spec.name,
                    f"{group_path}/parent/{index:04d}",
                    content,
                    None,
                    group_path,
                    {"role": "parent"},
                )
                for index, content in enumerate(parent_parts)
            ]
            chunks.extend(parents)
            parent_id = parents[0].id if parents else None
            child_index = 0
            for block in blocks:
                location = {
                    key: str(value)
                    for key, value in block.source_location.items()
                    if key in _LOCATION_KEYS
                }
                if section:
                    location["section"] = section
                for content, suffix, metadata in self._child_parts(block, spec):
                    chunks.append(
                        self._make_chunk(
                            artifact.document_version_id,
                            spec.name,
                            f"{block.structure_path}{suffix}/{child_index:04d}",
                            content,
                            parent_id,
                            block.structure_path,
                            {"role": "child", **location, **metadata},
                        )
                    )
                    child_index += 1
        return ChunkingResult(artifact.document_version_id, spec.name, tuple(chunks))

    @staticmethod
    def _profile(profile: ChunkProfile | str) -> ChunkProfileSpec:
        try:
            normalized = (
                profile if isinstance(profile, ChunkProfile) else ChunkProfile(profile)
            )
        except ValueError as error:
            raise ValueError(f"unknown chunk profile: {profile!r}") from error
        return PROFILE_SPECS[normalized]

    @staticmethod
    def _section_groups(
        blocks: tuple[CanonicalBlock, ...],
    ) -> list[tuple[str, tuple[CanonicalBlock, ...]]]:
        groups: list[tuple[str, tuple[CanonicalBlock, ...]]] = []
        current_path = "/document"
        current: list[CanonicalBlock] = []
        for block in blocks:
            if block.kind is CanonicalBlockKind.HEADING and current:
                groups.append((current_path, tuple(current)))
                current = []
            if block.kind is CanonicalBlockKind.HEADING:
                current_path = block.structure_path
            current.append(block)
        if current:
            groups.append((current_path, tuple(current)))
        return groups

    def _child_parts(
        self, block: CanonicalBlock, spec: ChunkProfileSpec
    ) -> Iterable[tuple[str, str, dict[str, str]]]:
        if spec.name is ChunkProfile.CODE and block.kind is CanonicalBlockKind.CODE:
            return self._code_parts(block.content, spec.max_tokens)
        if spec.name is ChunkProfile.TABLE and block.kind is CanonicalBlockKind.TABLE:
            return self._table_parts(block.content, spec.max_tokens)
        return (
            (content, "/part", {})
            for content in self._split_text(block.content, spec.max_tokens)
        )

    @staticmethod
    def _code_parts(
        content: str, max_tokens: int
    ) -> list[tuple[str, str, dict[str, str]]]:
        lines = content.splitlines() or [content]
        starts = [index for index, line in enumerate(lines) if _SYMBOL.match(line)] or [
            0
        ]
        starts.append(len(lines))
        parts: list[tuple[str, str, dict[str, str]]] = []
        for index, (start, end) in enumerate(itertools.pairwise(starts)):
            symbol_content = "\n".join(lines[start:end])
            symbol_match = _SYMBOL.match(lines[start])
            symbol_name = symbol_match.group(1) if symbol_match else "module"
            for split_index, content_part in enumerate(
                StructureAwareChunker._split_text(symbol_content, max_tokens)
            ):
                parts.append(
                    (
                        content_part,
                        f"/symbol/{index:04d}/{split_index:04d}",
                        {"symbol": symbol_name},
                    )
                )
        return parts

    @staticmethod
    def _table_parts(
        content: str, max_tokens: int
    ) -> list[tuple[str, str, dict[str, str]]]:
        lines = content.splitlines() or [content]
        headers = lines[:2]
        rows = lines[2:] or lines
        parts: list[tuple[str, str, dict[str, str]]] = []
        current = list(headers)
        for row in rows:
            candidate = "\n".join([*current, row])
            if (
                current != headers
                and StructureAwareChunker._token_count(candidate) > max_tokens
            ):
                parts.append(
                    ("\n".join(current), f"/rows/{len(parts):04d}", {"headers": "true"})
                )
                current = list(headers)
            current.append(row)
        if current:
            parts.append(
                ("\n".join(current), f"/rows/{len(parts):04d}", {"headers": "true"})
            )
        return parts

    @staticmethod
    def _split_text(content: str, max_tokens: int) -> list[str]:
        words = _WORD.findall(content)
        if not words:
            return [""]
        return [
            " ".join(words[start : start + max_tokens])
            for start in range(0, len(words), max_tokens)
        ]

    @staticmethod
    def _token_count(content: str) -> int:
        return len(_WORD.findall(content))

    @classmethod
    def _make_chunk(
        cls,
        document_version_id: UUID,
        profile: ChunkProfile,
        structure_path: str,
        content: str,
        parent_id: UUID | None,
        source_structure_path: str,
        metadata: dict[str, str],
    ) -> Chunk:
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        identity = f"{structure_path}:{content_hash}:{profile.value}"
        return Chunk(
            id=uuid5(document_version_id, identity),
            document_version_id=document_version_id,
            profile_version=profile,
            structure_path=structure_path,
            content=content,
            token_count=cls._token_count(content),
            parent_id=parent_id,
            source_structure_path=source_structure_path,
            metadata=metadata,
        )


__all__ = ["StructureAwareChunker"]
