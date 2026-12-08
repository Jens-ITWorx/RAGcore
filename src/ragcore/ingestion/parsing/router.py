"""Deterministic parser selection with rich-document fallback."""

from __future__ import annotations

from collections.abc import Iterable

from ragcore.ingestion.parsing.models import (
    CanonicalArtifact,
    ParseRequest,
    UnsupportedParserError,
)
from ragcore.ingestion.parsing.ports import Parser


class ParserRouter:
    """Select the first explicitly registered parser that supports the request."""

    def __init__(self, parsers: Iterable[Parser]) -> None:
        self._parsers = tuple(parsers)
        if not self._parsers:
            raise ValueError("at least one parser is required")

    def select(self, request: ParseRequest) -> Parser:
        for parser in self._parsers:
            if parser.supports(request):
                return parser
        raise UnsupportedParserError(
            f"no parser supports media type {request.media_type!r}"
        )

    async def parse(self, request: ParseRequest) -> CanonicalArtifact:
        return await self.select(request).parse(request)


__all__ = ["ParserRouter"]
