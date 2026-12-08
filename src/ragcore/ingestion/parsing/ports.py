"""Ports separating parser selection from artifact publication."""

from __future__ import annotations

from typing import Protocol

from ragcore.ingestion.parsing.models import CanonicalArtifact, ParseRequest


class Parser(Protocol):
    """Parser adapter that returns canonical content and no publication side effect."""

    def supports(self, request: ParseRequest) -> bool: ...

    async def parse(self, request: ParseRequest) -> CanonicalArtifact: ...


class ArtifactPublisher(Protocol):
    """Atomic publication boundary called only after parsing succeeds."""

    async def publish(self, artifact: CanonicalArtifact) -> None: ...


__all__ = ["ArtifactPublisher", "Parser"]
