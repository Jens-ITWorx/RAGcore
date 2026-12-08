"""Timeout-bounded parse-and-publish application service."""

from __future__ import annotations

import asyncio

from ragcore.ingestion.parsing.models import (
    CanonicalArtifact,
    ParseRequest,
    ParserError,
    ParserFailureError,
    ParserTimeoutError,
)
from ragcore.ingestion.parsing.ports import ArtifactPublisher
from ragcore.ingestion.parsing.router import ParserRouter


class ParsingService:
    """Publish nothing unless routing and parsing finish successfully."""

    def __init__(
        self,
        router: ParserRouter,
        publisher: ArtifactPublisher,
        *,
        timeout_seconds: float = 30.0,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._router = router
        self._publisher = publisher
        self._timeout_seconds = timeout_seconds

    async def parse_and_publish(self, request: ParseRequest) -> CanonicalArtifact:
        try:
            artifact = await asyncio.wait_for(
                self._router.parse(request), timeout=self._timeout_seconds
            )
        except TimeoutError as error:
            raise ParserTimeoutError("parser exceeded its execution timeout") from error
        except ParserError:
            raise
        except Exception as error:
            raise ParserFailureError("parser failed") from error
        await self._publisher.publish(artifact)
        return artifact


__all__ = ["ParsingService"]
