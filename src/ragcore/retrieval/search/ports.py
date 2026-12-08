"""Application-facing candidate backend port."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from .models import BackendSearchRequest, Candidate


class CandidateBackend(Protocol):
    """One bounded dense or sparse retrieval backend."""

    async def search(self, request: BackendSearchRequest) -> tuple[Candidate, ...]: ...


Clock = Callable[[], float]

__all__ = ["CandidateBackend", "Clock"]
