"""Immutable reranker profile contracts (pinned local-first model revision)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID

from ragcore.domain.control.entities import DataPolicy

_DIGEST = re.compile(r"^(?:sha256:)?[0-9a-f]{64}$")
_IDENTIFIER = re.compile(r"^[a-z0-9][a-z0-9._/:-]{0,127}$")
_PROFILE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_FLOATING_TAGS = {"latest", "stable", "main", "master"}


class RerankerProvider(StrEnum):
    OLLAMA = "ollama"


@dataclass(frozen=True, slots=True)
class RerankerProfile:
    """A versioned reranker model contract; every field is immutable after registration."""

    id: UUID
    profile: str
    version: str
    provider: RerankerProvider
    model_identifier: str
    model_digest: str
    context_limit: int
    data_policy: DataPolicy
    timeout_seconds: float = 10.0
    max_candidates: int = 40
    max_retries: int = 1
    max_document_characters: int = 4_000

    def __post_init__(self) -> None:
        if self.id.int == 0:
            raise ValueError("profile id must not be nil")
        if not _PROFILE.fullmatch(self.profile) or not _PROFILE.fullmatch(self.version):
            raise ValueError("profile and version must be safe identifiers")
        if not _IDENTIFIER.fullmatch(self.model_identifier):
            raise ValueError("model_identifier must be a stable safe identifier")
        model_tag = self.model_identifier.rsplit(":", 1)[-1].lower()
        if model_tag in _FLOATING_TAGS or self.model_identifier.endswith(":latest"):
            raise ValueError("model_identifier must not use a floating tag")
        if not _DIGEST.fullmatch(self.model_digest):
            raise ValueError("model_digest must be a SHA-256 digest")
        if self.context_limit < 1:
            raise ValueError("context_limit must be positive")
        if not 0.1 <= self.timeout_seconds <= 60.0:
            raise ValueError("timeout_seconds must be between 0.1 and 60")
        if not 1 <= self.max_candidates <= 200:
            raise ValueError("max_candidates must be between 1 and 200")
        if not 0 <= self.max_retries <= 5:
            raise ValueError("max_retries must be between 0 and 5")
        if not 1 <= self.max_document_characters <= 100_000:
            raise ValueError("max_document_characters must be bounded")
        try:
            object.__setattr__(
                self,
                "provider",
                self.provider
                if isinstance(self.provider, RerankerProvider)
                else RerankerProvider(self.provider),
            )
            object.__setattr__(
                self,
                "data_policy",
                self.data_policy
                if isinstance(self.data_policy, DataPolicy)
                else DataPolicy(self.data_policy),
            )
        except (TypeError, ValueError) as error:
            raise ValueError("profile enum values are not documented") from error


__all__ = ["RerankerProfile", "RerankerProvider"]
