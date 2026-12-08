"""Immutable embedding profile contracts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID

from ragcore.domain.control.entities import DataPolicy

_DIGEST = re.compile(r"^(?:sha256:)?[0-9a-f]{64}$")
_IDENTIFIER = re.compile(r"^[a-z0-9][a-z0-9._/@:-]{0,127}$")
_PROFILE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_FLOATING_TAGS = {"latest", "stable", "main", "master"}


class EmbeddingProvider(StrEnum):
    OLLAMA = "ollama"
    MODELFORGE = "modelforge"


class NormalizationMode(StrEnum):
    NONE = "none"
    L2 = "l2"


@dataclass(frozen=True, slots=True)
class EmbeddingProfile:
    """A versioned model contract; every field is immutable after registration."""

    id: UUID
    profile: str
    version: str
    provider: EmbeddingProvider
    model_identifier: str
    model_digest: str
    dimensions: int
    context_limit: int
    tokenizer: str
    data_policy: DataPolicy
    timeout_seconds: float = 30.0
    max_batch_size: int = 32
    max_retries: int = 2
    max_input_characters: int = 32_000
    document_prefix: str = ""
    query_prefix: str = ""
    normalization: NormalizationMode = NormalizationMode.L2
    embedding_space_id: UUID | None = None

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
        if self.dimensions < 1 or self.dimensions > 16_384:
            raise ValueError("dimensions must be between 1 and 16384")
        if self.context_limit < 1 or self.max_input_characters < 1:
            raise ValueError("context and input limits must be positive")
        if not 0.1 <= self.timeout_seconds <= 300.0:
            raise ValueError("timeout_seconds must be between 0.1 and 300")
        if not 1 <= self.max_batch_size <= 256:
            raise ValueError("max_batch_size must be between 1 and 256")
        if not 0 <= self.max_retries <= 5:
            raise ValueError("max_retries must be between 0 and 5")
        try:
            object.__setattr__(
                self,
                "provider",
                self.provider
                if isinstance(self.provider, EmbeddingProvider)
                else EmbeddingProvider(self.provider),
            )
            object.__setattr__(
                self,
                "normalization",
                self.normalization
                if isinstance(self.normalization, NormalizationMode)
                else NormalizationMode(self.normalization),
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
        if self.provider is EmbeddingProvider.MODELFORGE and self.embedding_space_id is None:
            raise ValueError("ModelForge profiles require an embedding_space_id")
        if len(self.tokenizer) > 128 or any(
            len(value) > 1024 for value in (self.document_prefix, self.query_prefix)
        ):
            raise ValueError("profile text fields exceed their limits")
        if any(
            "\x00" in value
            for value in (self.tokenizer, self.document_prefix, self.query_prefix)
        ):
            raise ValueError("profile text fields must not contain NUL")


__all__ = ["EmbeddingProfile", "EmbeddingProvider", "NormalizationMode"]
