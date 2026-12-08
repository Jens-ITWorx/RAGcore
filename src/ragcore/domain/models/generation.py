"""Immutable generation profile contracts.

Mirrors ``domain.models.embedding.EmbeddingProfile`` and
``infrastructure.models.reranker.models.RerankerProfile`` exactly: a pinned,
versioned model contract, no floating tags, immutable after registration. The
one generation-specific addition is that a caller can *request* narrower
generation parameters (temperature, output-token budget, data policy) at use
time, but can never request a *broader* one than the profile itself was
registered with -- ``resolve()`` enforces that direction only.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID

from ragcore.domain.control.entities import DataPolicy

_DIGEST = re.compile(r"^(?:sha256:)?[0-9a-f]{64}$")
_IDENTIFIER = re.compile(r"^[a-z0-9][a-z0-9._/:-]{0,127}$")
_PROFILE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_FLOATING_TAGS = {"latest", "stable", "main", "master"}

# A generation profile describes what *this model* is allowed to do; the
# space-level, generation-forbidding policies (RETRIEVAL_ONLY/NO_GENERATION)
# describe what a *knowledge space* allows and are never a valid value for
# the profile itself -- allowing them here would let a profile silently
# describe a state generation can never reach.
_ALLOWED_PROFILE_POLICIES = (
    DataPolicy.LOCAL_ONLY,
    DataPolicy.LOCAL_PREFERRED,
    DataPolicy.CLOUD_ALLOWED,
)
_POLICY_STRICTNESS = {
    DataPolicy.LOCAL_ONLY: 0,
    DataPolicy.LOCAL_PREFERRED: 1,
    DataPolicy.CLOUD_ALLOWED: 2,
}

MIN_TEMPERATURE = 0.0
MAX_TEMPERATURE = 2.0


class GenerationProfileError(ValueError):
    """Raised when a generation profile or a request against it is invalid."""


class GenerationProvider(StrEnum):
    OLLAMA = "ollama"


@dataclass(frozen=True, slots=True)
class GenerationProfile:
    """A versioned generation model contract; every field is immutable after registration."""

    id: UUID
    profile: str
    version: str
    provider: GenerationProvider
    model_identifier: str
    model_digest: str
    context_limit: int
    max_output_tokens: int
    temperature: float
    data_policy: DataPolicy
    timeout_seconds: float = 60.0
    max_retries: int = 1

    def __post_init__(self) -> None:
        if self.id.int == 0:
            raise GenerationProfileError("profile id must not be nil")
        if not _PROFILE.fullmatch(self.profile) or not _PROFILE.fullmatch(self.version):
            raise GenerationProfileError("profile and version must be safe identifiers")
        if not _IDENTIFIER.fullmatch(self.model_identifier):
            raise GenerationProfileError("model_identifier must be a stable safe identifier")
        model_tag = self.model_identifier.rsplit(":", 1)[-1].lower()
        if model_tag in _FLOATING_TAGS or self.model_identifier.endswith(":latest"):
            raise GenerationProfileError("model_identifier must not use a floating tag")
        if not _DIGEST.fullmatch(self.model_digest):
            raise GenerationProfileError("model_digest must be a SHA-256 digest")
        if self.context_limit < 1:
            raise GenerationProfileError("context_limit must be positive")
        if self.max_output_tokens < 1:
            raise GenerationProfileError("max_output_tokens must be positive")
        if self.max_output_tokens > self.context_limit:
            raise GenerationProfileError("max_output_tokens must not exceed context_limit")
        temperature_in_range = MIN_TEMPERATURE <= self.temperature <= MAX_TEMPERATURE
        if not math.isfinite(self.temperature) or not temperature_in_range:
            raise GenerationProfileError(
                f"temperature must be between {MIN_TEMPERATURE} and {MAX_TEMPERATURE}"
            )
        if not 0.1 <= self.timeout_seconds <= 300.0:
            raise GenerationProfileError("timeout_seconds must be between 0.1 and 300")
        if not 0 <= self.max_retries <= 5:
            raise GenerationProfileError("max_retries must be between 0 and 5")
        try:
            provider = (
                self.provider
                if isinstance(self.provider, GenerationProvider)
                else GenerationProvider(self.provider)
            )
            object.__setattr__(self, "provider", provider)
            data_policy = (
                self.data_policy
                if isinstance(self.data_policy, DataPolicy)
                else DataPolicy(self.data_policy)
            )
            object.__setattr__(self, "data_policy", data_policy)
        except (TypeError, ValueError) as error:
            raise GenerationProfileError("profile enum values are not documented") from error
        if self.data_policy not in _ALLOWED_PROFILE_POLICIES:
            raise GenerationProfileError(
                "a generation profile's data_policy must be local_only, local_preferred or "
                "cloud_allowed -- retrieval_only/no_generation describe a space, not a model"
            )

    def resolve_data_policy(self, requested: DataPolicy | None) -> DataPolicy:
        """Return the effective policy: the stricter of this profile's and any request's.

        A caller can only ever *narrow* what this profile is pinned to, never
        broaden it -- requesting ``cloud_allowed`` against a ``local_only``
        profile silently resolves to ``local_only``, it never raises and never
        widens access.
        """

        if requested is None:
            return self.data_policy
        if requested not in _POLICY_STRICTNESS:
            raise GenerationProfileError(
                "requested data_policy must be local_only, local_preferred or cloud_allowed"
            )
        profile_rank = _POLICY_STRICTNESS[self.data_policy]
        requested_rank = _POLICY_STRICTNESS[requested]
        return self.data_policy if requested_rank > profile_rank else requested

    def resolve_temperature(self, requested: float | None) -> float:
        """Clamp a requested temperature so it can never exceed this profile's own ceiling."""

        if requested is None:
            return self.temperature
        if not math.isfinite(requested) or requested < MIN_TEMPERATURE:
            raise GenerationProfileError(
                f"requested temperature must be at least {MIN_TEMPERATURE}"
            )
        return min(requested, self.temperature)

    def resolve_max_output_tokens(self, requested: int | None) -> int:
        """Clamp a requested output-token budget so it can never exceed this profile's own cap."""

        if requested is None:
            return self.max_output_tokens
        if type(requested) is not int or requested < 1:
            raise GenerationProfileError("requested max_output_tokens must be a positive integer")
        return min(requested, self.max_output_tokens)


__all__ = [
    "MAX_TEMPERATURE",
    "MIN_TEMPERATURE",
    "GenerationProfile",
    "GenerationProfileError",
    "GenerationProvider",
]
