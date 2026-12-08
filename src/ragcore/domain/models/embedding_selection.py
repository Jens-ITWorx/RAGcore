"""Immutable identity selected for normal embedding and Qdrant traffic."""

from __future__ import annotations

import re
from dataclasses import dataclass
from uuid import UUID

from ragcore.domain.models.embedding import EmbeddingProfile, EmbeddingProvider

_ROUTE_KEY = re.compile(r"^[a-z][a-z0-9-]{2,127}$")
_COLLECTION_NAME = re.compile(r"^rag_dense_[a-z0-9_-]{1,63}_[a-z0-9_-]{1,63}$")


@dataclass(frozen=True, slots=True)
class EmbeddingSelection:
    """The complete immutable choice used by ingest and retrieval.

    The profile identity is copied deliberately. A durable selection remains
    meaningful across process restarts, and can be rejected if the local model
    registry no longer contains the exact profile it names.
    """

    profile_id: UUID
    profile: str
    version: str
    provider: EmbeddingProvider
    model_identifier: str
    model_digest: str
    dimensions: int
    embedding_space_id: UUID | None
    experiment_route_key: str | None
    collection_name: str

    def __post_init__(self) -> None:
        try:
            object.__setattr__(
                self,
                "provider",
                self.provider
                if isinstance(self.provider, EmbeddingProvider)
                else EmbeddingProvider(self.provider),
            )
        except (TypeError, ValueError) as error:
            raise ValueError("selection provider is not documented") from error
        if self.profile_id.int == 0:
            raise ValueError("selection profile id must not be nil")
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", self.profile):
            raise ValueError("selection profile must be a safe identifier")
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", self.version):
            raise ValueError("selection version must be a safe identifier")
        if not re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", self.model_digest):
            raise ValueError("selection model digest must be a SHA-256 digest")
        if not 1 <= self.dimensions <= 16_384:
            raise ValueError("selection dimensions must be between 1 and 16384")
        if not self.model_identifier or len(self.model_identifier) > 128:
            raise ValueError("selection model identifier is invalid")
        if self.provider is EmbeddingProvider.MODELFORGE:
            if self.embedding_space_id is None:
                raise ValueError("ModelForge selection requires an embedding-space identity")
            if self.experiment_route_key is not None and not _ROUTE_KEY.fullmatch(
                self.experiment_route_key
            ):
                raise ValueError("experiment route key must be an opaque safe identifier")
        elif self.experiment_route_key is not None:
            raise ValueError("only ModelForge selections may pin an experiment route")
        expected_collection = f"rag_dense_{self.profile}_{self.version}"
        if (
            not _COLLECTION_NAME.fullmatch(self.collection_name)
            or self.collection_name != expected_collection
        ):
            raise ValueError("selection collection does not match its profile and version")

    @classmethod
    def from_profile(
        cls,
        profile: EmbeddingProfile,
        *,
        experiment_route_key: str | None = None,
    ) -> EmbeddingSelection:
        return cls(
            profile_id=profile.id,
            profile=profile.profile,
            version=profile.version,
            provider=profile.provider,
            model_identifier=profile.model_identifier,
            model_digest=profile.model_digest,
            dimensions=profile.dimensions,
            embedding_space_id=profile.embedding_space_id,
            experiment_route_key=experiment_route_key,
            collection_name=f"rag_dense_{profile.profile}_{profile.version}",
        )

    def matches_profile(self, profile: EmbeddingProfile) -> bool:
        return self == self.from_profile(
            profile,
            experiment_route_key=self.experiment_route_key,
        )

    def as_dict(self) -> dict[str, str | int | None]:
        return {
            "profile_id": str(self.profile_id),
            "profile": self.profile,
            "version": self.version,
            "provider": self.provider.value,
            "model_identifier": self.model_identifier,
            "model_digest": self.model_digest,
            "dimensions": self.dimensions,
            "embedding_space_id": (
                str(self.embedding_space_id) if self.embedding_space_id is not None else None
            ),
            "experiment_route_key": self.experiment_route_key,
            "collection_name": self.collection_name,
        }

    @classmethod
    def from_dict(cls, raw: object) -> EmbeddingSelection:
        if not isinstance(raw, dict):
            raise ValueError("persisted embedding selection has invalid structure")
        try:
            return cls(
                profile_id=UUID(str(raw["profile_id"])),
                profile=str(raw["profile"]),
                version=str(raw["version"]),
                provider=EmbeddingProvider(str(raw["provider"])),
                model_identifier=str(raw["model_identifier"]),
                model_digest=str(raw["model_digest"]),
                dimensions=int(raw["dimensions"]),
                embedding_space_id=(
                    UUID(str(raw["embedding_space_id"]))
                    if raw.get("embedding_space_id") is not None
                    else None
                ),
                experiment_route_key=(
                    str(raw["experiment_route_key"])
                    if raw.get("experiment_route_key") is not None
                    else None
                ),
                collection_name=str(raw["collection_name"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("persisted embedding selection is invalid") from error


__all__ = ["EmbeddingSelection"]
