"""Server-owned Qdrant filter compilation for authorized retrieval."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final
from uuid import UUID

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models

from ragcore.application.retrieval.authorization import AuthorizedRetrievalScope
from ragcore.infrastructure.qdrant.models import CollectionProfile

_PUBLISHED_STATUS: Final[str] = "published"
# The trusted subset of the real stored trust_level vocabulary (the API's
# TrustLevel enum, which is what ingestion writes). The previous values
# ("source"/"trusted"/"verified") matched no stored point, so a
# trust-required space silently returned nothing.
_TRUSTED_LEVELS: Final[tuple[str, ...]] = ("trusted_external", "trusted_internal")
_MAX_FILTER_VALUES: Final[int] = 64
_MAX_FILTER_INPUT_VALUES: Final[int] = 256
_MAX_FILTER_INPUT_CHARACTERS: Final[int] = 8_192
_MAX_QUERY_LIMIT: Final[int] = 1_000
_MAX_QUERY_DIMENSIONS: Final[int] = 16_384


class RetrievalFilterError(ValueError):
    """Raised when typed retrieval filter inputs are invalid."""


@dataclass(frozen=True, slots=True)
class CompiledRetrievalFilter:
    """Immutable filter plan; it contains no caller-supplied Qdrant filter object."""

    scope: AuthorizedRetrievalScope
    content_types: tuple[str, ...] = ()
    languages: tuple[str, ...] = ()
    source_ids: tuple[UUID, ...] = ()
    document_ids: tuple[UUID, ...] = ()
    trust_levels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "content_types",
            _normalize_values(self.content_types, field_name="content_types"),
        )
        object.__setattr__(
            self,
            "languages",
            _normalize_values(self.languages, field_name="languages"),
        )
        object.__setattr__(
            self,
            "trust_levels",
            _normalize_values(self.trust_levels, field_name="trust_levels"),
        )
        object.__setattr__(
            self,
            "source_ids",
            _normalize_ids(self.source_ids, field_name="source_ids"),
        )
        object.__setattr__(
            self,
            "document_ids",
            _normalize_ids(self.document_ids, field_name="document_ids"),
        )

    @property
    def is_empty(self) -> bool:
        return self.scope.is_empty

    def to_qdrant_filter(self) -> models.Filter | None:
        """Build a fresh mandatory filter, or no filter for an empty scope."""

        if self.is_empty:
            return None

        space_branches: list[models.Filter] = []
        for space_id in sorted(self.scope.effective_space_ids, key=str):
            branch: list[models.Condition] = [
                _match_value("space_id", str(space_id)),
            ]
            if space_id in self.scope.trust_required_space_ids:
                branch.append(_match_any("trust_level", _TRUSTED_LEVELS))
            space_branches.append(models.Filter(must=branch))

        required: list[models.Condition] = [
            _match_value("workspace_id", str(self.scope.workspace_id)),
            _match_value("status", _PUBLISHED_STATUS),
            models.Filter(
                min_should=models.MinShould(conditions=space_branches, min_count=1)
            ),
        ]
        if self.content_types:
            required.append(_match_any("content_type", self.content_types))
        if self.languages:
            required.append(_match_any("language", self.languages))
        if self.trust_levels:
            required.append(_match_any("trust_level", self.trust_levels))
        if self.source_ids:
            required.append(
                _match_any("source_id", tuple(str(value) for value in self.source_ids))
            )
        if self.document_ids:
            required.append(
                _match_any("document_id", tuple(str(value) for value in self.document_ids))
            )
        return models.Filter(must=required)


def compile_retrieval_filter(
    scope: AuthorizedRetrievalScope,
    *,
    content_types: Iterable[str] = (),
    languages: Iterable[str] = (),
    source_ids: Iterable[UUID] = (),
    document_ids: Iterable[UUID] = (),
    trust_levels: Iterable[str] = (),
) -> CompiledRetrievalFilter:
    """Compile only server-owned typed fields into a Qdrant filter plan."""

    return CompiledRetrievalFilter(
        scope=scope,
        content_types=_normalize_values(content_types, field_name="content_types"),
        languages=_normalize_values(languages, field_name="languages"),
        source_ids=_normalize_ids(source_ids, field_name="source_ids"),
        document_ids=_normalize_ids(document_ids, field_name="document_ids"),
        trust_levels=_normalize_values(trust_levels, field_name="trust_levels"),
    )


async def search_points(
    client: AsyncQdrantClient,
    *,
    profile: CollectionProfile,
    query: Sequence[float],
    filter_plan: CompiledRetrievalFilter,
    limit: int = 50,
) -> list[object]:
    """Execute one bounded query against only the profile's active collection alias."""

    if filter_plan.is_empty:
        return []
    if not 1 <= limit <= _MAX_QUERY_LIMIT:
        raise RetrievalFilterError("retrieval limit is outside the bounded range")
    if not query or len(query) != profile.dimensions:
        raise RetrievalFilterError("query vector dimensions do not match the collection profile")
    if len(query) > _MAX_QUERY_DIMENSIONS:
        raise RetrievalFilterError("query vector dimensions are outside the bounded range")
    if any(not math.isfinite(value) for value in query):
        raise RetrievalFilterError("query vector must contain finite values")
    compiled = filter_plan.to_qdrant_filter()
    if compiled is None:
        return []
    response = await client.query_points(
        collection_name=profile.alias_name,
        query=list(query),
        query_filter=compiled,
        limit=limit,
        with_payload=True,
        timeout=30,
    )
    return list(response.points)


def _normalize_values(values: Iterable[str], *, field_name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise RetrievalFilterError(f"{field_name} must be an iterable of values, not text")
    normalized: set[str] = set()
    total_characters = 0
    for total_values, value in enumerate(values, start=1):
        if total_values > _MAX_FILTER_INPUT_VALUES:
            raise RetrievalFilterError(f"{field_name} input exceeds the value limit")
        if not isinstance(value, str):
            raise RetrievalFilterError(f"{field_name} values must be text")
        total_characters += len(value)
        if total_characters > _MAX_FILTER_INPUT_CHARACTERS:
            raise RetrievalFilterError(f"{field_name} input exceeds the character limit")
        item = value.strip().casefold()
        if not item or len(item) > 128 or "\x00" in item:
            raise RetrievalFilterError(f"{field_name} values must be bounded and NUL-free")
        normalized.add(item)
        if len(normalized) > _MAX_FILTER_VALUES:
            raise RetrievalFilterError(f"{field_name} exceeds the unique value limit")
    return tuple(sorted(normalized))


def _normalize_ids(values: Iterable[UUID], *, field_name: str) -> tuple[UUID, ...]:
    if isinstance(values, (str, bytes)):
        raise RetrievalFilterError(f"{field_name} must be an iterable of UUIDs, not text")
    normalized: set[UUID] = set()
    for total_values, value in enumerate(values, start=1):
        if total_values > _MAX_FILTER_INPUT_VALUES:
            raise RetrievalFilterError(f"{field_name} input exceeds the value limit")
        if not isinstance(value, UUID) or value.int == 0:
            raise RetrievalFilterError(f"{field_name} values must be non-nil UUIDs")
        normalized.add(value)
        if len(normalized) > _MAX_FILTER_VALUES:
            raise RetrievalFilterError(f"{field_name} exceeds the unique value limit")
    return tuple(sorted(normalized, key=str))


def _match_value(key: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def _match_any(key: str, values: Iterable[str]) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchAny(any=list(values)))


__all__ = [
    "CompiledRetrievalFilter",
    "RetrievalFilterError",
    "compile_retrieval_filter",
    "search_points",
]