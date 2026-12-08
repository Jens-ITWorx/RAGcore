"""Deterministic technical-text tokenization and sparse vector encoding."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import defaultdict

from .models import (
    MAX_INPUT_CHARACTERS,
    MAX_TOKEN_CHARACTERS,
    MAX_TOKEN_HASH,
    SparseEncoderProfile,
    SparseNormalization,
    SparseVector,
)

# A technical token keeps its complete identifier as well as its components.
# Unicode letters/numbers are accepted, while separators stay part of an identifier.
_TOKEN = re.compile(r"[^\W_]+(?:[_./:\\\-][^\W_]+)+|[^\W_]+", re.UNICODE)
_COMPONENT_SEPARATOR = re.compile(r"[_./:\\\-]+")
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z])(?=[A-Z])")
_IDENTIFIER_SEPARATORS = frozenset("_./:\\-")


class SparseEncoder:
    """Encode documents and queries with one immutable lexical profile."""

    def __init__(self, profile: SparseEncoderProfile | None = None) -> None:
        self.profile = profile or SparseEncoderProfile()

    def encode(self, text: str) -> SparseVector:
        """Return the representation used for both indexing and querying."""

        if not isinstance(text, str):
            raise TypeError("sparse encoder input must be text")
        if len(text) > MAX_INPUT_CHARACTERS:
            raise ValueError("sparse encoder input exceeds the character limit")
        if "\x00" in text:
            raise ValueError("sparse encoder input must not contain NUL characters")

        normalized = unicodedata.normalize("NFKC", text)
        if len(normalized) > MAX_INPUT_CHARACTERS:
            raise ValueError("normalized sparse encoder input exceeds the character limit")
        occurrences = self._occurrences(normalized, self.profile.max_tokens)
        if not occurrences:
            return SparseVector((), ())

        counts: defaultdict[str, int] = defaultdict(int)
        identifiers: dict[str, bool] = {}
        components: list[str] = []
        for raw, canonical, is_identifier in occurrences:
            counts[canonical] += 1
            identifiers[canonical] = identifiers.get(canonical, False) or is_identifier
            if is_identifier:
                components.extend(self._components(raw))

        weights: defaultdict[int, float] = defaultdict(float)
        for term, count in counts.items():
            weight = self._term_weight(term, count, identifiers[term])
            weights[self.token_id(term)] += weight

        component_counts: defaultdict[str, int] = defaultdict(int)
        for component in components:
            component_counts[component] += 1
        for component, count in component_counts.items():
            weights[self.token_id(component)] += (
                self.profile.identifier_component_weight * (1.0 + math.log(count))
            )

        if self.profile.normalization is SparseNormalization.L2:
            scale = max(weights.values(), default=0.0)
            if scale > 0:
                norm = scale * math.sqrt(
                    sum((value / scale) ** 2 for value in weights.values())
                )
                weights = defaultdict(
                    float, {token_id: value / norm for token_id, value in weights.items()}
                )

        ordered = sorted(weights.items())
        return SparseVector(
            tuple(token_id for token_id, _ in ordered),
            tuple(value for _, value in ordered),
        )

    def encode_document(self, text: str) -> SparseVector:
        """Encode an indexed document using the profile's canonical rules."""

        return self.encode(text)

    def encode_query(self, text: str) -> SparseVector:
        """Encode a query with exactly the same preprocessing as a document."""

        return self.encode(text)

    def token_id(self, token: str) -> int:
        """Return the stable non-negative ID for one canonical lexical token.

        IDs are the non-negative 32-bit prefix of SHA-256 (Qdrant's sparse
        vector indices are u32; a wider prefix is rejected outright by a real
        server, not merely truncated -- see M6-08's load-test finding). A
        theoretical hash collision is therefore represented by the same
        sparse coordinate, just as it is in the Qdrant sparse-vector
        contract; raw terms are not emitted.
        """

        if not isinstance(token, str) or not token:
            raise ValueError("token must be non-empty text")
        canonical = unicodedata.normalize("NFKC", token).casefold()
        if len(canonical) > MAX_TOKEN_CHARACTERS:
            raise ValueError("token exceeds the character limit")
        if "\x00" in canonical:
            raise ValueError("token must not contain NUL characters")
        digest = hashlib.sha256(
            f"{self.profile.hash_namespace}\x00{canonical}".encode()
        ).digest()
        return int.from_bytes(digest[:8], "big") & MAX_TOKEN_HASH

    @staticmethod
    def _occurrences(
        text: str, maximum: int
    ) -> list[tuple[str, str, bool]]:
        occurrences: list[tuple[str, str, bool]] = []
        for match in _TOKEN.finditer(text):
            if len(occurrences) >= maximum:
                raise ValueError("sparse encoder input exceeds the token limit")
            raw = match.group(0)
            canonical = raw.casefold()
            is_identifier = SparseEncoder._is_identifier(raw)
            occurrences.append((raw, canonical, is_identifier))
        return occurrences

    @staticmethod
    def _is_identifier(token: str) -> bool:
        return (
            any(character.isdigit() for character in token)
            or any(character in _IDENTIFIER_SEPARATORS for character in token)
            or (len(token) > 1 and token.isupper())
            or bool(_CAMEL_BOUNDARY.search(token))
        )

    @staticmethod
    def _components(token: str) -> list[str]:
        components: list[str] = []
        for separated in _COMPONENT_SEPARATOR.split(token):
            for component in _CAMEL_BOUNDARY.sub(" ", separated).split():
                canonical = component.casefold()
                if canonical:
                    components.append(canonical)
        return components

    def _term_weight(self, term: str, count: int, is_identifier: bool) -> float:
        del term  # The profile weights by lexical class; token identity is hashed separately.
        base = self.profile.identifier_weight if is_identifier else self.profile.term_weight
        return base * (1.0 + math.log(count))


__all__ = ["SparseEncoder"]