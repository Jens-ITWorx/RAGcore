"""Immutable profile and transport values for lexical sparse retrieval."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from enum import StrEnum

_NAME = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
MAX_SPARSE_ENTRIES = 65_536
MAX_INPUT_CHARACTERS = 1_048_576
# Qdrant's sparse-vector indices are u32 (see M6-08 load-test finding): a
# larger value is rejected outright with "did not match any variant of
# untagged enum VectorStruct" rather than merely losing precision. Confirmed
# directly against a real Qdrant server: 2**32 - 1 upserts, 2**32 fails.
MAX_TOKEN_HASH = (1 << 32) - 1
MAX_TOKEN_CHARACTERS = 4_096
MAX_PROFILE_WEIGHT = 1_000_000.0


class SparseNormalization(StrEnum):
    """Supported sparse-weight normalization modes."""

    NONE = "none"
    L2 = "l2"


@dataclass(frozen=True, slots=True)
class SparseEncoderProfile:
    """Published lexical preprocessing and weighting contract."""

    name: str = "technical"
    version: str = "v1"
    hash_namespace: str = "ragcore-sparse-v1"
    max_tokens: int = 4096
    term_weight: float = 1.0
    identifier_weight: float = 3.0
    identifier_component_weight: float = 0.5
    normalization: SparseNormalization = SparseNormalization.NONE

    def __post_init__(self) -> None:
        if not _NAME.fullmatch(self.name) or not _NAME.fullmatch(self.version):
            raise ValueError("sparse profile name and version must be safe identifiers")
        if not self.hash_namespace or len(self.hash_namespace) > 128:
            raise ValueError("hash_namespace must be non-empty and bounded")
        if any(ord(character) < 32 for character in self.hash_namespace):
            raise ValueError("hash_namespace must not contain control characters")
        if not 1 <= self.max_tokens <= MAX_SPARSE_ENTRIES:
            raise ValueError("max_tokens is outside the sparse representation limit")
        for field_name, value in (
            ("term_weight", self.term_weight),
            ("identifier_weight", self.identifier_weight),
            ("identifier_component_weight", self.identifier_component_weight),
        ):
            if not math.isfinite(value) or not 0 < value <= MAX_PROFILE_WEIGHT:
                raise ValueError(f"{field_name} must be a positive finite number")

    @property
    def profile_id(self) -> str:
        """Stable human-readable identity used by index metadata."""

        return f"{self.name}-{self.version}"

    @property
    def digest(self) -> str:
        """Digest of every preprocessing and weighting setting."""

        payload = {
            "name": self.name,
            "version": self.version,
            "hash_namespace": self.hash_namespace,
            "max_tokens": self.max_tokens,
            "term_weight": self.term_weight,
            "identifier_weight": self.identifier_weight,
            "identifier_component_weight": self.identifier_component_weight,
            "normalization": self.normalization.value,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class SparseVector:
    """Sorted sparse vector accepted by the Qdrant adapter."""

    indices: tuple[int, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.indices) != len(self.values):
            raise ValueError("sparse indices and values must have equal lengths")
        if len(self.indices) > MAX_SPARSE_ENTRIES:
            raise ValueError("sparse vector exceeds the entry limit")
        if tuple(sorted(set(self.indices))) != self.indices:
            raise ValueError("sparse indices must be sorted and unique")
        if any(index < 0 or index > MAX_TOKEN_HASH for index in self.indices):
            raise ValueError("sparse indices are outside the supported range")
        if any(not math.isfinite(value) or value <= 0 for value in self.values):
            raise ValueError("sparse values must be positive finite numbers")

    @property
    def token_ids(self) -> tuple[int, ...]:
        """Alias that makes the representation explicit to retrieval callers."""

        return self.indices


__all__ = ["SparseEncoderProfile", "SparseNormalization", "SparseVector"]
