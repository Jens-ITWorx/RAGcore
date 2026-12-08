"""Identity persistence adapters."""

from .memory import InMemoryCredentialRepository
from .repository import PostgresCredentialRepository

__all__ = ["InMemoryCredentialRepository", "PostgresCredentialRepository"]
