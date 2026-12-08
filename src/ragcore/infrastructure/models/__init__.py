"""Infrastructure adapters for model profiles and local embedding providers."""

from ragcore.infrastructure.models.embedding_factory import (
    EmbeddingAdapter,
    EmbeddingAdapterFactory,
    create_embedding_adapter_factory,
)
from ragcore.infrastructure.models.memory import InMemoryEmbeddingProfileStore
from ragcore.infrastructure.models.modelforge import ModelForgeEmbeddingAdapter
from ragcore.infrastructure.models.modelforge_reranker import (
    ModelForgeRerankingAdapter,
    RerankDocument,
)
from ragcore.infrastructure.models.ollama import (
    EmbeddingProviderError,
    OllamaEmbeddingAdapter,
)
from ragcore.infrastructure.models.persistence import JsonEmbeddingProfileStore

__all__ = [
    "EmbeddingAdapter",
    "EmbeddingAdapterFactory",
    "EmbeddingProviderError",
    "InMemoryEmbeddingProfileStore",
    "JsonEmbeddingProfileStore",
    "ModelForgeEmbeddingAdapter",
    "ModelForgeRerankingAdapter",
    "OllamaEmbeddingAdapter",
    "RerankDocument",
    "create_embedding_adapter_factory",
]
