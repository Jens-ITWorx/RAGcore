"""Typed Python client for RAGCore's search/context/answers API."""

from ragcore_sdk._version import __version__
from ragcore_sdk.client import AsyncRAGCoreClient, RAGCoreClient
from ragcore_sdk.errors import ProblemDetails, RAGCoreAPIError, RAGCoreConnectionError, RAGCoreError
from ragcore_sdk.models import (
    AnswerabilityStatus,
    AnswerClaim,
    AnswerResponse,
    AnswerStreamEvent,
    AnswerStreamEventType,
    Citation,
    ContextBlock,
    ContextResponse,
    SearchFilter,
    SearchResponse,
    SearchResult,
    SearchScores,
    TrustLevel,
)

__all__ = [
    "AnswerClaim",
    "AnswerResponse",
    "AnswerStreamEvent",
    "AnswerStreamEventType",
    "AnswerabilityStatus",
    "AsyncRAGCoreClient",
    "Citation",
    "ContextBlock",
    "ContextResponse",
    "ProblemDetails",
    "RAGCoreAPIError",
    "RAGCoreClient",
    "RAGCoreConnectionError",
    "RAGCoreError",
    "SearchFilter",
    "SearchResponse",
    "SearchResult",
    "SearchScores",
    "TrustLevel",
    "__version__",
]
