"""Application-layer authorization and candidate-search use cases."""

from .authorization import (
    AuthorizedRetrievalScope,
    RetrievalAuthorizationError,
    RetrievalAuthorizationService,
)
from .candidates import (
    CandidateSearchRequest,
    CandidateSearchService,
    SearchableVersionLookup,
)

__all__ = [
    "AuthorizedRetrievalScope",
    "CandidateSearchRequest",
    "CandidateSearchService",
    "RetrievalAuthorizationError",
    "RetrievalAuthorizationService",
    "SearchableVersionLookup",
]
