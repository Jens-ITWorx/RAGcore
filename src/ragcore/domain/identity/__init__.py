"""Identity domain types."""

from .entities import AuthenticatedServiceAccount, IssuedCredential, ServiceAccountCredential
from .errors import CredentialError, CredentialLimitExceeded, CredentialScopeViolation

__all__ = [
    "AuthenticatedServiceAccount",
    "CredentialError",
    "CredentialLimitExceeded",
    "CredentialScopeViolation",
    "IssuedCredential",
    "ServiceAccountCredential",
]
