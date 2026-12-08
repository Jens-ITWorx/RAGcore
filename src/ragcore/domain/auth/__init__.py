"""OIDC identity and session domain model."""

from ragcore.domain.auth.entities import (
    OIDC_SUBJECT_NAMESPACE,
    AuthError,
    InvalidOidcClaimsError,
    InvalidSessionError,
    OidcClaims,
    Session,
    map_roles,
    principal_id_for_subject,
)

__all__ = [
    "OIDC_SUBJECT_NAMESPACE",
    "AuthError",
    "InvalidOidcClaimsError",
    "InvalidSessionError",
    "OidcClaims",
    "Session",
    "map_roles",
    "principal_id_for_subject",
]
