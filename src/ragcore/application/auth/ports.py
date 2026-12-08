"""OIDC provider port: the only I/O seam the login use case depends on."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ragcore.domain.auth.entities import AuthError, OidcClaims


class OidcProviderError(AuthError):
    """Base error for provider-side OIDC failures, safe as a short typed code."""

    def __init__(self, code: str) -> None:
        if not code or not code.replace("_", "").isalnum() or len(code) > 64:
            raise ValueError("oidc provider error code must be a short safe identifier")
        self.code = code
        super().__init__(code)


class InvalidNonceError(OidcProviderError):
    def __init__(self) -> None:
        super().__init__("invalid_nonce")


class TokenExchangeError(OidcProviderError):
    def __init__(self) -> None:
        super().__init__("token_exchange_failed")


class IdTokenValidationError(OidcProviderError):
    def __init__(self) -> None:
        super().__init__("id_token_invalid")


@dataclass(frozen=True, slots=True)
class AuthorizationChallenge:
    """Everything a caller needs to redirect to the identity provider.

    ``state`` and ``code_verifier`` must be held by the caller (typically in
    a short-lived signed cookie) and presented back to
    :meth:`OidcProvider.complete_login` on the callback -- this port never
    stores anything server-side.
    """

    redirect_url: str
    state: str
    nonce: str
    code_verifier: str


class OidcProvider(Protocol):
    """Authorization-code-with-PKCE flow against one OIDC identity provider."""

    async def build_authorization_challenge(
        self, *, redirect_uri: str
    ) -> AuthorizationChallenge: ...

    async def complete_login(
        self, *, code: str, code_verifier: str, nonce: str, redirect_uri: str
    ) -> OidcClaims: ...


__all__ = [
    "AuthorizationChallenge",
    "IdTokenValidationError",
    "InvalidNonceError",
    "OidcProvider",
    "OidcProviderError",
    "TokenExchangeError",
]
