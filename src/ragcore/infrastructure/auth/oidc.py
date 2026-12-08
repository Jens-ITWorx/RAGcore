"""Authentik-compatible OIDC provider: authorization-code flow with PKCE.

Implements :class:`ragcore.application.auth.ports.OidcProvider`. Every
network call goes through the caller-supplied ``httpx.AsyncClient``
(matching the rest of this codebase's provider adapters); ID token
signatures are verified against the provider's own published JWKS via
PyJWT -- this module never trusts an unverified claim.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode, urlsplit

import httpx
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm

from ragcore.application.auth.ports import (
    AuthorizationChallenge,
    IdTokenValidationError,
    InvalidNonceError,
    TokenExchangeError,
)
from ragcore.domain.auth.entities import OidcClaims

_CODE_VERIFIER_BYTES = 64
_STATE_BYTES = 32
_NONCE_BYTES = 32


@dataclass(frozen=True, slots=True)
class OidcClientConfig:
    issuer: str
    client_id: str
    client_secret: str
    scopes: tuple[str, ...] = ("openid", "profile", "email", "groups")

    def __post_init__(self) -> None:
        parsed = urlsplit(self.issuer)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("issuer must be an absolute http(s) URL")
        if not self.client_id:
            raise ValueError("client_id must not be empty")


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _pkce_challenge(code_verifier: str) -> str:
    return _b64url(hashlib.sha256(code_verifier.encode("ascii")).digest())


class AuthentikOidcProvider:
    """One configured OIDC client, discovering and caching provider metadata."""

    def __init__(self, *, config: OidcClientConfig, client: httpx.AsyncClient) -> None:
        self._config = config
        self._client = client
        self._discovery: dict[str, Any] | None = None
        self._jwks: dict[str, Any] | None = None

    async def _discover(self) -> dict[str, Any]:
        if self._discovery is None:
            url = f"{self._config.issuer.rstrip('/')}/.well-known/openid-configuration"
            response = await self._client.get(url)
            response.raise_for_status()
            self._discovery = response.json()
        return self._discovery

    async def build_authorization_challenge(
        self, *, redirect_uri: str
    ) -> AuthorizationChallenge:
        discovery = await self._discover()
        state = secrets.token_urlsafe(_STATE_BYTES)
        nonce = secrets.token_urlsafe(_NONCE_BYTES)
        code_verifier = secrets.token_urlsafe(_CODE_VERIFIER_BYTES)
        params = {
            "response_type": "code",
            "client_id": self._config.client_id,
            "redirect_uri": redirect_uri,
            "scope": " ".join(self._config.scopes),
            "state": state,
            "nonce": nonce,
            "code_challenge": _pkce_challenge(code_verifier),
            "code_challenge_method": "S256",
        }
        redirect_url = f"{discovery['authorization_endpoint']}?{urlencode(params)}"
        return AuthorizationChallenge(
            redirect_url=redirect_url, state=state, nonce=nonce, code_verifier=code_verifier
        )

    async def complete_login(
        self, *, code: str, code_verifier: str, nonce: str, redirect_uri: str
    ) -> OidcClaims:
        discovery = await self._discover()
        try:
            response = await self._client.post(
                discovery["token_endpoint"],
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": redirect_uri,
                    "client_id": self._config.client_id,
                    "client_secret": self._config.client_secret,
                    "code_verifier": code_verifier,
                },
            )
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise TokenExchangeError() from error
        token_response = response.json()
        id_token = token_response.get("id_token")
        if not isinstance(id_token, str) or not id_token:
            raise TokenExchangeError()
        return await self._validate_id_token(id_token, nonce=nonce, discovery=discovery)

    async def _validate_id_token(
        self, id_token: str, *, nonce: str, discovery: dict[str, Any]
    ) -> OidcClaims:
        jwks = await self._load_jwks(discovery)
        try:
            header = jwt.get_unverified_header(id_token)
            jwk = _find_jwk(jwks, header.get("kid"))
            signing_key = RSAAlgorithm.from_jwk(jwk)
            if not isinstance(signing_key, rsa.RSAPublicKey):
                raise IdTokenValidationError()
            claims = jwt.decode(
                id_token,
                key=signing_key,
                algorithms=["RS256"],
                audience=self._config.client_id,
                issuer=discovery.get("issuer", self._config.issuer),
                options={"require": ["exp", "iat", "sub"]},
            )
        except jwt.PyJWTError as error:
            raise IdTokenValidationError() from error
        if not hmac.compare_digest(str(claims.get("nonce", "")), nonce):
            raise InvalidNonceError()
        raw_groups = claims.get("groups", [])
        groups = tuple(str(group) for group in raw_groups) if isinstance(raw_groups, list) else ()
        email = claims.get("email")
        return OidcClaims(
            subject=str(claims["sub"]),
            email=str(email) if isinstance(email, str) else None,
            groups=groups,
        )

    async def _load_jwks(self, discovery: dict[str, Any]) -> dict[str, Any]:
        if self._jwks is None:
            response = await self._client.get(discovery["jwks_uri"])
            response.raise_for_status()
            self._jwks = response.json()
        return self._jwks

    async def build_logout_url(
        self, *, id_token_hint: str | None = None, post_logout_redirect_uri: str | None = None
    ) -> str | None:
        """Return the provider's RP-initiated logout URL, if it publishes one."""

        discovery = await self._discover()
        endpoint = discovery.get("end_session_endpoint")
        if not endpoint:
            return None
        params: dict[str, str] = {}
        if id_token_hint:
            params["id_token_hint"] = id_token_hint
        if post_logout_redirect_uri:
            params["post_logout_redirect_uri"] = post_logout_redirect_uri
        return f"{endpoint}?{urlencode(params)}" if params else endpoint


def _find_jwk(jwks: dict[str, Any], kid: str | None) -> dict[str, Any]:
    keys = jwks.get("keys", [])
    if not isinstance(keys, list):
        raise IdTokenValidationError()
    for key in keys:
        if isinstance(key, dict) and key.get("kid") == kid:
            return key
    if len(keys) == 1 and isinstance(keys[0], dict):
        return keys[0]
    raise IdTokenValidationError()


__all__ = ["AuthentikOidcProvider", "OidcClientConfig"]
