"""A generic, tamper-evident, expiring signed-token codec.

Used for both the short-lived "pending login" cookie (state/nonce/PKCE
verifier, set before redirecting to the identity provider and read back on
its callback) and the session cookie itself -- both need the same
tamper-proof-plus-expiry envelope around a small JSON payload, just with
different fields.

No server-side session store is required: the signature makes the token
self-verifying, and ``hmac.compare_digest`` is used throughout so the
comparison itself never leaks timing information about how much of the
signature matched.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
from collections.abc import Callable, Mapping
from datetime import UTC, datetime

from ragcore.domain.auth.entities import AuthError

MIN_SECRET_BYTES = 32


class TokenTamperedError(AuthError):
    """The token's signature, structure or payload is invalid."""


class TokenExpiredError(AuthError):
    """The token's signature is valid but it has passed its expiry."""


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _b64encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


class SignedTokenCodec:
    """HMAC-SHA256-signed, base64url-encoded JSON payload with an expiry."""

    def __init__(self, *, secret: bytes, clock: Callable[[], datetime] = _utc_now) -> None:
        if len(secret) < MIN_SECRET_BYTES:
            raise ValueError(f"secret must be at least {MIN_SECRET_BYTES} bytes")
        self._secret = secret
        self._clock = clock

    def encode(self, payload: Mapping[str, object], *, expires_at: datetime) -> str:
        if expires_at.tzinfo is None:
            raise ValueError("expires_at must be timezone-aware")
        body = {**payload, "exp": int(expires_at.astimezone(UTC).timestamp())}
        body_b64 = _b64encode(json.dumps(body, separators=(",", ":"), sort_keys=True).encode())
        signature = hmac.new(self._secret, body_b64.encode("ascii"), hashlib.sha256).digest()
        return f"{body_b64}.{_b64encode(signature)}"

    def decode(self, token: str) -> dict[str, object]:
        if not token or token.count(".") != 1:
            raise TokenTamperedError("malformed token")
        body_b64, signature_b64 = token.split(".", 1)
        expected_signature = hmac.new(
            self._secret, body_b64.encode("ascii"), hashlib.sha256
        ).digest()
        try:
            actual_signature = _b64decode(signature_b64)
        except (binascii.Error, ValueError) as error:
            raise TokenTamperedError("malformed signature") from error
        if not hmac.compare_digest(expected_signature, actual_signature):
            raise TokenTamperedError("signature mismatch")
        try:
            body = json.loads(_b64decode(body_b64))
        except (ValueError, UnicodeDecodeError, binascii.Error) as error:
            raise TokenTamperedError("malformed payload") from error
        if not isinstance(body, dict) or not isinstance(body.get("exp"), int):
            raise TokenTamperedError("payload missing a valid expiry")
        if self._clock().timestamp() >= body["exp"]:
            raise TokenExpiredError("token has expired")
        return body


__all__ = ["MIN_SECRET_BYTES", "SignedTokenCodec", "TokenExpiredError", "TokenTamperedError"]
