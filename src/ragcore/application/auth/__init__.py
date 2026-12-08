"""OIDC login/logout use cases and the signed-token codec they build on."""

from ragcore.application.auth.ports import (
    AuthorizationChallenge,
    IdTokenValidationError,
    InvalidNonceError,
    OidcProvider,
    OidcProviderError,
    TokenExchangeError,
)
from ragcore.application.auth.service import (
    DEFAULT_PENDING_LOGIN_TTL,
    DEFAULT_SESSION_TTL,
    InvalidStateError,
    LoginStart,
    PendingLogin,
    SessionService,
    verify_csrf_token,
)
from ragcore.application.auth.session_cookie import (
    decode_pending_login,
    decode_session,
    encode_pending_login,
    encode_session,
)
from ragcore.application.auth.token_codec import (
    MIN_SECRET_BYTES,
    SignedTokenCodec,
    TokenExpiredError,
    TokenTamperedError,
)

__all__ = [
    "DEFAULT_PENDING_LOGIN_TTL",
    "DEFAULT_SESSION_TTL",
    "MIN_SECRET_BYTES",
    "AuthorizationChallenge",
    "IdTokenValidationError",
    "InvalidNonceError",
    "InvalidStateError",
    "LoginStart",
    "OidcProvider",
    "OidcProviderError",
    "PendingLogin",
    "SessionService",
    "SignedTokenCodec",
    "TokenExchangeError",
    "TokenExpiredError",
    "TokenTamperedError",
    "decode_pending_login",
    "decode_session",
    "encode_pending_login",
    "encode_session",
    "verify_csrf_token",
]
