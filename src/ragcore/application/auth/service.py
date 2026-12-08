"""Login/logout use cases: state validation, role mapping, session rotation.

``state`` is compared here (a plain string the caller stored and is now
presenting back); ``nonce`` is compared inside the :class:`OidcProvider`
port's own ``complete_login`` against the verified ID token's own claim,
since only the provider has parsed that token. Both checks use
``hmac.compare_digest`` so neither leaks timing information.

Session rotation follows the standard OWASP session-fixation defense: a
pending (pre-authentication) identifier is never reused as the
post-authentication session identifier -- :meth:`SessionService.complete_login`
always mints a brand-new session id, never anything derived from the
pending login state.
"""

from __future__ import annotations

import hmac
import secrets
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from ragcore.application.auth.ports import OidcProvider
from ragcore.domain.auth.entities import AuthError, Session, map_roles
from ragcore.domain.control.entities import Role

DEFAULT_SESSION_TTL = timedelta(hours=8)
DEFAULT_PENDING_LOGIN_TTL = timedelta(minutes=10)
_CSRF_TOKEN_BYTES = 32


class InvalidStateError(AuthError):
    """The callback's ``state`` does not match the stored pending login."""


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True, slots=True)
class PendingLogin:
    """Held by the caller (a short-lived signed cookie) across the redirect."""

    state: str
    nonce: str
    code_verifier: str


@dataclass(frozen=True, slots=True)
class LoginStart:
    redirect_url: str
    pending: PendingLogin


class SessionService:
    """Start and complete an OIDC login; mint deny-by-default sessions."""

    def __init__(
        self,
        *,
        provider: OidcProvider,
        group_roles: Mapping[str, Role],
        workspace_id: UUID,
        session_ttl: timedelta = DEFAULT_SESSION_TTL,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._provider = provider
        self._group_roles = dict(group_roles)
        self._workspace_id = workspace_id
        self._session_ttl = session_ttl
        self._clock = clock

    async def start_login(self, *, redirect_uri: str) -> LoginStart:
        challenge = await self._provider.build_authorization_challenge(redirect_uri=redirect_uri)
        return LoginStart(
            redirect_url=challenge.redirect_url,
            pending=PendingLogin(
                state=challenge.state,
                nonce=challenge.nonce,
                code_verifier=challenge.code_verifier,
            ),
        )

    async def complete_login(
        self,
        *,
        code: str,
        state: str,
        pending: PendingLogin,
        redirect_uri: str,
    ) -> Session:
        if not hmac.compare_digest(state, pending.state):
            raise InvalidStateError("callback state does not match the pending login")
        claims = await self._provider.complete_login(
            code=code,
            code_verifier=pending.code_verifier,
            nonce=pending.nonce,
            redirect_uri=redirect_uri,
        )
        roles = map_roles(claims.groups, self._group_roles)
        now = self._clock()
        return Session(
            id=uuid4(),
            subject=claims.subject,
            workspace_id=self._workspace_id,
            roles=roles,
            issued_at=now,
            expires_at=now + self._session_ttl,
            csrf_token=secrets.token_urlsafe(_CSRF_TOKEN_BYTES),
        )


def verify_csrf_token(*, session: Session, presented_token: str) -> bool:
    """Constant-time double-submit CSRF check for state-changing requests."""

    return hmac.compare_digest(session.csrf_token, presented_token)


__all__ = [
    "DEFAULT_PENDING_LOGIN_TTL",
    "DEFAULT_SESSION_TTL",
    "InvalidStateError",
    "LoginStart",
    "PendingLogin",
    "SessionService",
    "verify_csrf_token",
]
