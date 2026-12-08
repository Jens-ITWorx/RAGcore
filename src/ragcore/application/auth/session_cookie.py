"""Serialize a Session / PendingLogin to and from a signed token payload."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

from ragcore.application.auth.service import PendingLogin
from ragcore.application.auth.token_codec import SignedTokenCodec
from ragcore.domain.auth.entities import InvalidSessionError, Session
from ragcore.domain.control.entities import Role


def encode_session(session: Session, *, codec: SignedTokenCodec) -> str:
    payload = {
        "id": str(session.id),
        "subject": session.subject,
        "workspace_id": str(session.workspace_id),
        "roles": sorted(role.value for role in session.roles),
        "issued_at": session.issued_at.isoformat(),
        "csrf_token": session.csrf_token,
    }
    return codec.encode(payload, expires_at=session.expires_at)


def decode_session(token: str, *, codec: SignedTokenCodec) -> Session:
    """Raise :class:`TokenTamperedError`/:class:`TokenExpiredError` from the
    codec, or :class:`InvalidSessionError` if the verified payload's own
    shape does not form a valid Session.
    """

    body = codec.decode(token)
    try:
        raw_roles = body["roles"]
        if not isinstance(raw_roles, list):
            raise InvalidSessionError("session token payload is malformed")
        raw_exp = body["exp"]
        if not isinstance(raw_exp, int):
            raise InvalidSessionError("session token payload is malformed")
        return Session(
            id=UUID(str(body["id"])),
            subject=str(body["subject"]),
            workspace_id=UUID(str(body["workspace_id"])),
            roles=frozenset(Role(value) for value in raw_roles),
            issued_at=datetime.fromisoformat(str(body["issued_at"])),
            expires_at=datetime.fromtimestamp(raw_exp, tz=UTC),
            csrf_token=str(body["csrf_token"]),
        )
    except (KeyError, ValueError, TypeError) as error:
        raise InvalidSessionError("session token payload is malformed") from error


def encode_pending_login(
    pending: PendingLogin, *, codec: SignedTokenCodec, expires_at: datetime
) -> str:
    return codec.encode(
        {
            "state": pending.state,
            "nonce": pending.nonce,
            "code_verifier": pending.code_verifier,
        },
        expires_at=expires_at,
    )


def decode_pending_login(token: str, *, codec: SignedTokenCodec) -> PendingLogin:
    body = codec.decode(token)
    try:
        return PendingLogin(
            state=str(body["state"]),
            nonce=str(body["nonce"]),
            code_verifier=str(body["code_verifier"]),
        )
    except KeyError as error:
        raise InvalidSessionError("pending login token payload is malformed") from error


__all__ = [
    "decode_pending_login",
    "decode_session",
    "encode_pending_login",
    "encode_session",
]
