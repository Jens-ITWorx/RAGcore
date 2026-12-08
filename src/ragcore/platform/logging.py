"""Structured logging, request correlation, and centralized redaction."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, cast

from starlette.types import ASGIApp, Message, Receive, Scope, Send

REDACTED = "[REDACTED]"
SENSITIVE_KEY_PARTS = (
    "secret",
    "token",
    "password",
    "passwd",
    "api_key",
    "authorization",
    "pepper",
    "query",
    "prompt",
    "document",
    "content",
    "answer",
    "excerpt",
    "blob",
    "embedding",
)


def _redact(value: Any, secrets: Sequence[str], *, key: str = "") -> Any:
    if any(part in key.lower() for part in SENSITIVE_KEY_PARTS):
        return REDACTED
    if isinstance(value, Mapping):
        return {
            str(item_key): _redact(item_value, secrets, key=str(item_key))
            for item_key, item_value in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [_redact(item, secrets) for item in value]
    if isinstance(value, str):
        redacted = value
        for secret in secrets:
            if secret:
                redacted = redacted.replace(secret, REDACTED)
        return redacted
    return value


class JsonRedactingFormatter(logging.Formatter):
    """Render log records as JSON while removing configured secret material."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._secrets = tuple(secret for secret in secrets if secret)

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": _redact(record.getMessage(), self._secrets),
        }
        standard_keys = set(logging.LogRecord.__dict__) | {
            "args",
            "created",
            "exc_info",
            "exc_text",
            "filename",
            "funcName",
            "levelname",
            "levelno",
            "lineno",
            "module",
            "msecs",
            "msg",
            "name",
            "pathname",
            "process",
            "processName",
            "relativeCreated",
            "stack_info",
            "taskName",
            "thread",
            "threadName",
        }
        for key, value in record.__dict__.items():
            if key not in standard_keys and not key.startswith("_"):
                payload[key] = _redact(value, self._secrets, key=key)
        if record.exc_info:
            payload["exception"] = _redact(self.formatException(record.exc_info), self._secrets)
        return json.dumps(payload, ensure_ascii=False, default=str, sort_keys=True)


def configure_logging(level: str, secrets: Iterable[str] = ()) -> None:
    """Install one JSON handler on the root logger with configured redaction."""

    handler = logging.StreamHandler()
    handler.setFormatter(JsonRedactingFormatter(secrets))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)


class RequestCorrelationMiddleware:
    """Attach a safe request ID to every HTTP response and access log."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.logger = logging.getLogger("ragcore.access")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        request_id = self._request_id(scope)
        scope.setdefault("state", {})["request_id"] = request_id
        started = time.perf_counter()
        status_code = 500
        response_started = False

        async def send_with_request_id(message: Message) -> None:
            nonlocal response_started, status_code
            if message["type"] == "http.response.start":
                response_started = True
                status_code = int(message["status"])
                headers = [
                    (name, value)
                    for name, value in message.get("headers", [])
                    if name.lower() != b"x-request-id"
                ]
                headers.append((b"x-request-id", request_id.encode("ascii")))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        except Exception:
            self.logger.exception(
                "unhandled request exception",
                extra={"event": "request_exception", "request_id": request_id},
            )
            if not response_started:
                body = json.dumps(
                    {
                        "type": "https://ragcore.example.test/problems/internal-error",
                        "title": "Internal server error",
                        "status": 500,
                        "code": "INTERNAL_ERROR",
                        "detail": "An unexpected error occurred.",
                        "trace_id": request_id,
                    },
                    separators=(",", ":"),
                ).encode("utf-8")
                await send_with_request_id(
                    {
                        "type": "http.response.start",
                        "status": 500,
                        "headers": [
                            (b"content-type", b"application/problem+json"),
                            (b"content-length", str(len(body)).encode("ascii")),
                        ],
                    }
                )
                await send_with_request_id({"type": "http.response.body", "body": body})
        finally:
            self.logger.info(
                "request complete",
                extra={
                    "event": "request_complete",
                    "request_id": request_id,
                    "method": scope.get("method", ""),
                    "path": scope.get("path", ""),
                    "status_code": status_code,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                },
            )

    @staticmethod
    def _request_id(scope: Scope) -> str:
        headers = cast(list[tuple[bytes, bytes]], scope.get("headers", []))
        for name, value in headers:
            if name.lower() == b"x-request-id":
                candidate = value.decode("ascii", errors="ignore")
                if 1 <= len(candidate) <= 128 and all(
                    character.isalnum() or character in "._-" for character in candidate
                ):
                    return candidate
        return uuid.uuid4().hex

