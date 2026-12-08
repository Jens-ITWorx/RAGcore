"""Error types raised by the RAGCore SDK.

Every non-2xx response RAGCore returns is an RFC7807 `application/problem+json`
body shaped like `ragcore.api.v1.control.schemas.ProblemDetails`. The SDK
parses that body once, here, rather than leaving every call site to
re-parse raw JSON.
"""

from __future__ import annotations

from typing import Any


class RAGCoreError(Exception):
    """Base class for every error this SDK raises."""


class RAGCoreConnectionError(RAGCoreError):
    """A request never got a response, even after exhausting retries.

    Never carries request headers or the auth token in its message.
    """


class ProblemDetails:
    """Parsed RFC7807 problem body. Deliberately a plain object, not a
    pydantic model that could accidentally echo unexpected extra fields
    (a server-side bug) back into a log line via `repr`.
    """

    __slots__ = ("code", "detail", "errors", "status", "title", "trace_id", "type")

    def __init__(
        self,
        *,
        type: str,
        title: str,
        status: int,
        code: str,
        trace_id: str,
        detail: str | None = None,
        errors: list[dict[str, str]] | None = None,
    ) -> None:
        self.type = type
        self.title = title
        self.status = status
        self.code = code
        self.trace_id = trace_id
        self.detail = detail
        self.errors = errors or []

    @classmethod
    def from_json(cls, body: dict[str, Any]) -> ProblemDetails:
        return cls(
            type=str(body.get("type", "about:blank")),
            title=str(body.get("title", "Error")),
            status=int(body.get("status", 0)),
            code=str(body.get("code", "UNKNOWN")),
            trace_id=str(body.get("trace_id", "")),
            detail=body.get("detail"),
            errors=body.get("errors"),
        )


class RAGCoreAPIError(RAGCoreError):
    """RAGCore answered with a non-2xx `application/problem+json` response."""

    def __init__(self, problem: ProblemDetails) -> None:
        self.problem = problem
        super().__init__(f"{problem.status} {problem.code}: {problem.detail or problem.title}")


__all__ = ["ProblemDetails", "RAGCoreAPIError", "RAGCoreConnectionError", "RAGCoreError"]
