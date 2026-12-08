"""Per-(subject, operation) fixed-window rate limiting with audited overrides.

``operation`` is a canonical, endpoint-independent identifier (e.g.
``"search"``, ``"upload"``) chosen by whoever wires a request to this
limiter -- never the literal request path. Two different routes that both
represent the same operation therefore always share one budget, which is
exactly what makes the limit impossible to bypass by calling an alternate
endpoint for the same effective action.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from uuid import UUID

from ragcore.application.audit import AuditEventService
from ragcore.application.limits.models import RateLimitExceededError, RateLimitRule
from ragcore.domain.audit import AuditEventType


def _utc_monotonic() -> float:
    return time.monotonic()


class RateLimitRegistry:
    """Default rules plus per-subject admin overrides, both keyed by operation."""

    def __init__(
        self, *, default_rules: Mapping[str, RateLimitRule], audit: AuditEventService
    ) -> None:
        self._default_rules = dict(default_rules)
        self._overrides: dict[str, dict[str, RateLimitRule]] = {}
        self._audit = audit

    def rule_for(self, *, subject: str, operation: str) -> RateLimitRule | None:
        override = self._overrides.get(subject, {}).get(operation)
        if override is not None:
            return override
        return self._default_rules.get(operation)

    async def set_override(
        self,
        *,
        subject: str,
        operation: str,
        rule: RateLimitRule,
        actor_id: UUID,
        workspace_id: UUID,
        trace_id: str,
    ) -> None:
        """Grant (or tighten) a per-subject limit; always recorded as an admin action."""

        self._overrides.setdefault(subject, {})[operation] = rule
        await self._audit.record(
            workspace_id=workspace_id,
            event_type=AuditEventType.ADMIN_ACTION,
            trace_id=trace_id,
            actor_id=actor_id,
            resource_type="rate_limit_override",
            details={
                "subject": subject,
                "operation": operation,
                "max_requests": rule.max_requests,
                "window_seconds": rule.window_seconds,
            },
        )

    async def clear_override(
        self,
        *,
        subject: str,
        operation: str,
        actor_id: UUID,
        workspace_id: UUID,
        trace_id: str,
    ) -> None:
        self._overrides.get(subject, {}).pop(operation, None)
        await self._audit.record(
            workspace_id=workspace_id,
            event_type=AuditEventType.ADMIN_ACTION,
            trace_id=trace_id,
            actor_id=actor_id,
            resource_type="rate_limit_override",
            details={"subject": subject, "operation": operation, "cleared": True},
        )


class RateLimiter:
    """A fixed-window counter per (subject, operation), backed by a registry."""

    def __init__(
        self, *, registry: RateLimitRegistry, clock: Callable[[], float] = _utc_monotonic
    ) -> None:
        self._registry = registry
        self._clock = clock
        self._windows: dict[tuple[str, str], tuple[float, int]] = {}

    def check(self, *, subject: str, operation: str) -> None:
        """Raise :class:`RateLimitExceededError` if this call would exceed the limit.

        An operation with no configured rule (neither an override nor a
        default) is unlimited -- callers that need every operation bounded
        must configure a default rule for it explicitly.
        """

        rule = self._registry.rule_for(subject=subject, operation=operation)
        if rule is None:
            return
        key = (subject, operation)
        now = self._clock()
        window_start, count = self._windows.get(key, (now, 0))
        if now - window_start >= rule.window_seconds:
            window_start, count = now, 0
        if count >= rule.max_requests:
            retry_after = rule.window_seconds - (now - window_start)
            raise RateLimitExceededError(retry_after_seconds=retry_after)
        self._windows[key] = (window_start, count + 1)


__all__ = ["RateLimitRegistry", "RateLimiter"]
