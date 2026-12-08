"""RateLimiter / RateLimitRegistry: fixed windows, retry hints, audited overrides."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest

from ragcore.application.audit import AuditEventService
from ragcore.application.limits import (
    RateLimiter,
    RateLimitExceededError,
    RateLimitRegistry,
    RateLimitRule,
)
from ragcore.domain.audit import AuditEvent, AuditEventType

WORKSPACE_ID = UUID("00000000-0000-0000-0000-000000000001")


class _InMemoryAuditRepository:
    def __init__(self) -> None:
        self.events: list[AuditEvent] = []

    async def append(self, event: AuditEvent) -> None:
        self.events.append(event)

    async def list_events(
        self,
        workspace_id: UUID,
        *,
        event_types: Iterable[AuditEventType] = (),
        actor_id: UUID | None = None,
        application_id: UUID | None = None,
        before: datetime | None = None,
        limit: int = 100,
    ) -> tuple[AuditEvent, ...]:
        return tuple(self.events)


def _clock(value: dict[str, float]) -> Callable[[], float]:
    return lambda: value["now"]


def _registry(
    *, default_rules: dict[str, RateLimitRule] | None = None
) -> tuple[RateLimitRegistry, _InMemoryAuditRepository]:
    repository = _InMemoryAuditRepository()
    audit = AuditEventService(repository, clock=lambda: datetime.now(UTC))
    return RateLimitRegistry(default_rules=default_rules or {}, audit=audit), repository


def test_no_rule_configured_means_unlimited() -> None:
    registry, _ = _registry()
    limiter = RateLimiter(registry=registry)
    for _ in range(1000):
        limiter.check(subject="alice", operation="unconfigured")


def test_requests_within_the_window_are_allowed() -> None:
    registry, _ = _registry(
        default_rules={"search": RateLimitRule(max_requests=3, window_seconds=60)}
    )
    limiter = RateLimiter(registry=registry)
    for _ in range(3):
        limiter.check(subject="alice", operation="search")


def test_exceeding_the_window_raises_with_a_positive_retry_after() -> None:
    registry, _ = _registry(
        default_rules={"search": RateLimitRule(max_requests=2, window_seconds=60)}
    )
    limiter = RateLimiter(registry=registry)
    limiter.check(subject="alice", operation="search")
    limiter.check(subject="alice", operation="search")
    with pytest.raises(RateLimitExceededError) as excinfo:
        limiter.check(subject="alice", operation="search")
    assert excinfo.value.retry_after_seconds > 0


def test_the_window_resets_after_it_elapses() -> None:
    time_value = {"now": 0.0}
    registry, _ = _registry(
        default_rules={"search": RateLimitRule(max_requests=1, window_seconds=10)}
    )
    limiter = RateLimiter(registry=registry, clock=_clock(time_value))

    limiter.check(subject="alice", operation="search")
    with pytest.raises(RateLimitExceededError):
        limiter.check(subject="alice", operation="search")

    time_value["now"] = 10.1
    limiter.check(subject="alice", operation="search")  # a fresh window, must not raise


def test_different_subjects_have_independent_budgets() -> None:
    registry, _ = _registry(
        default_rules={"search": RateLimitRule(max_requests=1, window_seconds=60)}
    )
    limiter = RateLimiter(registry=registry)

    limiter.check(subject="alice", operation="search")
    limiter.check(subject="bob", operation="search")  # must not raise -- separate subject


def test_different_operations_have_independent_budgets() -> None:
    registry, _ = _registry(
        default_rules={
            "search": RateLimitRule(max_requests=1, window_seconds=60),
            "upload": RateLimitRule(max_requests=1, window_seconds=60),
        }
    )
    limiter = RateLimiter(registry=registry)

    limiter.check(subject="alice", operation="search")
    limiter.check(subject="alice", operation="upload")  # must not raise -- separate operation


async def test_admin_override_replaces_the_default_rule_and_is_audited() -> None:
    registry, repository = _registry(
        default_rules={"search": RateLimitRule(max_requests=1, window_seconds=60)}
    )
    limiter = RateLimiter(registry=registry)
    limiter.check(subject="alice", operation="search")
    with pytest.raises(RateLimitExceededError):
        limiter.check(subject="alice", operation="search")

    await registry.set_override(
        subject="alice",
        operation="search",
        rule=RateLimitRule(max_requests=5, window_seconds=60),
        actor_id=uuid4(),
        workspace_id=WORKSPACE_ID,
        trace_id="trace-1",
    )

    limiter.check(subject="alice", operation="search")  # the raised limit now allows this

    assert len(repository.events) == 1
    event = repository.events[0]
    assert event.event_type is AuditEventType.ADMIN_ACTION
    assert event.resource_type == "rate_limit_override"
    assert event.details["subject"] == "alice"
    assert event.details["max_requests"] == 5


async def test_override_only_affects_the_named_subject() -> None:
    registry, _ = _registry(
        default_rules={"search": RateLimitRule(max_requests=1, window_seconds=60)}
    )
    limiter = RateLimiter(registry=registry)

    await registry.set_override(
        subject="alice",
        operation="search",
        rule=RateLimitRule(max_requests=5, window_seconds=60),
        actor_id=uuid4(),
        workspace_id=WORKSPACE_ID,
        trace_id="trace-1",
    )

    limiter.check(subject="bob", operation="search")
    with pytest.raises(RateLimitExceededError):
        limiter.check(subject="bob", operation="search")  # bob still has the default limit


async def test_clear_override_restores_the_default_rule_and_is_audited() -> None:
    registry, repository = _registry(
        default_rules={"search": RateLimitRule(max_requests=1, window_seconds=60)}
    )
    await registry.set_override(
        subject="alice",
        operation="search",
        rule=RateLimitRule(max_requests=5, window_seconds=60),
        actor_id=uuid4(),
        workspace_id=WORKSPACE_ID,
        trace_id="trace-1",
    )

    await registry.clear_override(
        subject="alice",
        operation="search",
        actor_id=uuid4(),
        workspace_id=WORKSPACE_ID,
        trace_id="trace-2",
    )

    limiter = RateLimiter(registry=registry)
    limiter.check(subject="alice", operation="search")
    with pytest.raises(RateLimitExceededError):
        limiter.check(subject="alice", operation="search")  # back to the default limit of 1

    assert len(repository.events) == 2
    assert repository.events[-1].details["cleared"] is True


def test_invalid_rule_construction_is_rejected() -> None:
    with pytest.raises(ValueError, match="max_requests"):
        RateLimitRule(max_requests=0, window_seconds=60)
    with pytest.raises(ValueError, match="window_seconds"):
        RateLimitRule(max_requests=1, window_seconds=0)
