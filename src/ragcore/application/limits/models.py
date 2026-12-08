"""Typed values and errors for rate limits and bounded concurrency."""

from __future__ import annotations

from dataclasses import dataclass


class LimitsError(RuntimeError):
    """Base error for rate-limit/concurrency-budget failures."""


@dataclass(frozen=True, slots=True)
class RateLimitRule:
    """At most ``max_requests`` per rolling ``window_seconds`` window."""

    max_requests: int
    window_seconds: float

    def __post_init__(self) -> None:
        if self.max_requests < 1:
            raise ValueError("max_requests must be at least 1")
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be positive")


class RateLimitExceededError(LimitsError):
    """Raised with a safe, stable retry hint -- never a raw internal detail."""

    def __init__(self, *, retry_after_seconds: float) -> None:
        self.retry_after_seconds = max(0.0, retry_after_seconds)
        super().__init__("rate limit exceeded")


class ConcurrencyExceededError(LimitsError):
    """Raised when a bounded concurrency budget and its queue are both full."""

    def __init__(self, *, name: str) -> None:
        self.name = name
        super().__init__(f"concurrency budget {name!r} exceeded")


__all__ = [
    "ConcurrencyExceededError",
    "LimitsError",
    "RateLimitExceededError",
    "RateLimitRule",
]
