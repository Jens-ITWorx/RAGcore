"""Fail-closed generation-provider policy router.

Deciding which provider may serve an operation is deliberately *not*
reimplemented here: ``KnowledgeSpace.allows(operation=..., provider=...)``
already encodes exactly what each ``DataPolicy`` permits (a
``retrieval_only``/``no_generation`` space forbids the operation outright
regardless of provider; ``local_only`` permits only ``ProviderKind.LOCAL``;
everything else permits any provider). This router reuses that single
source of truth per contributing space and per :class:`ProviderKind`, then
intersects the results -- so "a mixed-space query uses the strictest
policy" and "never choose a broader route than the strictest effective
policy" both fall out of a plain set intersection, not a second, possibly
divergent ranking.

Availability is checked only *after* policy eligibility is established, and
only within the caller-supplied preference order (e.g. local-first): if the
preferred allowed provider is down, the router tries the next *allowed*
candidate, never one policy has already excluded. Exhausting every allowed
candidate raises rather than silently degrading to a wider provider.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from uuid import UUID

from ragcore.application.audit import AuditEventService
from ragcore.domain.audit import AuditEventType
from ragcore.domain.control import KnowledgeSpace, ProviderKind, SpaceOperation

ProviderAvailabilityCheck = Callable[["ProviderCandidate"], Awaitable[bool]]


class ProviderRoutingError(RuntimeError):
    """Expected routing failure, safe to expose as a short typed code."""

    def __init__(self, code: str) -> None:
        if not code or not code.replace("_", "").isalnum() or len(code) > 64:
            raise ValueError("provider routing error code must be a short safe identifier")
        self.code = code
        super().__init__(code)


class PolicyForbidsGenerationError(ProviderRoutingError):
    """At least one contributing space forbids this operation for any provider."""

    def __init__(self) -> None:
        super().__init__("policy_forbids_generation")


class NoCompatibleProviderError(ProviderRoutingError):
    """The effective policy permits a provider kind, but none was offered as a candidate."""

    def __init__(self) -> None:
        super().__init__("no_compatible_provider_configured")


class ProviderUnavailableError(ProviderRoutingError):
    """Every policy-eligible candidate is currently unavailable."""

    def __init__(self) -> None:
        super().__init__("provider_unavailable")


@dataclass(frozen=True, slots=True)
class ProviderCandidate:
    """One routable provider option, ordered by the caller's own preference."""

    kind: ProviderKind
    identifier: str

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ProviderKind):
            raise ValueError("candidate kind must be a ProviderKind")
        if not self.identifier or len(self.identifier) > 128:
            raise ValueError("candidate identifier must be a non-empty bounded string")


async def _always_available(_: ProviderCandidate) -> bool:
    return True


class FailClosedProviderRouter:
    """Choose a provider only when every effective space and operation policy permits it."""

    def __init__(
        self,
        *,
        audit: AuditEventService,
        is_available: ProviderAvailabilityCheck = _always_available,
    ) -> None:
        self._audit = audit
        self._is_available = is_available

    async def route(
        self,
        *,
        workspace_id: UUID,
        trace_id: str,
        spaces: Sequence[KnowledgeSpace],
        operation: SpaceOperation,
        candidates: Sequence[ProviderCandidate],
        actor_id: UUID | None = None,
    ) -> ProviderCandidate:
        """Return the first available, policy-eligible candidate; raise otherwise.

        ``candidates`` must already be in the caller's preference order (for
        example local-first): the router never reorders them, it only ever
        narrows the set down to what policy allows before checking
        availability in that order.
        """

        allowed_kinds = _effective_allowed_kinds(spaces, operation)
        if not allowed_kinds:
            await self._record(
                workspace_id=workspace_id,
                trace_id=trace_id,
                actor_id=actor_id,
                outcome="rejected_policy_forbids_generation",
                candidate=None,
                allowed_kinds=allowed_kinds,
            )
            raise PolicyForbidsGenerationError()

        eligible = [candidate for candidate in candidates if candidate.kind in allowed_kinds]
        if not eligible:
            await self._record(
                workspace_id=workspace_id,
                trace_id=trace_id,
                actor_id=actor_id,
                outcome="rejected_no_compatible_provider",
                candidate=None,
                allowed_kinds=allowed_kinds,
            )
            raise NoCompatibleProviderError()

        for candidate in eligible:
            if await self._is_available(candidate):
                await self._record(
                    workspace_id=workspace_id,
                    trace_id=trace_id,
                    actor_id=actor_id,
                    outcome="routed",
                    candidate=candidate,
                    allowed_kinds=allowed_kinds,
                )
                return candidate

        await self._record(
            workspace_id=workspace_id,
            trace_id=trace_id,
            actor_id=actor_id,
            outcome="rejected_provider_unavailable",
            candidate=None,
            allowed_kinds=allowed_kinds,
        )
        raise ProviderUnavailableError()

    async def _record(
        self,
        *,
        workspace_id: UUID,
        trace_id: str,
        actor_id: UUID | None,
        outcome: str,
        candidate: ProviderCandidate | None,
        allowed_kinds: frozenset[ProviderKind],
    ) -> None:
        details: dict[str, object] = {
            "outcome": outcome,
            "allowed_kinds": sorted(kind.value for kind in allowed_kinds),
        }
        if candidate is not None:
            details["selected_kind"] = candidate.kind.value
            details["candidate"] = candidate.identifier
        await self._audit.record(
            workspace_id=workspace_id,
            event_type=AuditEventType.MODEL_ROUTE,
            trace_id=trace_id,
            actor_id=actor_id,
            resource_type="generation_provider_route",
            details=details,
        )


def _effective_allowed_kinds(
    spaces: Sequence[KnowledgeSpace], operation: SpaceOperation
) -> frozenset[ProviderKind]:
    """Intersect each space's own allowed provider kinds -- the strictest wins."""

    if not spaces:
        raise ValueError("provider routing requires at least one contributing space")
    allowed = frozenset(ProviderKind)
    for space in spaces:
        allowed &= frozenset(
            kind for kind in ProviderKind if space.allows(operation=operation, provider=kind)
        )
        if not allowed:
            return frozenset()
    return allowed


__all__ = [
    "FailClosedProviderRouter",
    "NoCompatibleProviderError",
    "PolicyForbidsGenerationError",
    "ProviderAvailabilityCheck",
    "ProviderCandidate",
    "ProviderRoutingError",
    "ProviderUnavailableError",
]
