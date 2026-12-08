"""Persistence port for activation-decision audit records."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol
from uuid import UUID

from .models import ActivationDecision


class ActivationDecisionStore(Protocol):
    async def save(self, decision: ActivationDecision) -> None: ...

    async def get(self, decision_id: UUID) -> ActivationDecision | None: ...

    async def list_recent(self, limit: int = 20) -> tuple[ActivationDecision, ...]: ...

    async def mark_rolled_back(self, decision_id: UUID, *, rolled_back_at: datetime) -> None: ...


__all__ = ["ActivationDecisionStore"]
