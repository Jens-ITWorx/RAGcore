"""PostgreSQL CAS store for the active embedding profile, route, and collection."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, cast
from uuid import UUID

from sqlalchemy import insert, select, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.application.models.selection import (
    EmbeddingSelectionConflict,
    EmbeddingSelectionNotInitialized,
    EmbeddingSelectionOperationResult,
    EmbeddingSelectionState,
    EmbeddingSelectionUnavailable,
)
from ragcore.domain.models import EmbeddingSelection

from .tables import embedding_selection_operations as operations_table
from .tables import embedding_selection_state as state_table

_SINGLETON_ID = 1


class PostgresEmbeddingSelectionStore:
    """One durable active selection, changed only by generation CAS."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def get(self) -> EmbeddingSelectionState:
        try:
            async with self._session_factory() as session:
                row = (
                    (
                        await session.execute(
                            select(state_table).where(state_table.c.singleton_id == _SINGLETON_ID)
                        )
                    )
                    .mappings()
                    .first()
                )
        except SQLAlchemyError as error:
            raise EmbeddingSelectionUnavailable(
                "durable embedding selection could not be read"
            ) from error
        if row is None:
            raise EmbeddingSelectionUnavailable(
                "durable embedding selection row is missing; refusing profile fallback"
            )
        return _decode_state(row)

    async def initialize(self, selection: EmbeddingSelection) -> EmbeddingSelectionState:
        try:
            async with self._session_factory() as session, session.begin():
                row = (
                    (
                        await session.execute(
                            select(state_table)
                            .where(state_table.c.singleton_id == _SINGLETON_ID)
                            .with_for_update()
                        )
                    )
                    .mappings()
                    .first()
                )
                if row is None:
                    raise EmbeddingSelectionUnavailable(
                        "durable embedding selection sentinel is missing"
                    )
                if row["initialized"]:
                    return _decode_state(row)
                await session.execute(
                    update(state_table)
                    .where(state_table.c.singleton_id == _SINGLETON_ID)
                    .values(
                        initialized=True,
                        active_selection=selection.as_dict(),
                        previous_selection=None,
                        updated_at=datetime.now(UTC),
                    )
                )
                return EmbeddingSelectionState(0, selection, None)
        except SQLAlchemyError as error:
            raise EmbeddingSelectionUnavailable(
                "durable embedding selection could not be initialized"
            ) from error

    async def find_operation(
        self,
        operation_id: UUID,
        *,
        request_fingerprint: str,
    ) -> EmbeddingSelectionOperationResult | None:
        try:
            async with self._session_factory() as session:
                row = (
                    (
                        await session.execute(
                            select(operations_table).where(
                                operations_table.c.operation_id == operation_id
                            )
                        )
                    )
                    .mappings()
                    .first()
                )
        except SQLAlchemyError as error:
            raise EmbeddingSelectionUnavailable(
                "embedding selection operation journal could not be read"
            ) from error
        if row is None:
            return None
        if row["request_fingerprint"] != request_fingerprint:
            raise EmbeddingSelectionConflict(
                "operation id was already used for a different embedding selection request"
            )
        try:
            selection = EmbeddingSelection.from_dict(row["result_selection"])
        except ValueError as error:
            raise EmbeddingSelectionUnavailable(
                "embedding selection operation journal is corrupt"
            ) from error
        return EmbeddingSelectionOperationResult(
            operation_id=operation_id,
            generation=int(row["result_generation"]),
            selection=selection,
            replayed=True,
            evidence=cast(Mapping[str, object], row["operation_evidence"]),
        )

    async def compare_and_swap(
        self,
        *,
        expected_generation: int,
        target: EmbeddingSelection,
        operation_id: UUID,
        action: str,
        request_fingerprint: str,
        operation_evidence: Mapping[str, object] | None = None,
    ) -> EmbeddingSelectionOperationResult:
        if action not in {"initialize", "promote", "rollback"}:
            raise ValueError("selection action is not supported")
        if operation_id.int == 0:
            raise ValueError("operation id must not be nil")
        if len(request_fingerprint) != 64 or any(
            value not in "0123456789abcdef" for value in request_fingerprint
        ):
            raise ValueError("request fingerprint must be a SHA-256 digest")
        try:
            async with self._session_factory() as session, session.begin():
                row = (
                    (
                        await session.execute(
                            select(state_table)
                            .where(state_table.c.singleton_id == _SINGLETON_ID)
                            .with_for_update()
                        )
                    )
                    .mappings()
                    .first()
                )
                if row is None:
                    raise EmbeddingSelectionUnavailable(
                        "durable embedding selection row is missing; refusing profile fallback"
                    )
                existing = (
                    (
                        await session.execute(
                            select(operations_table).where(
                                operations_table.c.operation_id == operation_id
                            )
                        )
                    )
                    .mappings()
                    .first()
                )
                if existing is not None:
                    if (
                        existing["action"] != action
                        or existing["expected_generation"] != expected_generation
                        or existing["request_fingerprint"] != request_fingerprint
                    ):
                        raise EmbeddingSelectionConflict(
                            "operation id was already used for a different selection request"
                        )
                    result_selection = EmbeddingSelection.from_dict(existing["result_selection"])
                    return EmbeddingSelectionOperationResult(
                        operation_id=operation_id,
                        generation=int(existing["result_generation"]),
                        selection=result_selection,
                        replayed=True,
                        evidence=cast(Mapping[str, object], existing["operation_evidence"]),
                    )
                if action == "initialize":
                    if row["initialized"]:
                        raise EmbeddingSelectionConflict(
                            "durable embedding selection is already initialized"
                        )
                    if int(row["generation"]) != expected_generation:
                        raise EmbeddingSelectionConflict("embedding selection generation is stale")
                    next_generation = expected_generation
                    update_result = cast(
                        CursorResult[Any],
                        await session.execute(
                            update(state_table)
                            .where(
                                state_table.c.singleton_id == _SINGLETON_ID,
                                state_table.c.generation == expected_generation,
                                state_table.c.initialized.is_(False),
                            )
                            .values(
                                generation=next_generation,
                                initialized=True,
                                active_selection=target.as_dict(),
                                previous_selection=None,
                                updated_at=datetime.now(UTC),
                            )
                        ),
                    )
                else:
                    state = _decode_state(row)
                    if state.generation != expected_generation:
                        raise EmbeddingSelectionConflict("embedding selection generation is stale")
                    if action == "rollback" and state.previous != target:
                        raise EmbeddingSelectionConflict(
                            "rollback target is not the persisted prior selection"
                        )
                    next_generation = state.generation + 1
                    update_result = cast(
                        CursorResult[Any],
                        await session.execute(
                            update(state_table)
                            .where(
                                state_table.c.singleton_id == _SINGLETON_ID,
                                state_table.c.generation == expected_generation,
                                state_table.c.initialized.is_(True),
                            )
                            .values(
                                generation=next_generation,
                                active_selection=target.as_dict(),
                                previous_selection=state.active.as_dict(),
                                updated_at=datetime.now(UTC),
                            )
                        ),
                    )
                if update_result.rowcount != 1:
                    raise EmbeddingSelectionConflict(
                        "embedding selection state changed during compare-and-swap"
                    )
                await session.execute(
                    insert(operations_table).values(
                        operation_id=operation_id,
                        action=action,
                        expected_generation=expected_generation,
                        request_fingerprint=request_fingerprint,
                        result_generation=next_generation,
                        result_selection=target.as_dict(),
                        operation_evidence=dict(operation_evidence or {}),
                        created_at=datetime.now(UTC),
                    )
                )
                return EmbeddingSelectionOperationResult(
                    operation_id=operation_id,
                    generation=next_generation,
                    selection=target,
                    evidence=dict(operation_evidence or {}),
                )
        except SQLAlchemyError as error:
            raise EmbeddingSelectionUnavailable(
                "durable embedding selection could not be changed"
            ) from error


def _decode_state(row: Any) -> EmbeddingSelectionState:
    mapping = cast(dict[str, Any], row)
    if not mapping["initialized"]:
        raise EmbeddingSelectionNotInitialized(
            "durable embedding selection has not been bootstrapped"
        )
    try:
        active = EmbeddingSelection.from_dict(mapping["active_selection"])
        previous_raw = mapping["previous_selection"]
        previous = EmbeddingSelection.from_dict(previous_raw) if previous_raw is not None else None
        return EmbeddingSelectionState(
            generation=int(mapping["generation"]), active=active, previous=previous
        )
    except (KeyError, TypeError, ValueError) as error:
        raise EmbeddingSelectionUnavailable("durable embedding selection is corrupt") from error


__all__ = ["PostgresEmbeddingSelectionStore"]
