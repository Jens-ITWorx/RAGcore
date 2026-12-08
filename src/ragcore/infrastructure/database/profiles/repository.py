"""PostgreSQL-backed persistence for profile-activation decision audit records."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, cast
from uuid import UUID

from sqlalchemy import desc, insert, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragcore.application.profiles.models import ActivationDecision, CandidateAliasTarget
from ragcore.evaluation.metrics.models import GateResult, RegressionFinding, RegressionMetric
from ragcore.evaluation.models import RetrievalRunProfile

from .tables import activation_decisions as decisions_table


def _encode_run_profile(profile: RetrievalRunProfile) -> dict[str, Any]:
    return {
        "embedding_profile_digest": profile.embedding_profile_digest,
        "sparse_profile_version": profile.sparse_profile_version,
        "index_alias": profile.index_alias,
        "index_collection_version": profile.index_collection_version,
        "reranker_profile_digest": profile.reranker_profile_digest,
    }


def _decode_run_profile(raw: Mapping[str, Any]) -> RetrievalRunProfile:
    return RetrievalRunProfile(
        embedding_profile_digest=str(raw["embedding_profile_digest"]),
        sparse_profile_version=str(raw["sparse_profile_version"]),
        index_alias=str(raw["index_alias"]),
        index_collection_version=str(raw["index_collection_version"]),
        reranker_profile_digest=(
            str(raw["reranker_profile_digest"])
            if raw.get("reranker_profile_digest") is not None
            else None
        ),
    )


def _encode_regressions(regressions: tuple[RegressionFinding, ...]) -> list[dict[str, Any]]:
    return [
        {
            "metric": finding.metric.value,
            "tag": finding.tag,
            "baseline_value": finding.baseline_value,
            "candidate_value": finding.candidate_value,
            "delta": finding.delta,
        }
        for finding in regressions
    ]


def _decode_regressions(raw: list[Any]) -> tuple[RegressionFinding, ...]:
    return tuple(
        RegressionFinding(
            metric=RegressionMetric(str(entry["metric"])),
            tag=entry["tag"],
            baseline_value=float(entry["baseline_value"]),
            candidate_value=float(entry["candidate_value"]),
            delta=float(entry["delta"]),
        )
        for entry in raw
    )


def _row_to_decision(row: Any) -> ActivationDecision:
    row = cast(Mapping[str, Any], row)
    gate = GateResult(
        thresholds_version=row["gate_thresholds_version"],
        passed=row["gate_passed"],
        regressions=_decode_regressions(cast(list[Any], row["gate_regressions"])),
    )
    candidate_target: CandidateAliasTarget | None = None
    if row["candidate_alias_name"] is not None:
        candidate_target = CandidateAliasTarget(
            alias_name=row["candidate_alias_name"],
            collection_name=row["candidate_collection_name"],
            version=row["candidate_version"],
            model_digest=row["candidate_model_digest"],
        )
    return ActivationDecision(
        id=row["id"],
        created_at=row["created_at"],
        dataset_id=row["dataset_id"],
        dataset_version=row["dataset_version"],
        baseline_run_id=row["baseline_run_id"],
        candidate_run_id=row["candidate_run_id"],
        baseline_profile=_decode_run_profile(cast(Mapping[str, Any], row["baseline_profile"])),
        candidate_profile=_decode_run_profile(cast(Mapping[str, Any], row["candidate_profile"])),
        gate=gate,
        activated=row["activated"],
        candidate_target=candidate_target,
        index_operation_id=row["index_operation_id"],
        previous_collection=row["previous_collection"],
        rolled_back=row["rolled_back"],
        rolled_back_at=row["rolled_back_at"],
    )


class PostgresActivationDecisionStore:
    """Append-mostly audit log: every field but the rollback pair is immutable."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def save(self, decision: ActivationDecision) -> None:
        target = decision.candidate_target
        async with self._session_factory() as session, session.begin():
            await session.execute(
                insert(decisions_table).values(
                    id=decision.id,
                    created_at=decision.created_at,
                    dataset_id=decision.dataset_id,
                    dataset_version=decision.dataset_version,
                    baseline_run_id=decision.baseline_run_id,
                    candidate_run_id=decision.candidate_run_id,
                    baseline_profile=_encode_run_profile(decision.baseline_profile),
                    candidate_profile=_encode_run_profile(decision.candidate_profile),
                    gate_thresholds_version=decision.gate.thresholds_version,
                    gate_passed=decision.gate.passed,
                    gate_regressions=_encode_regressions(decision.gate.regressions),
                    activated=decision.activated,
                    candidate_alias_name=target.alias_name if target else None,
                    candidate_collection_name=target.collection_name if target else None,
                    candidate_version=target.version if target else None,
                    candidate_model_digest=target.model_digest if target else None,
                    index_operation_id=decision.index_operation_id,
                    previous_collection=decision.previous_collection,
                    rolled_back=decision.rolled_back,
                    rolled_back_at=decision.rolled_back_at,
                )
            )

    async def get(self, decision_id: UUID) -> ActivationDecision | None:
        async with self._session_factory() as session:
            row = (
                (
                    await session.execute(
                        select(decisions_table).where(decisions_table.c.id == decision_id)
                    )
                )
                .mappings()
                .first()
            )
            return _row_to_decision(row) if row is not None else None

    async def list_recent(self, limit: int = 20) -> tuple[ActivationDecision, ...]:
        if not 1 <= limit <= 200:
            raise ValueError("limit is outside the bounded range")
        async with self._session_factory() as session:
            rows = (
                await session.execute(
                    select(decisions_table)
                    .order_by(desc(decisions_table.c.created_at), desc(decisions_table.c.id))
                    .limit(limit)
                )
            ).mappings()
            return tuple(_row_to_decision(row) for row in rows)

    async def mark_rolled_back(self, decision_id: UUID, *, rolled_back_at: datetime) -> None:
        if rolled_back_at.tzinfo is None:
            raise ValueError("rolled_back_at must be timezone-aware")
        async with self._session_factory() as session, session.begin():
            await session.execute(
                update(decisions_table)
                .where(
                    decisions_table.c.id == decision_id,
                    decisions_table.c.activated.is_(True),
                    decisions_table.c.rolled_back.is_(False),
                )
                .values(rolled_back=True, rolled_back_at=rolled_back_at.astimezone(UTC))
            )


__all__ = ["PostgresActivationDecisionStore"]
