"""Explain a Query Lab trace to an operator without re-deriving retrieval.

Everything here is a pure function of a ``QueryLabTrace`` (plus the space
names the catalog already showed the operator): which state the run ended in,
what a truthful next step is, how requested scope compares to effective
scope, and the stage timings in pipeline order. Nothing is invented -- an
unknown degradation code is reported as-is with a generic explanation, an
inactive stage is left out rather than shown as zero, and an unknown space
keeps its identifier instead of acquiring a name.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from .models import QueryLabTrace

RunState = Literal["evidence", "no_results", "restricted", "degraded", "error"]
Tone = Literal["ok", "warn", "error", "info", "neutral"]

_SYSTEM_HEALTH = "/admin/system"
_PROFILES = "/admin/profiles"
_DOCUMENTS = "/admin/documents"
_JOBS = "/admin/jobs"
# Grants are managed per space, from the space list.
_SPACES = "/admin/control/spaces"


@dataclass(frozen=True, slots=True)
class NextAction:
    label: str
    href: str


@dataclass(frozen=True, slots=True)
class RunGuidance:
    """The run's outcome in one sentence, plus what the operator can do next."""

    state: RunState
    tone: Tone
    title: str
    message: str
    actions: tuple[NextAction, ...]
    evidence_available: bool
    codes: tuple[str, ...] = ()

    @property
    def is_alert(self) -> bool:
        return self.state in {"restricted", "degraded", "error"}


@dataclass(frozen=True, slots=True)
class ScopeRow:
    space_id: UUID
    label: str
    requested: bool
    searched: bool
    trust_required: bool


@dataclass(frozen=True, slots=True)
class StageTiming:
    key: str
    label: str
    elapsed_ms: float
    relative: float


# Pipeline order of the executor's timing keys. Dense and sparse search run
# side by side, so stage times are not additive wall-clock time.
_STAGE_LABELS: tuple[tuple[str, str], ...] = (
    ("embedding_profile_lookup", "Embedding selection"),
    ("embed_query", "Query embedding"),
    ("dense_search", "Dense search"),
    ("sparse_search", "Sparse search"),
    ("rerank", "Reranking"),
    ("parent_expansion", "Parent expansion"),
    ("context_assembly", "Context assembly"),
    ("answerability", "Answerability"),
)

_SCOPE_CODES = frozenset(
    {"candidate_scope_mismatch", "candidate_contract_violation", "invalid_candidate_provenance"}
)
_INDEX_CODES = frozenset(
    {
        "candidate_profile_mismatch",
        "candidate_embedding_space_mismatch",
        "collection_profile_mismatch",
        "inactive_collection_profile",
        "invalid_collection_profile",
    }
)
_BACKEND_CODES = frozenset({"qdrant_unavailable", "backend_timeout"})
_EMBEDDING_CODES = frozenset({"embedding_selection_unavailable", "embedding_provider_unavailable"})
_VERSION_CODES = frozenset({"searchable_versions_unavailable"})
_KNOWN_CODES = (
    _SCOPE_CODES
    | _INDEX_CODES
    | _BACKEND_CODES
    | _EMBEDDING_CODES
    | _VERSION_CODES
    | frozenset({"no_active_embedding_profile"})
)


def _short(space_id: UUID) -> str:
    return f"{str(space_id)[:8]}…"


def scope_rows(trace: QueryLabTrace, space_names: Mapping[UUID, str]) -> tuple[ScopeRow, ...]:
    """Requested and effective spaces side by side; effective spaces first."""

    filters = trace.effective_filters
    requested = set(filters.requested_space_ids)
    effective = set(filters.effective_space_ids)
    trust = set(filters.trust_required_space_ids)
    ordered = list(filters.effective_space_ids) + [
        space_id for space_id in filters.requested_space_ids if space_id not in effective
    ]
    return tuple(
        ScopeRow(
            space_id=space_id,
            # Only effective spaces are named: an ungranted space keeps the
            # identifier the operator typed or picked, nothing more.
            label=(space_names.get(space_id) or _short(space_id))
            if space_id in effective
            else _short(space_id),
            requested=space_id in requested,
            searched=space_id in effective,
            trust_required=space_id in trust,
        )
        for space_id in ordered
    )


def stage_timings(trace: QueryLabTrace) -> tuple[StageTiming, ...]:
    """Recorded stage timings in pipeline order; an inactive rerank is omitted."""

    rerank_ran = trace.rerank.state != "skipped"
    known = dict(_STAGE_LABELS)
    keys = [key for key, _ in _STAGE_LABELS if key in trace.timings_ms]
    keys += sorted(key for key in trace.timings_ms if key not in known)
    if not rerank_ran:
        keys = [key for key in keys if key != "rerank"]
    slowest = max((trace.timings_ms[key] for key in keys), default=0.0)
    return tuple(
        StageTiming(
            key=key,
            label=known.get(key, key.replace("_", " ")),
            elapsed_ms=float(trace.timings_ms[key]),
            relative=(float(trace.timings_ms[key]) / slowest) if slowest > 0 else 0.0,
        )
        for key in keys
    )


def citation_anchors(trace: QueryLabTrace) -> dict[UUID, UUID]:
    """Chunk id -> citation id for every chunk the final context really cites."""

    return {citation.chunk_id: citation.id for citation in trace.citations}


def _surviving_backend(trace: QueryLabTrace) -> str | None:
    if trace.dense_candidates and not trace.sparse_candidates:
        return "dense"
    if trace.sparse_candidates and not trace.dense_candidates:
        return "sparse"
    return None


def _degraded_guidance(trace: QueryLabTrace) -> RunGuidance:
    codes = set(trace.degradation_codes)
    evidence = bool(trace.fusion.candidates)
    survivor = _surviving_backend(trace)
    remainder = (
        f" The {survivor} results below are real, but ranked by one signal instead of two."
        if evidence and survivor
        else (" The evidence below is real but incomplete." if evidence else "")
    )
    actions: list[NextAction] = [NextAction("Check System Health", _SYSTEM_HEALTH)]
    if "no_active_embedding_profile" in codes:
        message = (
            "No embedding profile is active, so neither search backend could run. "
            "Production search fails the same way."
        )
        actions = [NextAction("Activate an embedding profile", _PROFILES), *actions]
    elif codes & _EMBEDDING_CODES:
        message = (
            "The embedding selection or provider did not produce a query vector, so retrieval "
            "stopped rather than guess a model. Production search fails the same way."
        )
    elif codes & _SCOPE_CODES:
        message = (
            "A search backend returned candidates outside your effective scope or without valid "
            "provenance, so all of that backend's candidates were discarded." + remainder
        )
    elif codes & _INDEX_CODES:
        message = (
            "The index does not match the active embedding selection, so the affected backend's "
            "candidates were discarded." + remainder
        )
        actions = [NextAction("Review profile activation", _PROFILES), *actions]
    elif codes & _VERSION_CODES:
        message = (
            "PostgreSQL could not confirm which document versions are current, so no "
            "candidate was shown rather than risk superseded or retired content. Production "
            "search fails the same way." + remainder
        )
    elif codes & _BACKEND_CODES:
        message = "A search backend was unavailable or timed out." + remainder
    else:
        message = "A retrieval stage reported a degradation." + remainder
    groups = sum(
        bool(codes & group)
        for group in (
            _SCOPE_CODES,
            _INDEX_CODES,
            _BACKEND_CODES,
            _EMBEDDING_CODES,
            _VERSION_CODES,
            frozenset({"no_active_embedding_profile"}),
        )
    )
    if groups > 1 or (groups and codes - _KNOWN_CODES):
        message += " More than one kind of problem was reported; every code is listed."
    return RunGuidance(
        state="degraded",
        tone="error",
        title="Degraded run",
        message=message,
        actions=tuple(actions),
        evidence_available=evidence,
        codes=trace.degradation_codes,
    )


def guidance_for(trace: QueryLabTrace) -> RunGuidance:
    """Classify a completed run; restricted wins over degraded wins over empty."""

    filters = trace.effective_filters
    if not filters.effective_space_ids:
        # Effective scope is requested ∩ granted: an empty request searches
        # nothing for a human operator, it never means "everything granted".
        if filters.requested_space_ids:
            message = (
                "None of the requested knowledge spaces are granted to you for search, active and "
                "policy-compatible, so nothing was searched. Select a space you are granted, or "
                "ask a workspace administrator for a grant."
            )
        else:
            message = (
                "No knowledge space was selected, so nothing was searched. Select one or more "
                "spaces you are granted and run the query again."
            )
        return RunGuidance(
            state="restricted",
            tone="warn",
            title="Nothing searched",
            message=message,
            actions=(NextAction("Review space grants", _SPACES),),
            evidence_available=False,
        )
    if trace.degraded:
        return _degraded_guidance(trace)
    if not trace.fusion.candidates:
        return RunGuidance(
            state="no_results",
            tone="neutral",
            title="No results",
            message=(
                "No published chunk in the effective spaces matched the query and filters. "
                "Broaden or remove filters, rephrase the query, or check that the documents you "
                "expect are published."
            ),
            actions=(
                NextAction("Check documents", _DOCUMENTS),
                NextAction("Check ingestion jobs", _JOBS),
            ),
            evidence_available=False,
        )
    status = trace.answerability.status
    if status == "answerable":
        return RunGuidance(
            state="evidence",
            tone="ok",
            title="Evidence found",
            message=(
                "The ranked evidence meets the answerability thresholds; a grounded answer would "
                "cite the context below."
            ),
            actions=(),
            evidence_available=True,
        )
    if status == "not_answerable":
        message = (
            "Evidence was retrieved, but it does not meet the answerability thresholds, so a "
            "grounded answer would abstain. Inspect the ranking to see why."
        )
    else:
        message = (
            "Evidence was retrieved, but it only partly supports an answer. Inspect the ranking "
            "and answerability reasons below."
        )
    return RunGuidance(
        state="evidence",
        tone="warn",
        title="Evidence found, answer limited",
        message=message,
        actions=(),
        evidence_available=True,
    )


def pipeline_failure_guidance() -> RunGuidance:
    """The pipeline raised before producing a trace: there is no evidence to show."""

    return RunGuidance(
        state="error",
        tone="error",
        title="Retrieval failed",
        message=(
            "The retrieval pipeline could not complete this query, so there is no evidence to "
            "show. Your query is kept in the form; check System Health, then run it again."
        ),
        actions=(NextAction("Check System Health", _SYSTEM_HEALTH),),
        evidence_available=False,
    )


__all__ = [
    "NextAction",
    "RunGuidance",
    "ScopeRow",
    "StageTiming",
    "citation_anchors",
    "guidance_for",
    "pipeline_failure_guidance",
    "scope_rows",
    "stage_timings",
]
