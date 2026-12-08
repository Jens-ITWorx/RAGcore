from __future__ import annotations

from uuid import uuid4

import pytest

from ragcore.web.query_lab.models import (
    AnswerabilityTrace,
    CandidateBackendLabel,
    CandidateTrace,
    ContextTrace,
    FusionTrace,
    InclusionState,
    ParentExpansionTrace,
    QueryLabFilterRequest,
    QueryLabQuery,
    QueryLabTrace,
    RerankTrace,
    RevisionTrace,
    preview,
)


def _candidate(**overrides: object) -> CandidateTrace:
    values = {
        "rank": 1,
        "chunk_id": uuid4(),
        "document_id": uuid4(),
        "space_id": uuid4(),
        "backend": CandidateBackendLabel.DENSE,
        "score": 0.5,
        "score_label": "similarity_score",
        "content_type": "text/plain",
        "trust_level": "source",
        "language": "en",
        "text_preview": "hello",
        "text_truncated": False,
        "inclusion": InclusionState.INCLUDED,
        "reason": "selected_for_fusion",
    }
    values.update(overrides)
    return CandidateTrace(**values)


def test_query_rejects_empty_and_oversized_text() -> None:
    with pytest.raises(ValueError):
        QueryLabQuery(query="   ")
    with pytest.raises(ValueError):
        QueryLabQuery(query="x" * 8001)


def test_query_rejects_duplicate_requested_spaces() -> None:
    space_id = uuid4()
    with pytest.raises(ValueError):
        QueryLabQuery(query="test", requested_space_ids=(space_id, space_id))


def test_query_rejects_unsafe_profile() -> None:
    with pytest.raises(ValueError):
        QueryLabQuery(query="test", profile="not a safe id!")


def test_filter_request_bounds_cardinality() -> None:
    with pytest.raises(ValueError):
        QueryLabFilterRequest(content_types=tuple(f"type-{i}" for i in range(51)))


def test_preview_truncates_and_flags() -> None:
    text, truncated = preview("a" * 500, 400)
    assert len(text) == 400
    assert truncated is True
    text, truncated = preview("short", 400)
    assert text == "short"
    assert truncated is False


def test_candidate_trace_rejects_unsafe_reason_code() -> None:
    with pytest.raises(ValueError):
        _candidate(reason="not a safe code!")


def test_candidate_trace_rejects_oversized_preview() -> None:
    with pytest.raises(ValueError):
        _candidate(text_preview="a" * 401)


def test_fusion_trace_bounds_display_candidates() -> None:
    with pytest.raises(ValueError):
        FusionTrace(candidates=tuple(_candidate(rank=i) for i in range(1, 22)), suppressed_count=0)


def test_fusion_trace_rejects_negative_suppressed_count() -> None:
    with pytest.raises(ValueError):
        FusionTrace(candidates=(), suppressed_count=-1)


def test_rerank_trace_rejects_unknown_state() -> None:
    with pytest.raises(ValueError):
        RerankTrace(state="bogus", degradation_code=None, candidates=(), elapsed_ms=1.0)


def test_answerability_trace_requires_at_least_one_reason() -> None:
    with pytest.raises(ValueError):
        AnswerabilityTrace(
            status="not_answerable",
            reasons=(),
            evidence_count=0,
            document_diversity=0,
            source_independence=0,
            facet_coverage_ratio=0.0,
            thresholds_version="v1",
        )


def test_context_trace_requires_positive_max_tokens() -> None:
    with pytest.raises(ValueError):
        ContextTrace(token_count=0, max_context_tokens=0, block_count=0, citation_ids=())


def test_parent_expansion_trace_rejects_negative_counts() -> None:
    with pytest.raises(ValueError):
        ParentExpansionTrace(expanded_count=-1, skipped_count=0, total_expansion_tokens=0)


def _full_trace(**overrides: object) -> QueryLabTrace:
    from ragcore.web.query_lab.models import EffectiveFilterTrace

    values: dict[str, object] = {
        "retrieval_run_id": uuid4(),
        "query": "example query",
        "profile": "hybrid-v1",
        "effective_filters": EffectiveFilterTrace(
            requested_space_ids=(),
            effective_space_ids=(),
            denied_space_ids=(),
            trust_required_space_ids=(),
            requested_content_types=(),
            applied_content_types=(),
            requested_languages=(),
            applied_languages=(),
            unsupported_filter_fields=(),
        ),
        "dense_candidates": (),
        "sparse_candidates": (),
        "fusion": FusionTrace(candidates=(), suppressed_count=0),
        "rerank": RerankTrace(
            state="skipped", degradation_code=None, candidates=(), elapsed_ms=0.0
        ),
        "parent_expansion": ParentExpansionTrace(0, 0, 0),
        "context": ContextTrace(
            token_count=0, max_context_tokens=100, block_count=0, citation_ids=()
        ),
        "answerability": AnswerabilityTrace(
            status="not_answerable",
            reasons=("insufficient_evidence",),
            evidence_count=0,
            document_diversity=0,
            source_independence=0,
            facet_coverage_ratio=0.0,
            thresholds_version="v1",
        ),
        "citations": (),
        "timings_ms": {},
        "revisions": RevisionTrace(None, None, "technical/v1", None, "v1"),
        "degraded": False,
        "degradation_codes": (),
    }
    values.update(overrides)
    return QueryLabTrace(**values)


def test_trace_rejects_unsafe_timing_name() -> None:
    with pytest.raises(ValueError):
        _full_trace(timings_ms={"not a safe name": 1.0})


def test_trace_rejects_negative_timing() -> None:
    with pytest.raises(ValueError):
        _full_trace(timings_ms={"embed_query": -1.0})


def test_trace_rejects_duplicate_degradation_codes() -> None:
    with pytest.raises(ValueError):
        _full_trace(degradation_codes=("backend_timeout", "backend_timeout"))


def test_trace_rejects_too_many_citations() -> None:
    from ragcore.web.query_lab.models import CitationTrace

    citations = tuple(
        CitationTrace(
            id=uuid4(),
            document_id=uuid4(),
            document_version_id=uuid4(),
            chunk_id=uuid4(),
            excerpt_preview="text",
            excerpt_truncated=False,
            excerpt_sha256="0" * 64,
            location={},
            source_uri="ragcore://source/x",
        )
        for _ in range(21)
    )
    with pytest.raises(ValueError):
        _full_trace(citations=citations)


def test_trace_accepts_a_well_formed_minimal_result() -> None:
    trace = _full_trace()
    assert trace.degraded is False
