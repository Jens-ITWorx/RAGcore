"""safe_attributes: sensitive query/document text is absent by default."""

from __future__ import annotations

from ragcore.platform.telemetry import safe_attributes


def test_sensitive_keys_are_dropped_entirely() -> None:
    result = safe_attributes(
        {
            "query": "what is the secret plan",
            "document": "confidential contents",
            "prompt": "system prompt text",
            "answer": "the generated answer",
            "excerpt": "a citation excerpt",
            "duration_ms": 12.5,
        }
    )
    assert result == {"duration_ms": 12.5}


def test_matching_is_case_insensitive_and_substring_based() -> None:
    result = safe_attributes(
        {"UserQuery": "text", "Document_Id_Content": "text", "status_code": 200}
    )
    assert result == {"status_code": 200}


def test_unsupported_value_types_are_dropped() -> None:
    result = safe_attributes({"safe_number": 1, "unsafe_dict": {"a": 1}, "unsafe_list": [1, 2]})
    assert result == {"safe_number": 1}


def test_boolean_and_string_values_pass_through() -> None:
    result = safe_attributes({"degraded": True, "operation": "search"})
    assert result == {"degraded": True, "operation": "search"}


def test_empty_attributes_produce_an_empty_result() -> None:
    assert safe_attributes({}) == {}
