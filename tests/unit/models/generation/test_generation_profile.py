from __future__ import annotations

from uuid import UUID, uuid4

import pytest

from ragcore.domain.control.entities import DataPolicy
from ragcore.domain.models import GenerationProfile, GenerationProfileError, GenerationProvider


def _profile(**overrides: object) -> GenerationProfile:
    values: dict[str, object] = {
        "id": uuid4(),
        "profile": "answer-hybrid",
        "version": "v1",
        "provider": GenerationProvider.OLLAMA,
        "model_identifier": "llama3.1:8b-instruct-q4_0",
        "model_digest": "a" * 64,
        "context_limit": 8192,
        "max_output_tokens": 1024,
        "temperature": 0.4,
        "data_policy": DataPolicy.LOCAL_ONLY,
    }
    values.update(overrides)
    return GenerationProfile(**values)


def test_valid_profile_is_accepted() -> None:
    profile = _profile()
    assert profile.provider is GenerationProvider.OLLAMA
    assert profile.data_policy is DataPolicy.LOCAL_ONLY


def test_profile_rejects_nil_id() -> None:
    with pytest.raises(GenerationProfileError):
        _profile(id=UUID(int=0))


@pytest.mark.parametrize("bad_id", ["not a safe id!", "Also-Not-Safe", ""])
def test_profile_rejects_unsafe_profile_or_version(bad_id: str) -> None:
    with pytest.raises(GenerationProfileError):
        _profile(profile=bad_id)
    with pytest.raises(GenerationProfileError):
        _profile(version=bad_id)


def test_profile_rejects_floating_model_tags() -> None:
    with pytest.raises(GenerationProfileError):
        _profile(model_identifier="llama3.1:latest")
    with pytest.raises(GenerationProfileError):
        _profile(model_identifier="llama3.1:stable")


def test_profile_requires_a_pinned_sha256_digest() -> None:
    with pytest.raises(GenerationProfileError):
        _profile(model_digest="not-a-digest")


def test_max_output_tokens_must_not_exceed_context_limit() -> None:
    with pytest.raises(GenerationProfileError):
        _profile(context_limit=100, max_output_tokens=200)


@pytest.mark.parametrize("temperature", [-0.1, 2.1, float("nan"), float("inf")])
def test_temperature_must_be_within_bounds(temperature: float) -> None:
    with pytest.raises(GenerationProfileError):
        _profile(temperature=temperature)


@pytest.mark.parametrize("policy", [DataPolicy.RETRIEVAL_ONLY, DataPolicy.NO_GENERATION])
def test_profile_rejects_space_only_data_policies(policy: DataPolicy) -> None:
    with pytest.raises(GenerationProfileError):
        _profile(data_policy=policy)


@pytest.mark.parametrize(
    "policy", [DataPolicy.LOCAL_ONLY, DataPolicy.LOCAL_PREFERRED, DataPolicy.CLOUD_ALLOWED]
)
def test_profile_accepts_generation_eligible_data_policies(policy: DataPolicy) -> None:
    profile = _profile(data_policy=policy)
    assert profile.data_policy is policy


def test_resolve_data_policy_never_broadens_beyond_the_profile() -> None:
    profile = _profile(data_policy=DataPolicy.LOCAL_ONLY)
    assert profile.resolve_data_policy(DataPolicy.CLOUD_ALLOWED) is DataPolicy.LOCAL_ONLY
    assert profile.resolve_data_policy(DataPolicy.LOCAL_PREFERRED) is DataPolicy.LOCAL_ONLY
    assert profile.resolve_data_policy(DataPolicy.LOCAL_ONLY) is DataPolicy.LOCAL_ONLY
    assert profile.resolve_data_policy(None) is DataPolicy.LOCAL_ONLY


def test_resolve_data_policy_can_narrow_a_looser_profile() -> None:
    profile = _profile(data_policy=DataPolicy.CLOUD_ALLOWED)
    assert profile.resolve_data_policy(DataPolicy.LOCAL_ONLY) is DataPolicy.LOCAL_ONLY
    assert profile.resolve_data_policy(None) is DataPolicy.CLOUD_ALLOWED


def test_resolve_data_policy_rejects_a_non_generation_request() -> None:
    profile = _profile()
    with pytest.raises(GenerationProfileError):
        profile.resolve_data_policy(DataPolicy.NO_GENERATION)


def test_resolve_temperature_never_exceeds_the_profile_ceiling() -> None:
    profile = _profile(temperature=0.4)
    assert profile.resolve_temperature(1.5) == pytest.approx(0.4)
    assert profile.resolve_temperature(0.1) == pytest.approx(0.1)
    assert profile.resolve_temperature(None) == pytest.approx(0.4)


def test_resolve_temperature_rejects_invalid_requests() -> None:
    profile = _profile()
    with pytest.raises(GenerationProfileError):
        profile.resolve_temperature(-1.0)
    with pytest.raises(GenerationProfileError):
        profile.resolve_temperature(float("nan"))


def test_resolve_max_output_tokens_never_exceeds_the_profile_cap() -> None:
    profile = _profile(max_output_tokens=1024)
    assert profile.resolve_max_output_tokens(4096) == 1024
    assert profile.resolve_max_output_tokens(256) == 256
    assert profile.resolve_max_output_tokens(None) == 1024


def test_resolve_max_output_tokens_rejects_invalid_requests() -> None:
    profile = _profile()
    with pytest.raises(GenerationProfileError):
        profile.resolve_max_output_tokens(0)
    with pytest.raises(GenerationProfileError):
        profile.resolve_max_output_tokens(-5)
