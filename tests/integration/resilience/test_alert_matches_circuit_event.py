"""ops/alerts/provider_circuit_open.yaml stays in sync with the real code."""

from __future__ import annotations

from pathlib import Path

import yaml

from ragcore.infrastructure.models.resilience import CIRCUIT_OPEN_EVENT


def _alert_document() -> dict[str, object]:
    path = Path(__file__).parents[3] / "ops" / "alerts" / "provider_circuit_open.yaml"
    return yaml.safe_load(path.read_text())


def test_alert_file_exists_and_parses() -> None:
    document = _alert_document()
    assert document["alert"] == "ProviderCircuitOpen"
    assert document["severity"] == "warning"


def test_alert_signal_event_matches_the_literal_logged_event_name() -> None:
    document = _alert_document()
    signal = document["signal"]
    assert signal["type"] == "log_event"
    # This is the actual regression guard: if CIRCUIT_OPEN_EVENT is ever
    # renamed in code without updating the alert, this test fails instead
    # of the alert silently going stale and never firing again.
    assert signal["event"] == CIRCUIT_OPEN_EVENT


def test_alert_declares_the_expected_fields() -> None:
    document = _alert_document()
    fields = document["signal"]["fields"]
    assert set(fields) == {"provider", "from_state", "to_state"}
