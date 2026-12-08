"""Validate compose.production.yaml renders correctly against real Docker
Compose -- the exact command the M6-06 backlog task specifies as this
task's own validation."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSE_TIMEOUT_SECONDS = 60


def _has_docker_compose() -> bool:
    return shutil.which("docker") is not None


@pytest.fixture(scope="module")
def production_config() -> dict:
    if not _has_docker_compose():
        pytest.skip("docker compose not available")
    env_path = REPO_ROOT / ".env"
    created = not env_path.exists()
    if created:
        example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
        placeholder_secret = "test-secret-value-with-at-least-32-characters!!"
        env_path.write_text(
            example.replace("replace-with-at-least-32-random-characters", placeholder_secret)
            .replace("replace-me", placeholder_secret)
            .replace("replace-with-independent-random-pepper", placeholder_secret)
            .replace("RAGCORE_TRUSTED_PROXY_IPS=\n", "RAGCORE_TRUSTED_PROXY_IPS=172.30.50.2\n"),
            encoding="utf-8",
        )
    try:
        result = subprocess.run(
            [  # noqa: S607 -- trusted fixed argv, no untrusted input
                "docker",
                "compose",
                "-f",
                "compose.yaml",
                "-f",
                "compose.production.yaml",
                "config",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=COMPOSE_TIMEOUT_SECONDS,
            check=True,
        )
    finally:
        if created:
            env_path.unlink(missing_ok=True)
    return yaml.safe_load(result.stdout)


def test_only_app_publishes_a_port(production_config: dict) -> None:
    # MCP carries bearer tokens and is reachable only through the TLS proxy
    # network in production (M11-01); postgres/qdrant are never published.
    services = production_config["services"]
    published = {name for name, service in services.items() if "ports" in service}
    assert published == {"app"}


def test_mcp_is_reachable_only_on_the_proxy_network(production_config: dict) -> None:
    mcp = production_config["services"]["mcp"]
    assert "ports" not in mcp
    assert "ragcore-mcp" in mcp["networks"]["proxy"]["aliases"]
    assert mcp["environment"]["RAGCORE_TRUSTED_PROXY_IPS"] == "172.30.50.2"


def test_app_host_port_is_loopback_only(production_config: dict) -> None:
    published = production_config["services"]["app"]["ports"]
    assert published == [
        {
            "mode": "ingress",
            "target": 8080,
            "published": "8088",
            "protocol": "tcp",
            "host_ip": "127.0.0.1",
        }
    ]


def test_app_uses_the_dedicated_external_proxy_network(production_config: dict) -> None:
    app_networks = production_config["services"]["app"]["networks"]
    assert "proxy" in app_networks
    assert "ragcore-app" in app_networks["proxy"]["aliases"]
    assert production_config["networks"]["proxy"]["external"] is True


def test_production_server_has_no_wildcard_proxy_trust(production_config: dict) -> None:
    app = production_config["services"]["app"]
    assert app["command"] == ["python", "-m", "ragcore.main"]
    assert app["environment"]["RAGCORE_TRUSTED_PROXY_IPS"] == "172.30.50.2"


def test_backend_network_stays_internal(production_config: dict) -> None:
    assert production_config["networks"]["backend"]["internal"] is True


def test_app_worker_and_mcp_have_resource_limits(production_config: dict) -> None:
    for name in ("app", "worker", "mcp"):
        limits = production_config["services"][name]["deploy"]["resources"]["limits"]
        assert limits["cpus"]
        assert limits["memory"]


def test_app_worker_and_mcp_run_read_only_with_no_new_privileges(production_config: dict) -> None:
    for name in ("app", "worker", "mcp"):
        service = production_config["services"][name]
        assert service["read_only"] is True
        assert "no-new-privileges:true" in service["security_opt"]


def test_app_worker_and_mcp_load_values_from_the_real_env_file(production_config: dict) -> None:
    # docker compose config resolves env_file directives into `environment`
    # rather than preserving an `env_file` key, so this proves the fixture's
    # generated .env (not the insecure .env.example placeholders) actually
    # supplied the value.
    for name in ("app", "worker", "mcp"):
        env = production_config["services"][name]["environment"]
        assert env["RAGCORE_SECRET_KEY"] == "test-secret-value-with-at-least-32-characters!!"


def test_app_worker_and_mcp_are_forced_into_production_mode(production_config: dict) -> None:
    # .env.example (still loaded by the base compose.yaml for local-dev
    # convenience) sets RAGCORE_ENV=development; the production overlay must
    # force it back to "production" regardless, or an operator who copies
    # .env.example to .env without touching RAGCORE_ENV would silently
    # deploy with every fail-closed Settings check disabled.
    for name in ("app", "worker", "mcp"):
        env = production_config["services"][name]["environment"]
        assert env["RAGCORE_ENV"] == "production"


def test_postgres_and_qdrant_never_publish_a_port_in_the_base_topology() -> None:
    if not _has_docker_compose():
        pytest.skip("docker compose not available")
    result = subprocess.run(
        ["docker", "compose", "-f", "compose.yaml", "config"],  # noqa: S607
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=COMPOSE_TIMEOUT_SECONDS,
        check=True,
    )
    services = yaml.safe_load(result.stdout)["services"]
    for name in ("postgres", "qdrant"):
        assert "ports" not in services[name]
    # Development publishes MCP for local clients, but never beyond loopback.
    assert [port["host_ip"] for port in services["mcp"]["ports"]] == ["127.0.0.1"]


def test_production_config_fails_closed_without_a_real_env_file() -> None:
    if not _has_docker_compose():
        pytest.skip("docker compose not available")
    env_path = REPO_ROOT / ".env"
    assert not env_path.exists(), "a real .env exists; cannot prove the fail-closed path"
    result = subprocess.run(
        ["docker", "compose", "-f", "compose.yaml", "-f", "compose.production.yaml", "config"],  # noqa: S607
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=COMPOSE_TIMEOUT_SECONDS,
        check=False,
    )
    assert result.returncode != 0
    assert ".env" in result.stderr
