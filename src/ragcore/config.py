"""Validated application configuration and secret handling."""

from __future__ import annotations

import ipaddress
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import UUID

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

DEFAULT_DATABASE_URL = "postgresql+psycopg://ragcore:ragcore@localhost:5432/ragcore"
INSECURE_SECRET_VALUES = {
    "development-only-change-me",
    "development-only-pepper",
    "replace-me",
    "replace-with-at-least-32-random-characters",
    "replace-with-independent-random-pepper",
}
_INSECURE_DATABASE_PASSWORDS = {
    "ragcore",
    "postgres",
    "password",
    "changeme",
    "change-me",
    "admin",
    "root",
    "",
}
HTTP_URL_FIELDS = (
    "qdrant_url",
    "ollama_url",
    "public_base_url",
    "oidc_issuer",
    "otel_exporter_endpoint",
    "modelforge_base_url",
)
STORAGE_FIELDS = ("blob_root", "parsed_root", "temp_root", "model_state_root")


class Settings(BaseSettings):
    """Validated runtime settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="RAGCORE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    env: Literal["development", "test", "rc", "production"] = "development"
    log_level: str = "INFO"
    secret_key: SecretStr = Field(default=SecretStr("development-only-change-me"))
    database_url: str = DEFAULT_DATABASE_URL
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr = Field(default=SecretStr("replace-me"))
    # SHA-256 of a separate, high-entropy token entered interactively by an
    # operator for RC-only embedding selection mutations. The token itself is
    # never stored in deployment configuration or passed on the command line.
    embedding_cutover_operator_id: UUID | None = None
    embedding_cutover_operator_token_sha256: SecretStr | None = None
    ollama_url: str = "http://localhost:11434"
    modelforge_base_url: str = "http://modelforge:8000"
    modelforge_credential_file: Path = Path(".state/secrets/modelforge_embedding_credential")
    modelforge_embedding_capability: Literal["rag.embedding@1"] = "rag.embedding@1"
    # Seeds the first durable embedding selection only. Runtime route changes
    # require a per-profile selection CAS; changing this environment value
    # after selection bootstrap does not remap an active route.
    modelforge_embedding_experiment_route: str | None = None
    blob_root: Path = Path(".state/blobs")
    parsed_root: Path = Path(".state/parsed")
    temp_root: Path = Path(".state/tmp")
    # The explicit allowlist of filesystem roots a Folder (or Git checkout)
    # source may read. Comma-separated absolute paths, e.g.
    # RAGCORE_SOURCE_ROOTS=/mnt/rag-sources,/srv/rag-sources. Empty means no
    # filesystem-backed source may be created or read at all (fail closed):
    # there is deliberately no implicit default root, least of all "/".
    source_roots: Annotated[tuple[Path, ...], NoDecode] = ()
    # Shared by app and worker so both processes see the same active
    # embedding profile; must be a read-write volume mounted into both
    # containers at the same path (see compose.yaml).
    model_state_root: Path = Path(".state/models")
    public_base_url: str = "http://localhost:8088"
    # Only these direct peers may supply X-Forwarded-* metadata. Empty keeps
    # proxy-header processing disabled; production requires an explicit IP or
    # CIDR and rejects wildcard/equivalent trust.
    trusted_proxy_ips: Annotated[tuple[str, ...], NoDecode] = ()
    api_token_pepper: SecretStr = Field(default=SecretStr("development-only-pepper"))
    oidc_issuer: str = "https://auth.example.test/application/o/ragcore/"
    oidc_client_id: str = "ragcore"
    oidc_client_secret: SecretStr = Field(default=SecretStr("replace-me"))
    oidc_group_roles: dict[str, str] = Field(default_factory=dict)
    # Optional: RAGCore is single-tenant-per-deployment for OIDC sessions in
    # V1 -- unset means Authentik SSO is not configured and the /auth/*
    # routes fail closed (503) rather than guessing a workspace.
    oidc_workspace_id: UUID | None = None
    # Optional idempotent first-boot bootstrap: only used when no embedding
    # profile is active yet, and only to register+activate one -- never to
    # overwrite an operator's existing choice. Both must be set together.
    bootstrap_embedding_provider: str | None = None
    bootstrap_embedding_model: str | None = None
    # Bounds concurrent calls into the one local Ollama instance (embedding,
    # reranking and generation all draw from the same budget, since they all
    # ultimately contend for the same local model server).
    model_max_concurrent_calls: int = 4
    model_max_queued_calls: int = 8
    # How many jobs one worker process handles at once. `claim_next` takes its
    # row FOR UPDATE SKIP LOCKED, so extra loops need no coordination beyond
    # the database -- and the model-call budget above still bounds what they
    # can do to Ollama, so raising this cannot stampede the model server.
    # Default 1: an upgrade changes throughput only when asked to.
    worker_concurrency: int = 1
    # How often the worker looks for sources whose interval has elapsed. This
    # is the resolution of the schedule, not the schedule itself: a source
    # syncs on its own sync_interval_seconds, and NULL there (the default)
    # means it never syncs on a timer at all.
    sync_scheduler_interval_seconds: float = 60.0
    # OpenTelemetry is opt-in: the app and worker must both start cleanly
    # with no collector present. When enabled, both export OTLP/HTTP to the
    # same endpoint (e.g. an otel-collector sidecar or a real backend).
    otel_enabled: bool = False
    otel_exporter_endpoint: str = "http://localhost:4318"
    # Internal port the read-only MCP adapter listens on (its own process/
    # service, see compose.yaml's `mcp` service and ragcore-mcp entrypoint).
    mcp_port: int = 8090

    @field_validator("trusted_proxy_ips", mode="before")
    @classmethod
    def parse_trusted_proxy_ips(cls, value: object) -> tuple[str, ...]:
        if value is None or value == "":
            return ()
        if isinstance(value, str):
            raw = [item.strip() for item in value.split(",")]
        elif isinstance(value, (list, tuple)):
            raw = [str(item).strip() for item in value]
        else:
            raise ValueError("trusted_proxy_ips must be a comma-separated IP/CIDR list")

        normalized: list[str] = []
        for item in (entry for entry in raw if entry):
            if item == "*":
                raise ValueError("trusted_proxy_ips must not use wildcard trust")
            try:
                if "/" in item:
                    network = ipaddress.ip_network(item, strict=False)
                    if network.prefixlen == 0:
                        raise ValueError("trusted_proxy_ips must not trust the entire internet")
                    candidate = str(network)
                else:
                    address = ipaddress.ip_address(item)
                    if address.is_unspecified:
                        raise ValueError("trusted_proxy_ips must not use an unspecified address")
                    candidate = str(address)
            except ValueError as error:
                raise ValueError(
                    f"trusted_proxy_ips contains an invalid IP/CIDR: {item}"
                ) from error
            if candidate not in normalized:
                normalized.append(candidate)
        return tuple(normalized)

    @field_validator("source_roots", mode="before")
    @classmethod
    def parse_source_roots(cls, value: object) -> tuple[Path, ...]:
        """Accept the comma-separated environment form and validate every root
        once, at startup, with the same domain rule the connectors enforce."""

        from ragcore.domain.sources import SourceRootError, normalize_allowed_roots

        if value is None or value == "":
            return ()
        raw: list[str]
        if isinstance(value, str):
            raw = [item.strip() for item in value.split(",")]
        elif isinstance(value, (list, tuple)):
            raw = [str(item).strip() for item in value]
        else:
            raise ValueError("source_roots must be a comma-separated list of absolute paths")
        entries = [item for item in raw if item]
        try:
            return normalize_allowed_roots(entries)
        except SourceRootError as error:
            raise ValueError(f"source_roots is invalid: {error}") from error

    @field_validator("log_level")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        normalized = value.upper()
        if normalized not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("unsupported log level")
        return normalized

    @field_validator("worker_concurrency")
    @classmethod
    def validate_worker_concurrency(cls, value: int) -> int:
        # The ceiling is about the database, not the CPU: every loop holds a
        # connection while it claims, heartbeats and transitions, and the pool
        # is sized from this number.
        if not 1 <= value <= 64:
            raise ValueError("worker_concurrency must be between 1 and 64")
        return value

    @field_validator("sync_scheduler_interval_seconds")
    @classmethod
    def validate_sync_scheduler_interval(cls, value: float) -> float:
        if not 1.0 <= value <= 3600.0:
            raise ValueError("sync_scheduler_interval_seconds must be between 1 and 3600")
        return value

    @field_validator("mcp_port")
    @classmethod
    def validate_mcp_port(cls, value: int) -> int:
        if not 1 <= value <= 65535:
            raise ValueError("mcp_port must be a valid TCP port")
        return value

    @field_validator("database_url")
    @classmethod
    def validate_database_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        if parsed.scheme not in {"postgresql", "postgresql+psycopg"} or not parsed.hostname:
            raise ValueError("database_url must be a PostgreSQL URL with a hostname")
        return value

    @field_validator(*HTTP_URL_FIELDS)
    @classmethod
    def validate_http_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("URL settings must use http(s) and include a hostname")
        if parsed.username or parsed.password:
            raise ValueError("HTTP URL settings must not contain credentials")
        return value

    @field_validator(*STORAGE_FIELDS)
    @classmethod
    def validate_storage_path(cls, value: Path) -> Path:
        if value == Path(".") or ".." in value.parts:
            raise ValueError("storage paths must name a non-traversing directory")
        return value

    @field_validator("modelforge_credential_file")
    @classmethod
    def validate_modelforge_credential_path(cls, value: Path) -> Path:
        if value.name in {"", ".", ".."} or ".." in value.parts:
            raise ValueError("modelforge_credential_file must name a non-traversing file")
        return value

    @field_validator("embedding_cutover_operator_token_sha256")
    @classmethod
    def validate_embedding_cutover_operator_token_sha256(
        cls, value: SecretStr | None
    ) -> SecretStr | None:
        if value is None:
            return None
        digest = value.get_secret_value()
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError("embedding_cutover_operator_token_sha256 must be lowercase SHA-256")
        return value

    @field_validator("oidc_group_roles")
    @classmethod
    def validate_oidc_group_roles(cls, value: dict[str, str]) -> dict[str, str]:
        from ragcore.domain.control.entities import Role

        valid_roles = {role.value for role in Role}
        for group, role in value.items():
            if not group or role not in valid_roles:
                raise ValueError(
                    "oidc_group_roles keys must be non-empty group names mapping to "
                    "documented Role values"
                )
        return value

    @model_validator(mode="after")
    def validate_bootstrap_embedding(self) -> Settings:
        if (self.bootstrap_embedding_provider is None) != (self.bootstrap_embedding_model is None):
            raise ValueError(
                "bootstrap_embedding_provider and bootstrap_embedding_model must be set together"
            )
        if self.bootstrap_embedding_provider is not None:
            from ragcore.domain.models import EmbeddingProvider

            valid_providers = {provider.value for provider in EmbeddingProvider}
            if self.bootstrap_embedding_provider not in valid_providers:
                raise ValueError("bootstrap_embedding_provider is not a supported provider")
        return self

    @model_validator(mode="after")
    def validate_embedding_cutover_operator(self) -> Settings:
        if (self.embedding_cutover_operator_id is None) != (
            self.embedding_cutover_operator_token_sha256 is None
        ):
            raise ValueError("embedding_cutover_operator_id and token hash must be set together")
        if (
            self.embedding_cutover_operator_id is not None
            and self.embedding_cutover_operator_id.int == 0
        ):
            raise ValueError("embedding_cutover_operator_id must not be the nil UUID")
        return self

    @model_validator(mode="after")
    def validate_production_security(self) -> Settings:
        if self.env not in {"production", "rc"}:
            return self

        secret_fields = ["secret_key", "api_token_pepper", "qdrant_api_key"]
        if self.oidc_workspace_id is not None:
            # oidc_client_secret only needs production-grade strength when
            # OIDC is actually enabled; leaving it at its placeholder value
            # is fine for a deployment that never configures SSO at all.
            secret_fields.append("oidc_client_secret")
        for field_name in secret_fields:
            secret = getattr(self, field_name).get_secret_value()
            if (
                len(secret) < 32
                or secret in INSECURE_SECRET_VALUES
                or secret.startswith("replace-")
            ):
                raise ValueError(f"{field_name} must be a unique secret of at least 32 characters")

        if self.database_url == DEFAULT_DATABASE_URL:
            raise ValueError(
                "database_url must not use the development default in RC or production"
            )
        db_password = urlsplit(self.database_url).password
        if db_password is not None and (
            db_password.lower() in _INSECURE_DATABASE_PASSWORDS or len(db_password) < 12
        ):
            raise ValueError(
                "database_url must not use a default or weak password in RC or production"
            )

        if not self.trusted_proxy_ips:
            raise ValueError(
                "trusted_proxy_ips must explicitly name the RC or production reverse proxy"
            )
        if urlsplit(self.public_base_url).scheme != "https":
            raise ValueError("public_base_url must use HTTPS in RC or production")

        for index, root in enumerate(self.source_roots):
            normalized = str(root).replace("\\", "/").rstrip("/")
            if normalized == "/mnt/user" or normalized.startswith("/mnt/pool/"):
                raise ValueError(
                    f"source_roots[{index}] must use a direct pool path, not /mnt/user"
                )

        for field_name in STORAGE_FIELDS:
            path = getattr(self, field_name)
            normalized = str(path).replace("\\", "/").rstrip("/")
            if normalized == "/mnt/user" or normalized.startswith("/mnt/pool/"):
                raise ValueError(f"{field_name} must use a direct pool path, not /mnt/user")
            if not path.is_absolute():
                raise ValueError(f"{field_name} must be absolute in RC or production")

        return self

    @property
    def embedding_profiles_path(self) -> Path:
        """Canonical path to the shared embedding-profile registry file."""

        return self.model_state_root / "embedding_profiles.json"

    @property
    def automatic_embedding_bootstrap_enabled(self) -> bool:
        """RC embedding identity starts only through its authenticated operator command."""

        return self.env != "rc"

    def ensure_runtime_directories(self) -> None:
        for path in (self.blob_root, self.parsed_root, self.temp_root, self.model_state_root):
            path.mkdir(parents=True, exist_ok=True)

    def verify_runtime_directories_writable(self) -> None:
        """Prove each storage root is actually writable, not just present.

        ``mkdir(exist_ok=True)`` silently no-ops against an already-existing
        directory even if it is mounted read-only or owned by the wrong
        user; a probe write is the only way to catch that before it surfaces
        as a mid-request failure. Raises ``OSError`` naming only the path
        (never file contents) on failure.
        """

        for path in (self.blob_root, self.parsed_root, self.temp_root, self.model_state_root):
            probe = path / ".ragcore-write-check"
            try:
                probe.write_text("", encoding="utf-8")
            finally:
                probe.unlink(missing_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
