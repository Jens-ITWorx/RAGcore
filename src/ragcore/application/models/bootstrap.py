"""Idempotent first-boot embedding-profile bootstrap.

A fresh RAGCore install has an empty embedding-profile registry and, until an
operator registers and activates a profile, every upload and every retrieval
request fails closed (``JsonEmbeddingProfileStore.get_active()`` returns
``None``). This gives operators a zero-manual-file-editing path to a working
default: set ``RAGCORE_BOOTSTRAP_EMBEDDING_PROVIDER``/``_MODEL``, and on first
startup this validates the model is actually reachable and responsive, then
registers and activates it -- but only when no profile is active yet. An
existing active profile (registered by hand, or by a previous bootstrap run)
is never touched.
"""

from __future__ import annotations

import contextlib
import logging
import re
from dataclasses import dataclass
from typing import Any, Protocol
from uuid import NAMESPACE_URL, uuid5

from ragcore.application.models.registry import (
    DuplicateEmbeddingProfileError,
    EmbeddingProfileNotFoundError,
    EmbeddingProfileRegistry,
)
from ragcore.domain.control import DataPolicy
from ragcore.domain.models import EmbeddingProfile, EmbeddingProvider

logger = logging.getLogger(__name__)

_PROBE_TEXT = "ragcore-embedding-bootstrap-probe"
_DIGEST_HEX = re.compile(r"^[0-9a-f]{64}$")
_DEFAULT_CONTEXT_LIMIT = 8_192


class EmbeddingBootstrapError(RuntimeError):
    """Raised when the requested bootstrap provider/model cannot be validated."""


class BootstrapHttpResponse(Protocol):
    """The tiny slice of an HTTP response the probe reads."""

    def raise_for_status(self) -> object: ...

    def json(self) -> Any: ...


class BootstrapHttpClient(Protocol):
    """Application-owned port for the probe's two POST calls.

    ``httpx.AsyncClient`` satisfies this structurally; the application layer
    itself carries no framework dependency.
    """

    async def post(
        self, url: str, *, json: object, timeout: float  # noqa: ASYNC109 - mirrors httpx.AsyncClient.post
    ) -> BootstrapHttpResponse: ...


@dataclass(frozen=True, slots=True)
class EmbeddingBootstrapRequest:
    provider: EmbeddingProvider
    model_identifier: str
    base_url: str


async def ensure_embedding_profile(
    registry: EmbeddingProfileRegistry,
    request: EmbeddingBootstrapRequest | None,
    *,
    http_client: BootstrapHttpClient,
) -> None:
    """No-op once any profile is active; otherwise bootstrap or log a clear gap."""

    try:
        await registry.active()
        return
    except EmbeddingProfileNotFoundError:
        pass

    if request is None:
        logger.error(
            "embedding_profile_bootstrap_missing",
            extra={
                "event": "embedding_profile_bootstrap_missing",
                "detail": (
                    "no embedding profile is active and no "
                    "RAGCORE_BOOTSTRAP_EMBEDDING_PROVIDER/_MODEL is configured -- "
                    "uploads and retrieval will fail until an operator registers "
                    "and activates one"
                ),
            },
        )
        return

    dimensions, digest = await _probe_model(request, http_client)
    profile = EmbeddingProfile(
        id=uuid5(NAMESPACE_URL, f"ragcore:bootstrap:embedding-profile:{request.model_identifier}"),
        profile="bootstrap",
        version="v1",
        provider=request.provider,
        model_identifier=request.model_identifier,
        model_digest=digest,
        dimensions=dimensions,
        context_limit=_DEFAULT_CONTEXT_LIMIT,
        tokenizer="",
        data_policy=DataPolicy.LOCAL_ONLY,
    )
    # Another process (app/worker start concurrently) may win the race to
    # register this exact, deterministically-ID'd profile first.
    with contextlib.suppress(DuplicateEmbeddingProfileError):
        await registry.register(profile)
    try:
        await registry.activate(profile.id)
    except EmbeddingProfileNotFoundError:
        # An operator (or the concurrent process above) registered and
        # activated a *different* profile between our check and here; leave
        # their choice in place rather than overriding it.
        return
    logger.info(
        "embedding_profile_bootstrapped",
        extra={
            "event": "embedding_profile_bootstrapped",
            "model_identifier": request.model_identifier,
            "dimensions": dimensions,
        },
    )


async def _probe_model(
    request: EmbeddingBootstrapRequest, http_client: BootstrapHttpClient
) -> tuple[int, str]:
    """Confirm the provider is reachable and the model responds, and read back
    its real pinned digest and vector width -- never guessed or hardcoded."""

    base_url = request.base_url.rstrip("/")
    try:
        show_response = await http_client.post(
            f"{base_url}/api/show",
            json={"model": request.model_identifier},
            timeout=10.0,
        )
        show_response.raise_for_status()
        show_body = show_response.json()
        digest = str(show_body["digest"]).removeprefix("sha256:").lower()
        if not _DIGEST_HEX.fullmatch(digest):
            raise EmbeddingBootstrapError(
                "bootstrap embedding model digest is not a SHA-256 hex digest"
            )

        embed_response = await http_client.post(
            f"{base_url}/api/embed",
            json={"model": request.model_identifier, "input": [_PROBE_TEXT]},
            timeout=30.0,
        )
        embed_response.raise_for_status()
        embed_body = embed_response.json()
        vectors = embed_body["embeddings"]
    except EmbeddingBootstrapError:
        raise
    except Exception as error:  # provider unreachable, bad JSON shape, transport error
        raise EmbeddingBootstrapError(
            f"could not validate bootstrap embedding model {request.model_identifier!r}: "
            "provider unreachable or model did not respond"
        ) from error

    if (
        not isinstance(vectors, list)
        or not vectors
        or not isinstance(vectors[0], list)
        or not vectors[0]
    ):
        raise EmbeddingBootstrapError("bootstrap embedding model returned no usable vector")
    return len(vectors[0]), digest


__all__ = ["EmbeddingBootstrapError", "EmbeddingBootstrapRequest", "ensure_embedding_profile"]
