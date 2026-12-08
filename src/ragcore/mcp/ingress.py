"""The MCP process's own ingress boundary (M11-01).

MCP carries bearer tokens, so in production it is never published on a host
port: it is reachable only on the dedicated reverse-proxy network, where the
proxy terminates TLS. Other containers on that network and the Docker gateway
(host-originated traffic) can still open a plain-HTTP connection, so the
listener itself admits exactly two direct peers:

- loopback, for the container healthcheck -- never as a proxy;
- a configured trusted proxy, and only for a request it marked
  ``X-Forwarded-Proto: https``.

Everything else gets a stable ``403`` problem response before the MCP app,
and so the bearer token, is ever touched. Forwarding headers are only ever
interpreted for the trusted proxy (uvicorn's ``ProxyHeadersMiddleware`` with
the same explicit list), never for any other peer. Without a configured proxy
(development) the guard is not installed: the listener is then only
published on host loopback (see ``compose.yaml``).
"""

from __future__ import annotations

import ipaddress
import json
import logging
from collections.abc import Sequence
from typing import Any, cast

from mcp.server.mcpserver import MCPServer
from starlette.types import ASGIApp, Receive, Scope, Send
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

logger = logging.getLogger(__name__)

# The container listens on all interfaces; reachability is decided by the
# Compose networks (no published port in production) and this guard.
LISTEN_HOST = "0.0.0.0"  # noqa: S104

_IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network
_PROBLEM = json.dumps(
    {
        "type": "about:blank",
        "title": "Forbidden",
        "status": 403,
        "code": "mcp_ingress_forbidden",
        "detail": "MCP is only reachable through the TLS reverse proxy.",
    }
).encode()


def _networks(trusted_proxy_ips: Sequence[str]) -> tuple[_IPNetwork, ...]:
    networks = tuple(ipaddress.ip_network(item, strict=False) for item in trusted_proxy_ips)
    # A range would also trust its Docker gateway (host-originated traffic) and
    # every other container in it; MCP trusts named proxy hosts only.
    ranges = [str(network) for network in networks if network.num_addresses != 1]
    if ranges:
        raise ValueError(
            "the MCP ingress guard trusts single proxy addresses only, not ranges: "
            + ", ".join(ranges)
        )
    return networks


def _headers(scope: Scope, name: bytes) -> list[str]:
    return [
        bytes(value).decode("latin-1")
        for key, value in scope.get("headers", ())
        if key.lower() == name
    ]


class TrustedIngressMiddleware:
    """Admit only loopback and the trusted proxy's TLS-terminated requests."""

    def __init__(self, app: ASGIApp, *, trusted_proxy_ips: Sequence[str]) -> None:
        if not trusted_proxy_ips:
            raise ValueError("the MCP ingress guard needs at least one trusted proxy")
        self._app = app
        self._trusted = _networks(trusted_proxy_ips)

    def _rejection(self, scope: Scope) -> tuple[str, str] | None:
        client = scope.get("client")
        peer = client[0] if client else ""
        try:
            address = ipaddress.ip_address(peer)
        except ValueError:
            return peer or "unknown", "unparseable_peer"
        if address.is_loopback:
            return None
        if not any(address in network for network in self._trusted):
            return peer, "untrusted_peer"
        # One header with one exact value: a comma list or a repeated header
        # means a client-supplied value survived next to the proxy's own.
        if _headers(scope, b"x-forwarded-proto") != ["https"]:
            return peer, "proxy_without_tls"
        return None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in ("http", "websocket"):
            rejection = self._rejection(scope)
            if rejection is not None:
                peer, reason = rejection
                # Never log headers: a rejected request may carry a bearer token.
                logger.warning(
                    "mcp_ingress_rejected",
                    extra={"peer": peer, "reason": reason, "path": scope.get("path", "")},
                )
                await _forbidden(scope, send)
                return
        await self._app(scope, receive, send)


async def _forbidden(scope: Scope, send: Send) -> None:
    if scope["type"] == "websocket":
        await send({"type": "websocket.close", "code": 1008})
        return
    await send(
        {
            "type": "http.response.start",
            "status": 403,
            "headers": [
                (b"content-type", b"application/problem+json"),
                (b"content-length", str(len(_PROBLEM)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": _PROBLEM})


def create_mcp_asgi_app(
    server: MCPServer,
    *,
    trusted_proxy_ips: Sequence[str],
    host: str = LISTEN_HOST,
    **streamable_http: Any,
) -> ASGIApp:
    """The streamable-HTTP MCP app behind the explicit ingress boundary.

    ``host`` is the listener address, as ``MCPServer.run`` would pass it.
    """

    app: ASGIApp = server.streamable_http_app(host=host, **streamable_http)
    trusted = list(trusted_proxy_ips)
    if not trusted:
        return app
    # uvicorn and Starlette spell the same ASGI callable with different types.
    proxied = cast(ASGIApp, ProxyHeadersMiddleware(cast(Any, app), trusted_hosts=trusted))
    return TrustedIngressMiddleware(proxied, trusted_proxy_ips=trusted)
