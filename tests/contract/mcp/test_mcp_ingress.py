"""The production MCP ingress: bearer traffic only arrives through the TLS proxy.

In production the MCP listener is reachable on the dedicated proxy network
only, where other containers and the Docker gateway can also connect. The
ingress guard therefore admits exactly two direct peers: loopback (the
container healthcheck) and the configured reverse proxy, and the latter only
for requests it terminated TLS for. Forwarding headers from anyone else are
never believed, and the bearer token of a rejected request is never read.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import AsyncIterator

import httpx2
import pytest
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp_fixtures import build_mcp_fixture
from starlette.types import Receive, Send
from starlette.types import Scope as ASGIScope

from ragcore.domain.control import Scope
from ragcore.mcp.ingress import TrustedIngressMiddleware, create_mcp_asgi_app

# TEST-NET addresses simulate the proxy subnet and unrelated peers.
PROXY_IP = "198.51.100.2"
TRUSTED = (PROXY_IP,)
BASE_URL = "http://ragcore-mcp:8090"
INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "probe", "version": "1"},
    },
}
MCP_HEADERS = {"accept": "application/json, text/event-stream"}


@contextlib.asynccontextmanager
async def _http(
    server, *, peer: str, trusted: tuple[str, ...] = TRUSTED
) -> AsyncIterator[httpx2.AsyncClient]:
    app = create_mcp_asgi_app(server, trusted_proxy_ips=trusted, stateless_http=True)
    async with (
        server.session_manager.run(),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app, client=(peer, 50000)), base_url=BASE_URL
        ) as client,
    ):
        yield client


@contextlib.asynccontextmanager
async def _session(
    server, *, peer: str, token: str | None, forwarded_proto: str = "https"
) -> AsyncIterator[ClientSession]:
    headers = {"x-forwarded-proto": forwarded_proto, "x-forwarded-for": "203.0.113.25"}
    if token:
        headers["authorization"] = f"Bearer {token}"
    async with _http(server, peer=peer) as client:
        client.headers.update(headers)
        async with (
            streamable_http_client(f"{BASE_URL}/mcp", http_client=client) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            yield session


async def test_trusted_proxy_with_tls_reaches_the_tools() -> None:
    fixture = await build_mcp_fixture()
    async with _session(fixture.server, peer=PROXY_IP, token=fixture.token) as session:
        result = await session.call_tool("rag_search", {"query": "refund"})
    assert result.is_error is False


@pytest.mark.parametrize(
    "peer",
    [
        "203.0.113.55",  # a LAN client that found the listener
        "198.51.100.1",  # the proxy network's Docker gateway (host-originated traffic)
        "198.51.100.4",  # another container attached to the proxy network
    ],
)
async def test_untrusted_peer_is_rejected_even_with_spoofed_forwarding_headers(
    peer: str, caplog: pytest.LogCaptureFixture
) -> None:
    fixture = await build_mcp_fixture()
    caplog.set_level(logging.WARNING, logger="ragcore.mcp.ingress")
    async with _http(fixture.server, peer=peer) as client:
        response = await client.post(
            "/mcp",
            json=INITIALIZE,
            headers={
                **MCP_HEADERS,
                "authorization": f"Bearer {fixture.token}",
                "x-forwarded-for": PROXY_IP,
                "x-forwarded-proto": "https",
                "x-real-ip": PROXY_IP,
            },
        )
    assert response.status_code == 403
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json()["code"] == "mcp_ingress_forbidden"
    [record] = [r for r in caplog.records if r.getMessage() == "mcp_ingress_rejected"]
    assert record.peer == peer
    assert record.reason == "untrusted_peer"
    assert fixture.token not in repr(record.__dict__)


async def test_trusted_proxy_without_tls_is_rejected() -> None:
    fixture = await build_mcp_fixture()
    for proto in (None, "http", "https, http"):
        headers = {**MCP_HEADERS, "authorization": f"Bearer {fixture.token}"}
        if proto is not None:
            headers["x-forwarded-proto"] = proto
        async with _http(fixture.server, peer=PROXY_IP) as client:
            response = await client.post("/mcp", json=INITIALIZE, headers=headers)
        assert response.status_code == 403, proto


async def test_a_trusted_cidr_admits_only_its_members() -> None:
    fixture = await build_mcp_fixture()
    trusted = ("198.51.100.2/32",)
    for peer, expected in (("198.51.100.2", 200), ("198.51.100.3", 403)):
        async with _http(fixture.server, peer=peer, trusted=trusted) as client:
            response = await client.post(
                "/mcp",
                json=INITIALIZE,
                headers={**MCP_HEADERS, "x-forwarded-proto": "https"},
            )
        assert response.status_code == expected, peer


async def test_a_repeated_forwarded_proto_header_is_rejected() -> None:
    fixture = await build_mcp_fixture()
    async with _http(fixture.server, peer=PROXY_IP) as client:
        response = await client.post(
            "/mcp",
            json=INITIALIZE,
            headers=httpx2.Headers(
                [
                    *MCP_HEADERS.items(),
                    ("x-forwarded-proto", "https"),
                    ("x-forwarded-proto", "http"),
                ]
            ),
        )
    assert response.status_code == 403


@pytest.mark.parametrize("trusted", ["198.51.100.0/29", "198.51.100.0/30", "fd00::/64"])
def test_a_trusted_range_is_refused_at_startup(trusted: str) -> None:
    # A range would also trust the network's Docker gateway (host traffic).
    async def app(scope: ASGIScope, receive: Receive, send: Send) -> None:
        raise AssertionError("never reached")

    with pytest.raises(ValueError, match="single proxy addresses"):
        TrustedIngressMiddleware(app, trusted_proxy_ips=(trusted,))


async def _guarded_scope(scope: ASGIScope) -> list[dict[str, object]]:
    reached: list[ASGIScope] = []
    sent: list[dict[str, object]] = []

    async def app(scope: ASGIScope, receive: Receive, send: Send) -> None:
        reached.append(scope)

    async def receive() -> dict[str, object]:
        return {"type": "http.disconnect"}

    async def send(message: dict[str, object]) -> None:
        sent.append(message)

    await TrustedIngressMiddleware(app, trusted_proxy_ips=TRUSTED)(scope, receive, send)
    return [{"reached": bool(reached)}, *sent]


async def test_a_request_without_a_peer_address_is_rejected() -> None:
    result = await _guarded_scope({"type": "http", "path": "/mcp", "headers": []})
    assert result[0] == {"reached": False}
    assert result[1]["status"] == 403


async def test_an_untrusted_websocket_is_closed() -> None:
    result = await _guarded_scope(
        {"type": "websocket", "path": "/mcp", "client": ("198.51.100.1", 1), "headers": []}
    )
    assert result == [{"reached": False}, {"type": "websocket.close", "code": 1008}]


async def test_lifespan_passes_through_the_guard() -> None:
    result = await _guarded_scope({"type": "lifespan"})
    assert result == [{"reached": True}]


async def test_loopback_healthcheck_stays_reachable() -> None:
    fixture = await build_mcp_fixture()
    async with _http(fixture.server, peer="127.0.0.1") as client:
        response = await client.get("/health")
    assert response.status_code == 200


async def test_loopback_cannot_forward_a_client_identity() -> None:
    # Loopback is admitted for the healthcheck, never as a proxy: a forwarded
    # proto from it must not be needed or believed.
    fixture = await build_mcp_fixture()
    async with _http(fixture.server, peer="::1") as client:
        response = await client.post(
            "/mcp",
            json=INITIALIZE,
            headers={**MCP_HEADERS, "x-forwarded-proto": "http"},
        )
    assert response.status_code == 200


async def test_missing_token_through_the_proxy_is_still_rejected() -> None:
    fixture = await build_mcp_fixture()
    async with _session(fixture.server, peer=PROXY_IP, token=None) as session:
        result = await session.call_tool("rag_search", {"query": "refund"})
    assert result.is_error is True


async def test_insufficient_scope_through_the_proxy_is_still_rejected() -> None:
    fixture = await build_mcp_fixture(grant_scopes={Scope.SEARCH})
    async with _session(fixture.server, peer=PROXY_IP, token=fixture.token) as session:
        result = await session.call_tool("rag_answer", {"query": "refund"})
    assert result.is_error is True


async def test_without_a_configured_proxy_no_forwarding_header_is_believed() -> None:
    # Development: no trusted proxy, the listener is loopback-published only.
    fixture = await build_mcp_fixture()
    async with _http(fixture.server, peer="127.0.0.1", trusted=()) as client:
        response = await client.post(
            "/mcp",
            json=INITIALIZE,
            headers={**MCP_HEADERS, "x-forwarded-for": "203.0.113.25"},
        )
    assert response.status_code == 200
