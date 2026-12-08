"""``MCPServer(auth=...)`` over real Streamable HTTP, with a real client."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest
from _live_server import serve_mcp

from promptise.mcp.client import MCPClient
from promptise.mcp.server import APIKeyAuth, MCPServer

TIMEOUT = 10.0
KEY = "key-123"
INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-03-26",
        "capabilities": {},
        "clientInfo": {"name": "auth-default-tests", "version": "0"},
    },
}
MCP_HEADERS = {"accept": "application/json, text/event-stream", "content-type": "application/json"}


def _server(*, with_public: bool) -> MCPServer:
    server = MCPServer("hr", auth=APIKeyAuth(keys={KEY: "agent"}))

    @server.tool()
    async def secret() -> str:
        """Protected by default."""
        return "TOOL-SECRET"

    @server.resource("data://secret")
    async def secret_resource() -> str:
        return "RESOURCE-SECRET"

    if with_public:

        @server.tool(public=True)
        async def health() -> str:
            """Open to everyone."""
            return "TOOL-PUBLIC"

    return server


def _text(result: Any) -> str:
    return "".join(getattr(c, "text", "") for c in result.content)


async def _call(client: MCPClient, name: str) -> str:
    try:
        return _text(await asyncio.wait_for(client.call_tool(name, {}), TIMEOUT))
    except Exception as exc:
        return f"REFUSED {type(exc).__name__}: {exc}"


@pytest.mark.asyncio
async def test_without_public_definitions_the_transport_refuses_unverified_requests() -> None:
    async with serve_mcp(_server(with_public=False), graceful_timeout=2) as port:
        url = f"http://127.0.0.1:{port}/mcp"
        async with httpx.AsyncClient(timeout=TIMEOUT) as http:
            assert (await http.post(url, json=INIT, headers=MCP_HEADERS)).status_code == 401
            wrong = {**MCP_HEADERS, "x-api-key": "nope"}
            assert (await http.post(url, json=INIT, headers=wrong)).status_code == 401
            good = {**MCP_HEADERS, "x-api-key": KEY}
            assert (await http.post(url, json=INIT, headers=good)).status_code == 200
        async with MCPClient(url=url, headers={"x-api-key": KEY}) as client:
            assert await _call(client, "secret") == "TOOL-SECRET"


@pytest.mark.asyncio
async def test_with_a_public_tool_an_unverified_client_gets_only_that() -> None:
    async with serve_mcp(_server(with_public=True), graceful_timeout=2) as port:
        url = f"http://127.0.0.1:{port}/mcp"
        for headers in (None, {"x-api-key": "nope"}):
            async with MCPClient(url=url, headers=headers) as client:
                tools = await asyncio.wait_for(client.list_tools(), TIMEOUT)
                assert [t.name for t in tools] == ["health"]
                assert await _call(client, "health") == "TOOL-PUBLIC"
                assert "SECRET" not in await _call(client, "secret")
                resources = await asyncio.wait_for(client.list_resources(), TIMEOUT)
                assert all("secret" not in str(r.uri) for r in resources)
                try:
                    read = str(
                        await asyncio.wait_for(client.read_resource("data://secret"), TIMEOUT)
                    )
                except Exception as exc:
                    read = f"REFUSED {exc}"
                assert "SECRET" not in read


@pytest.mark.asyncio
async def test_with_a_public_tool_a_verified_client_gets_everything() -> None:
    async with serve_mcp(_server(with_public=True), graceful_timeout=2) as port:
        url = f"http://127.0.0.1:{port}/mcp"
        async with MCPClient(url=url, headers={"x-api-key": KEY}) as client:
            tools = await asyncio.wait_for(client.list_tools(), TIMEOUT)
            assert {t.name for t in tools} == {"secret", "health"}
            assert await _call(client, "secret") == "TOOL-SECRET"
            assert await _call(client, "health") == "TOOL-PUBLIC"
            read = await asyncio.wait_for(client.read_resource("data://secret"), TIMEOUT)
            assert "RESOURCE-SECRET" in str(read)


def _call_body(name: str, request_id: int = 2) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "tools/call",
        "params": {"name": name, "arguments": {}},
    }


@pytest.mark.asyncio
async def test_with_a_public_tool_a_session_still_belongs_to_the_credential_that_opened_it() -> (
    None
):
    """A leaked session id is useless without the credential behind it."""
    server = MCPServer("hr", auth=APIKeyAuth(keys={KEY: "agent", "other-key": "other"}))

    @server.tool(public=True)
    async def health() -> str:
        """Open to everyone."""
        return "TOOL-PUBLIC"

    @server.tool()
    async def secret() -> str:
        """Protected by default."""
        return "TOOL-SECRET"

    async with serve_mcp(server, graceful_timeout=2) as port:
        url = f"http://127.0.0.1:{port}/mcp"
        async with httpx.AsyncClient(timeout=TIMEOUT) as http:
            good = {**MCP_HEADERS, "x-api-key": KEY}
            opened = await http.post(url, json=INIT, headers=good)
            assert opened.status_code == 200
            session = {"mcp-session-id": opened.headers["mcp-session-id"]}
            await http.post(
                url,
                json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                headers={**good, **session},
            )
            own = await http.post(url, json=_call_body("secret"), headers={**good, **session})
            assert own.status_code == 200 and "TOOL-SECRET" in own.text
            for thief in ({}, {"x-api-key": "nope"}, {"x-api-key": "other-key"}):
                for tool in ("secret", "health"):
                    stolen = await http.post(
                        url, json=_call_body(tool), headers={**MCP_HEADERS, **thief, **session}
                    )
                    assert stolen.status_code == 404, (thief, tool, stolen.status_code)
                    assert "TOOL-" not in stolen.text
                gone = await http.delete(url, headers={**MCP_HEADERS, **thief, **session})
                assert gone.status_code == 404
            # The owner's session is untouched.
            again = await http.post(url, json=_call_body("secret", 3), headers={**good, **session})
            assert again.status_code == 200 and "TOOL-SECRET" in again.text


@pytest.mark.asyncio
async def test_a_public_tool_registered_on_a_running_server_is_reachable_at_once() -> None:
    server = _server(with_public=False)
    async with serve_mcp(server, graceful_timeout=2) as port:
        url = f"http://127.0.0.1:{port}/mcp"
        async with httpx.AsyncClient(timeout=TIMEOUT) as http:
            assert (await http.post(url, json=INIT, headers=MCP_HEADERS)).status_code == 401

            @server.tool(public=True)
            async def late() -> str:
                """Added while serving."""
                return "TOOL-LATE"

            assert (await http.post(url, json=INIT, headers=MCP_HEADERS)).status_code == 200
