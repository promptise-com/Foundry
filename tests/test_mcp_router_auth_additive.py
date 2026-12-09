"""A router can add authentication but never remove it.

``MCPRouter(auth=False)`` used to replace a definition's own ``auth=True``,
so the tool answered a caller with no credentials; and a router's
``auth=True`` did not reach the tools of a nested router.
"""

from __future__ import annotations

import pytest

from promptise.mcp.server import APIKeyAuth, AuthMiddleware, MCPRouter, MCPServer, TestClient

KEY = {"x-api-key": "k"}


def _server() -> MCPServer:
    server = MCPServer("t")
    server.add_middleware(AuthMiddleware(APIKeyAuth({"k": "bot"})))
    return server


def _router(**config: object) -> MCPRouter:
    router = MCPRouter(**config)

    @router.tool(auth=True)
    async def secret() -> str:
        """Needs a caller."""
        return "SECRET"

    @router.tool()
    async def plain() -> str:
        """No flag of its own."""
        return "PLAIN"

    @router.resource("data://secret", auth=True)
    async def secret_resource() -> str:
        return "SECRET"

    @router.prompt(auth=True)
    async def secret_prompt() -> str:
        """Needs a caller."""
        return "SECRET"

    return router


async def _denied(client: TestClient, kind: str) -> bool:
    try:
        if kind == "tool":
            out = str(await client.call_tool("secret", {}))
        elif kind == "resource":
            out = str(await client.read_resource("data://secret"))
        else:
            out = str(await client.get_prompt("secret_prompt", {}))
    except Exception:
        return True
    return "SECRET" not in out


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["tool", "resource", "prompt"])
@pytest.mark.parametrize("router_auth", [False, None, True])
async def test_router_never_opens_an_auth_true_definition(kind: str, router_auth) -> None:
    server = _server()
    server.include_router(_router(auth=router_auth))
    assert await _denied(TestClient(server), kind)


@pytest.mark.asyncio
async def test_auth_true_tool_in_auth_false_router_still_serves_a_valid_caller() -> None:
    server = _server()
    server.include_router(_router(auth=False))
    assert "SECRET" in str(await TestClient(server).call_tool("secret", {}, headers=KEY))


@pytest.mark.asyncio
@pytest.mark.parametrize("router_auth", [False, None])
async def test_router_without_auth_leaves_plain_tools_public(router_auth) -> None:
    server = _server()
    server.include_router(_router(auth=router_auth))
    assert "PLAIN" in str(await TestClient(server).call_tool("plain", {}))


@pytest.mark.asyncio
async def test_router_auth_true_protects_plain_tools() -> None:
    server = _server()
    server.include_router(_router(auth=True))
    client = TestClient(server)
    assert "PLAIN" not in str(await client.call_tool("plain", {}))
    assert "PLAIN" in str(await client.call_tool("plain", {}, headers=KEY))


@pytest.mark.asyncio
@pytest.mark.parametrize("child_auth", [False, None])
async def test_router_auth_true_reaches_nested_routers(child_auth) -> None:
    parent = MCPRouter(auth=True)
    parent.include_router(_router(auth=child_auth))
    server = _server()
    server.include_router(parent)
    client = TestClient(server)
    assert "PLAIN" not in str(await client.call_tool("plain", {}))
    assert "PLAIN" in str(await client.call_tool("plain", {}, headers=KEY))
