"""A ``public=True`` definition serves everyone, and still knows a caller
who sends a credential that verifies.  Guards cannot be combined with
``and``/``or``.  One call authenticates once."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx
import pytest
from _live_server import serve_mcp

from promptise.mcp.client import MCPClient
from promptise.mcp.server import (
    APIKeyAuth,
    AuthMiddleware,
    CacheMiddleware,
    GuardBase,
    HasRole,
    InMemoryCache,
    JWTAuth,
    MCPQueue,
    MCPServer,
    RateLimitMiddleware,
    RequestContext,
    TestClient,
)

KEYS = {
    "alice-key": {"client_id": "alice", "roles": ["clerk"]},
    "bob-key": {"client_id": "bob"},
}
INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-03-26",
        "capabilities": {},
        "clientInfo": {"name": "public-identity-tests", "version": "0"},
    },
}
MCP_HEADERS = {"accept": "application/json, text/event-stream", "content-type": "application/json"}
ALICE = {"x-api-key": "alice-key"}
BOB = {"x-api-key": "bob-key"}
WRONG = {"x-api-key": "nope"}


def _server(**kwargs: Any) -> MCPServer:
    server = MCPServer("s", auth=APIKeyAuth(KEYS), **kwargs)

    @server.tool(public=True)
    async def who(ctx: RequestContext) -> str:
        """Open to everyone."""
        roles = sorted(ctx.client.roles)
        return f"{ctx.client_id}|{ctx.client.client_id}|{roles}|{ctx.state.get('roles')}"

    @server.tool()
    async def secret() -> str:
        """Protected."""
        return "SECRET"

    return server


# ---------------------------------------------------------------------------
# Who a public definition sees
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_public_tool_knows_a_verified_caller() -> None:
    client = TestClient(_server())
    assert "alice|alice|['clerk']" in str(await client.call_tool("who", {}, headers=ALICE))
    assert "bob|bob|[]" in str(await client.call_tool("who", {}, headers=BOB))


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [None, WRONG, {"authorization": "Bearer junk"}])
async def test_a_public_tool_serves_an_unverified_caller_as_anonymous(headers) -> None:
    out = str(await TestClient(_server()).call_tool("who", {}, headers=headers))
    assert "None|anonymous|[]|None" in out


@pytest.mark.asyncio
async def test_identity_on_a_public_tool_never_opens_a_protected_one() -> None:
    client = TestClient(_server())
    for headers in (None, WRONG):
        await client.call_tool("who", {}, headers=headers)
        out = str(await client.call_tool("secret", {}, headers=headers))
        assert "AUTHENTICATION_ERROR" in out and "SECRET" not in out


@pytest.mark.asyncio
async def test_public_resources_and_prompts_know_a_verified_caller_too() -> None:
    server = MCPServer("s", auth=APIKeyAuth(KEYS))
    seen: list[Any] = []

    class Record:
        async def __call__(self, ctx: RequestContext, call_next: Any) -> Any:
            seen.append((ctx.request_type, ctx.client_id))
            return await call_next(ctx)

    server.add_middleware(Record())

    @server.resource("info://about", public=True)
    async def about() -> str:
        return "ABOUT"

    @server.prompt(public=True)
    async def hello() -> str:
        """A greeting."""
        return "HELLO"

    client = TestClient(server)
    assert "ABOUT" in str(await client.read_resource("info://about", headers=ALICE))
    assert "ABOUT" in str(await client.read_resource("info://about"))
    assert "HELLO" in str(await client.get_prompt("hello", {}, headers=BOB))
    assert "HELLO" in str(await client.get_prompt("hello", {}, headers=WRONG))
    assert [who for _, who in seen] == ["alice", None, "bob", None]


@pytest.mark.asyncio
async def test_a_revoked_or_expired_token_is_anonymous_on_a_public_tool() -> None:
    auth = JWTAuth(secret="s" * 40)
    server = MCPServer("s", auth=auth)

    @server.tool(public=True)
    async def who(ctx: RequestContext) -> str:
        """Open."""
        return f"caller={ctx.client_id}"

    client = TestClient(server)
    good = auth.create_token({"sub": "carol", "jti": "t1"})
    expired = auth.create_token({"sub": "carol"}, expires_in=-10)
    assert "caller=carol" in str(
        await client.call_tool("who", {}, headers={"authorization": f"Bearer {good}"})
    )
    assert "caller=None" in str(
        await client.call_tool("who", {}, headers={"authorization": f"Bearer {expired}"})
    )
    auth.revoke("t1")
    assert "caller=None" in str(
        await client.call_tool("who", {}, headers={"authorization": f"Bearer {good}"})
    )


@pytest.mark.asyncio
async def test_a_failing_hook_leaves_no_half_identified_caller() -> None:
    """The provider verified the key, then the hook refused: nothing of the
    caller may stay behind on the anonymous call."""

    async def hook(client: Any, ctx: RequestContext) -> None:
        ctx.state["from_hook"] = "leak"
        client.roles.add("admin")
        raise RuntimeError("directory is down")

    server = MCPServer("s", auth=AuthMiddleware(APIKeyAuth(KEYS), on_authenticate=hook))

    @server.tool(public=True)
    async def who(ctx: RequestContext) -> str:
        """Open."""
        leftovers = {k: v for k, v in ctx.state.items() if k in ("roles", "from_hook")}
        return f"{ctx.client_id}|{ctx.client.client_id}|{sorted(ctx.client.roles)}|{leftovers}"

    out = str(await TestClient(server).call_tool("who", {}, headers=ALICE))
    assert "None|anonymous|[]|{}" in out


@pytest.mark.asyncio
async def test_verified_callers_of_a_public_tool_have_their_own_rate_limit() -> None:
    server = _server()
    server.add_middleware(RateLimitMiddleware(rate_per_minute=2, burst=2))
    client = TestClient(server)
    for _ in range(2):
        assert "alice" in str(await client.call_tool("who", {}, headers=ALICE))
    assert "RATE_LIMIT" in str(await client.call_tool("who", {}, headers=ALICE))
    # Alice used hers up; Bob and the anonymous callers are not affected.
    assert "bob" in str(await client.call_tool("who", {}, headers=BOB))
    assert "anonymous" in str(await client.call_tool("who", {}))
    assert "anonymous" in str(await client.call_tool("who", {}, headers=WRONG))
    # Callers without a valid credential share one bucket.
    assert "RATE_LIMIT" in str(await client.call_tool("who", {}))


@pytest.mark.asyncio
async def test_verified_callers_of_a_public_tool_do_not_share_a_cache_entry() -> None:
    server = _server()
    server.add_middleware(CacheMiddleware(InMemoryCache(), ttl=60))
    client = TestClient(server)
    assert "alice" in str(await client.call_tool("who", {}, headers=ALICE))
    assert "bob" in str(await client.call_tool("who", {}, headers=BOB))
    assert "anonymous" in str(await client.call_tool("who", {}))
    assert "alice" in str(await client.call_tool("who", {}, headers=ALICE))


@pytest.mark.asyncio
async def test_over_http_a_public_tool_sees_the_caller_and_auth_runs_once_per_call() -> None:
    verified: list[str] = []

    async def hook(client: Any, ctx: RequestContext) -> None:
        verified.append(client.client_id)

    server = MCPServer("s", auth=AuthMiddleware(APIKeyAuth(KEYS), on_authenticate=hook))

    @server.tool(public=True)
    async def who(ctx: RequestContext) -> str:
        """Open."""
        return f"caller={ctx.client_id}"

    @server.tool()
    async def secret() -> str:
        """Protected."""
        return "SECRET"

    def text(result: Any) -> str:
        return "".join(getattr(c, "text", "") for c in result.content)

    async with serve_mcp(server, graceful_timeout=2) as port:
        url = f"http://127.0.0.1:{port}/mcp"
        async with MCPClient(url=url) as anonymous:
            assert text(await asyncio.wait_for(anonymous.call_tool("who", {}), 10)) == "caller=None"
        async with MCPClient(url=url, headers=ALICE) as alice:
            assert text(await asyncio.wait_for(alice.call_tool("who", {}), 10)) == "caller=alice"
            assert text(await asyncio.wait_for(alice.call_tool("secret", {}), 10)) == "SECRET"

        # Raw requests, so that nothing but the call itself reaches the server
        # (the SDK client lists the tools on its own after a first call).
        async with httpx.AsyncClient(timeout=10) as http:

            async def post(headers: dict[str, str], body: dict[str, Any]) -> httpx.Response:
                return await http.post(url, json=body, headers={**MCP_HEADERS, **headers})

            async def session(headers: dict[str, str]) -> dict[str, str]:
                opened = await post(headers, INIT)
                assert opened.status_code == 200
                bound = {**headers, "mcp-session-id": opened.headers["mcp-session-id"]}
                await post(bound, {"jsonrpc": "2.0", "method": "notifications/initialized"})
                return bound

            # An anonymous list leaves only the public tool in the SDK's
            # server-wide tool cache.  A call to a tool missing from it used
            # to re-run the list handler, and with it authentication.
            await post(await session({}), {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            alice_session = await session(ALICE)
            verified.clear()
            call = {"jsonrpc": "2.0", "id": 3, "method": "tools/call"}
            answer = await post(
                alice_session, {**call, "params": {"name": "secret", "arguments": {}}}
            )
            assert "SECRET" in answer.text
            assert verified == ["alice"]


# ---------------------------------------------------------------------------
# Guards have no truth value
# ---------------------------------------------------------------------------


class Custom(GuardBase):
    async def check(self, ctx: RequestContext) -> bool:
        return True


@pytest.mark.parametrize(
    "expression",
    [
        lambda: HasRole("a") and HasRole("b"),
        lambda: HasRole("a") or HasRole("b"),
        lambda: not HasRole("a"),
        lambda: bool(Custom()),
        lambda: (HasRole("a") & Custom()) and HasRole("b"),
        lambda: ~HasRole("a") or Custom(),
        lambda: 1 if HasRole("a") | HasRole("b") else 2,
    ],
)
def test_python_boolean_operators_on_a_guard_are_an_error(expression) -> None:
    with pytest.raises(TypeError, match="no truth value"):
        expression()


def test_registration_and_the_operators_never_ask_for_a_truth_value() -> None:
    server = MCPServer("s", auth=APIKeyAuth(KEYS))
    expression = (HasRole("a") | Custom()) & ~HasRole("b")

    @server.tool(guard=expression)
    async def one() -> str:
        """One guard."""
        return "x"

    @server.tool(guards=HasRole("a"))
    async def two() -> str:
        """A single guard in guards=."""
        return "x"

    @server.tool(guards=[HasRole("a"), Custom()], guard=Custom())
    async def three() -> str:
        """Both spellings."""
        return "x"

    assert len(server._tool_registry.get("three").guards) == 3


# ---------------------------------------------------------------------------
# Job queue on a server that authenticates the older way
# ---------------------------------------------------------------------------


def _old_style(**queue_kwargs: Any) -> MCPServer:
    server = MCPServer("old")
    server.add_middleware(AuthMiddleware(APIKeyAuth(KEYS)))
    MCPQueue(server, **queue_kwargs)
    return server


def test_an_unauthenticated_queue_next_to_an_auth_middleware_warns(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        _old_style()._build_lowlevel_server()
    assert "job queue tools" in caplog.text and "MCPQueue(server, auth=True)" in caplog.text


def test_an_authenticated_queue_does_not_warn(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        _old_style(auth=True)._build_lowlevel_server()
        new = MCPServer("new", auth=APIKeyAuth(KEYS))
        MCPQueue(new)
        new._build_lowlevel_server()
        bare = MCPServer("bare")
        MCPQueue(bare)
        bare._build_lowlevel_server()
    assert "job queue tools" not in caplog.text
