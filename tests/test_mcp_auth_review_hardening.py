"""Edge cases around ``MCPServer(auth=...)`` that must fail closed.

Each test pins one way a server could have let a caller through, mixed up
two callers, or told an unverified caller something it should not know.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any

import httpx
import pytest
from _live_server import serve_mcp

from promptise.approval import ApprovalDecision
from promptise.mcp.server import (
    APIKeyAuth,
    ApprovalGateMiddleware,
    AuthMiddleware,
    CacheMiddleware,
    GuardBase,
    HasRole,
    HasScope,
    JWTAuth,
    MCPRouter,
    MCPServer,
    RequestContext,
    TestClient,
    mount,
)
from promptise.mcp.server import _transport as transport_module
from promptise.mcp.server._auth import chain_with_router_auth

SECRET = "a-test-secret-that-is-long-enough-123"
KEYS = {
    "user-key": {"client_id": "bob", "roles": ["user"]},
    "admin-key": {"client_id": "root", "roles": ["admin"]},
}
MCP_HEADERS = {"accept": "application/json, text/event-stream", "content-type": "application/json"}
INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-03-26",
        "capabilities": {},
        "clientInfo": {"name": "hardening-tests", "version": "0"},
    },
}


def _call(name: str, request_id: int = 2) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "tools/call",
        "params": {"name": name, "arguments": {}},
    }


def _code(result: Any) -> str:
    text = str(result)
    for code in ("AUTHENTICATION_ERROR", "ACCESS_DENIED", "INTERNAL_ERROR", "TOOL_NOT_FOUND"):
        if code in text:
            return code
    return text


# ---------------------------------------------------------------------------
# Arguments that look like protection but are not
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [1, "yes", "false", APIKeyAuth(KEYS), object()])
def test_a_router_refuses_an_auth_value_that_is_not_a_bool(value: Any) -> None:
    with pytest.raises(TypeError, match="True or False"):
        MCPRouter(prefix="x", auth=value)


@pytest.mark.parametrize("value", [1, "yes", APIKeyAuth(KEYS)])
def test_a_definition_refuses_an_auth_value_that_is_not_a_bool(value: Any) -> None:
    server = MCPServer("s")
    with pytest.raises(TypeError, match="True or False"):

        @server.tool(auth=value)
        async def t() -> str:
            """x"""
            return ""


@pytest.mark.asyncio
async def test_a_router_with_auth_true_protects_its_tools_and_resources() -> None:
    server = MCPServer("s")
    server.add_middleware(AuthMiddleware(APIKeyAuth(KEYS)))
    router = MCPRouter(prefix="r", auth=True)

    @router.tool()
    async def t() -> str:
        """x"""
        return "OPEN"

    @router.resource("data://r")
    async def r() -> str:
        return "OPEN"

    server.include_router(router)
    client = TestClient(server)
    assert _code(await client.call_tool("r_t", {})) == "AUTHENTICATION_ERROR"
    with pytest.raises(Exception, match="API key"):
        await client.read_resource("data://r")


@pytest.mark.asyncio
async def test_guards_takes_one_guard_as_well_as_a_list() -> None:
    server = MCPServer("s", auth=APIKeyAuth(KEYS))

    @server.tool(guards=HasRole("admin"))
    async def t() -> str:
        """x"""
        return "DONE"

    client = TestClient(server)
    assert _code(await client.call_tool("t", {}, headers={"x-api-key": "user-key"})) == (
        "ACCESS_DENIED"
    )
    assert "DONE" in str(await client.call_tool("t", {}, headers={"x-api-key": "admin-key"}))


def test_public_with_requires_approval_is_refused() -> None:
    server = MCPServer("s", auth=APIKeyAuth(KEYS))
    with pytest.raises(ValueError, match="requires_approval"):

        @server.tool(public=True, requires_approval=True)
        async def t() -> str:
            """x"""
            return ""


def test_public_on_a_server_without_auth_warns(caplog: pytest.LogCaptureFixture) -> None:
    server = MCPServer("legacy")
    with caplog.at_level(logging.WARNING, logger="promptise.server"):

        @server.tool(public=True)
        async def t() -> str:
            """x"""
            return ""

    assert "public=True" in caplog.text and "no effect" in caplog.text


def test_the_error_for_a_wrong_auth_argument_does_not_echo_it() -> None:
    with pytest.raises(TypeError) as raised:
        MCPServer("s", auth="sk-live-very-secret")
    assert "sk-live-very-secret" not in str(raised.value)


# ---------------------------------------------------------------------------
# One AuthMiddleware, one server
# ---------------------------------------------------------------------------


def test_an_auth_middleware_cannot_serve_two_servers_in_either_order() -> None:
    first = AuthMiddleware(APIKeyAuth(KEYS))
    MCPServer("a", auth=first)
    with pytest.raises(ValueError, match="another server"):
        MCPServer("b").add_middleware(first)
    with pytest.raises(ValueError, match="another server"):
        MCPServer("c", auth=first)

    second = AuthMiddleware(APIKeyAuth(KEYS))
    legacy = MCPServer("d")
    legacy.add_middleware(second)
    with pytest.raises(ValueError, match="another server"):
        MCPServer("e", auth=second)
    assert second._protect_all is False


@pytest.mark.asyncio
async def test_an_auth_middleware_subclass_with_its_own_init_still_works() -> None:
    class Mine(AuthMiddleware):
        def __init__(self, provider: Any) -> None:  # no super().__init__()
            self._provider = provider
            self._on_authenticate = None
            self._tenant_claim = "tenant_id"

    server = MCPServer("legacy")
    server.add_middleware(Mine(APIKeyAuth(KEYS)))

    @server.tool()
    async def open_tool() -> str:
        """x"""
        return "OPEN"

    @server.tool(auth=True)
    async def closed() -> str:
        """x"""
        return "CLOSED"

    client = TestClient(server)
    assert "OPEN" in str(await client.call_tool("open_tool", {}))
    assert _code(await client.call_tool("closed", {})) == "AUTHENTICATION_ERROR"


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_mounted_servers_provider_alone_decides_the_callers_roles_and_tenant() -> None:
    """The parent's token must not add roles or a tenant to the child's caller."""
    jwt = JWTAuth(secret=SECRET)
    parent = MCPServer("gateway", auth=jwt)
    child = MCPServer(
        "books",
        auth=APIKeyAuth(
            {"acme-read": {"client_id": "svc", "roles": ["read"], "tenant_id": "acme"}}
        ),
    )

    @child.tool()
    async def whoami(ctx: RequestContext) -> dict:
        """x"""
        return {
            "tenant": ctx.client.tenant_id,
            "roles": sorted(ctx.client.roles),
            "scopes": sorted(ctx.client.scopes),
        }

    @child.tool(roles=["admin"])
    async def close_books() -> str:
        """x"""
        return "BOOKS CLOSED"

    mount(parent, child, prefix="b")
    token = jwt.create_token(
        {"sub": "gw", "roles": ["admin"], "tenant_id": "globex", "scope": "everything"}
    )
    headers = {"authorization": f"Bearer {token}", "x-api-key": "acme-read"}
    client = TestClient(parent)
    seen = str(await client.call_tool("b_whoami", {}, headers=headers))
    assert "acme" in seen and "read" in seen
    assert "globex" not in seen and "admin" not in seen and "everything" not in seen
    assert _code(await client.call_tool("b_close_books", {}, headers=headers)) == "ACCESS_DENIED"


@pytest.mark.asyncio
async def test_tokens_without_a_subject_are_never_one_shared_caller() -> None:
    jwt = JWTAuth(secret=SECRET)
    server = MCPServer("s", auth=jwt)

    @server.tool()
    async def who(ctx: RequestContext) -> str:
        """x"""
        return f"CALLER={ctx.client_id}"

    client = TestClient(server)

    async def caller(payload: dict[str, Any]) -> str:
        token = jwt.create_token(payload)
        return str(await client.call_tool("who", {}, headers={"authorization": token}))

    assert "CALLER=service-a" in await caller({"azp": "service-a"})
    one, two = await caller({"team": "red"}), await caller({"team": "blue"})
    assert one != two and "unknown" not in one + two
    assert one == await caller({"team": "red"})  # stable across a token refresh


@pytest.mark.asyncio
async def test_api_keys_without_a_client_id_are_different_callers() -> None:
    server = MCPServer("s", auth=APIKeyAuth({"k1": {"roles": ["a"]}, "k2": {"roles": ["a"]}}))

    @server.tool()
    async def who(ctx: RequestContext) -> str:
        """x"""
        return str(ctx.client_id)

    client = TestClient(server)
    one = str(await client.call_tool("who", {}, headers={"x-api-key": "k1"}))
    two = str(await client.call_tool("who", {}, headers={"x-api-key": "k2"}))
    assert one != two and "unknown" not in one + two and "k1" not in one


# ---------------------------------------------------------------------------
# Middleware order
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_parent_cache_never_answers_before_a_mounted_servers_authentication() -> None:
    jwt = JWTAuth(secret=SECRET)
    parent = MCPServer("gateway", auth=jwt)
    parent.add_middleware(CacheMiddleware(ttl=60, scope="shared"))
    child = MCPServer("vault", auth=APIKeyAuth({"vault-key": "alice"}))

    @child.tool()
    async def secret() -> str:
        """x"""
        return "SECRET=hunter2"

    mount(parent, child, prefix="v")
    token = jwt.create_token({"sub": "anyone"})
    client = TestClient(parent)
    both = {"authorization": f"Bearer {token}", "x-api-key": "vault-key"}
    assert "hunter2" in str(await client.call_tool("v_secret", {}, headers=both))
    only_gateway = {"authorization": f"Bearer {token}"}
    again = str(await client.call_tool("v_secret", {}, headers=only_gateway))
    assert "hunter2" not in again and _code(again) == "AUTHENTICATION_ERROR"


def test_carried_authentication_sits_ahead_of_a_cache() -> None:
    own, carried, cache, other = (
        AuthMiddleware(APIKeyAuth(KEYS)),
        AuthMiddleware(APIKeyAuth(KEYS)),
        CacheMiddleware(),
        object(),
    )
    assert chain_with_router_auth([own, cache], [carried, other]) == [own, carried, cache, other]
    assert chain_with_router_auth([cache], [other, carried]) == [carried, cache, other]
    assert chain_with_router_auth([cache], [other]) == [cache, other]


def test_the_per_tool_limiter_is_never_ahead_of_authentication() -> None:
    from promptise.mcp.server import CircuitBreakerMiddleware
    from promptise.mcp.server._concurrency import (
        PerToolConcurrencyLimiter,
        insert_per_tool_limiter,
    )

    auth = AuthMiddleware(APIKeyAuth(KEYS))
    chain: list[Any] = [CircuitBreakerMiddleware(), auth]
    insert_per_tool_limiter(chain, PerToolConcurrencyLimiter())
    assert chain.index(auth) < next(
        i for i, m in enumerate(chain) if isinstance(m, PerToolConcurrencyLimiter)
    )


# ---------------------------------------------------------------------------
# Guards and approvals accept only a real yes
# ---------------------------------------------------------------------------


class Answers(GuardBase):
    def __init__(self, answer: Any) -> None:
        self.answer = answer

    async def check(self, ctx: RequestContext) -> Any:
        return self.answer


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [1, "yes", [1], object(), None, 0, False])
async def test_a_guard_allows_only_with_true(answer: Any) -> None:
    for build in (
        lambda: Answers(answer),
        lambda: Answers(answer) & Answers(True),
        lambda: Answers(answer) | Answers(False),
    ):
        server = MCPServer("s")

        @server.tool(guard=build())
        async def t() -> str:
            """x"""
            return "RAN"

        assert "RAN" not in str(await TestClient(server).call_tool("t", {}))


@pytest.mark.asyncio
async def test_a_combined_denial_names_only_the_guard_that_refused() -> None:
    server = MCPServer("s", auth=APIKeyAuth(KEYS))

    @server.tool(guard=HasRole("admin") & HasScope("write"))
    async def t() -> str:
        """x"""
        return "RAN"

    denied = str(await TestClient(server).call_tool("t", {}, headers={"x-api-key": "admin-key"}))
    assert "ACCESS_DENIED" in denied and "write" in denied
    assert "roles" not in denied


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["false", "true", 1, "no", None, 0])
async def test_the_approval_gate_runs_a_tool_only_for_an_explicit_true(answer: Any) -> None:
    async def handler(request: Any) -> ApprovalDecision:
        return ApprovalDecision(approved=answer, reviewer_id="r")

    server = MCPServer("s")
    server.add_middleware(ApprovalGateMiddleware(handler))

    @server.tool(requires_approval=True)
    async def wire() -> str:
        """x"""
        return "MONEY WIRED"

    assert "MONEY WIRED" not in str(await TestClient(server).call_tool("wire", {}))


# ---------------------------------------------------------------------------
# What an unverified caller can learn or use up
# ---------------------------------------------------------------------------


class Exploding:
    async def authenticate(self, ctx: RequestContext) -> str:
        raise RuntimeError("POST https://idp.internal/introspect client_secret=s3cr3t failed")

    async def averify_token(self, credential: str) -> bool:
        return False


def _exploding_server() -> MCPServer:
    server = MCPServer("s", auth=Exploding())

    @server.tool()
    async def known() -> str:
        """x"""
        return "KNOWN"

    @server.tool(public=True)
    async def ping() -> str:
        """x"""
        return "pong"

    return server


@pytest.mark.asyncio
async def test_a_failing_provider_says_the_same_for_a_known_and_an_unknown_name() -> None:
    client = TestClient(_exploding_server())
    known = str(await client.call_tool("known", {}))
    unknown = str(await client.call_tool("nope", {}))
    assert "s3cr3t" not in known + unknown and "idp.internal" not in known + unknown
    assert _code(known) == _code(unknown) == "INTERNAL_ERROR"


@pytest.mark.asyncio
async def test_over_http_an_unknown_name_looks_like_a_protected_one() -> None:
    server = MCPServer("s", auth=APIKeyAuth(KEYS))

    @server.tool()
    async def secret() -> str:
        """x"""
        return "SECRET"

    @server.tool(public=True)
    async def ping() -> str:
        """x"""
        return "pong"

    async with serve_mcp(server, graceful_timeout=2) as port:
        url = f"http://127.0.0.1:{port}/mcp"
        async with httpx.AsyncClient(timeout=10) as http:
            for bad in ({}, {"x-api-key": "nope"}):
                headers = {**MCP_HEADERS, **bad}
                opened = await http.post(url, json=INIT, headers=headers)
                headers["mcp-session-id"] = opened.headers["mcp-session-id"]
                await http.post(
                    url,
                    json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                    headers=headers,
                )
                known = (await http.post(url, json=_call("secret"), headers=headers)).text
                unknown = (await http.post(url, json=_call("no_such"), headers=headers)).text
                assert "AUTHENTICATION_ERROR" in known and "AUTHENTICATION_ERROR" in unknown
                assert "NOT_FOUND" not in unknown and "SECRET" not in known


@pytest.mark.asyncio
async def test_over_http_the_provider_error_text_never_reaches_the_caller() -> None:
    async with serve_mcp(_exploding_server(), graceful_timeout=2) as port:
        url = f"http://127.0.0.1:{port}/mcp"
        async with httpx.AsyncClient(timeout=10) as http:
            headers = dict(MCP_HEADERS)
            opened = await http.post(url, json=INIT, headers=headers)
            headers["mcp-session-id"] = opened.headers["mcp-session-id"]
            await http.post(
                url,
                json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                headers=headers,
            )
            for name in ("known", "no_such"):
                body = (await http.post(url, json=_call(name), headers=headers)).text
                assert "s3cr3t" not in body and "idp.internal" not in body


@pytest.mark.asyncio
async def test_a_bare_token_binds_its_session_like_a_bearer_token() -> None:
    jwt = JWTAuth(secret=SECRET)
    server = MCPServer("s", auth=jwt)

    @server.tool(public=True)
    async def ping() -> str:
        """x"""
        return "pong"

    token = jwt.create_token({"sub": "alice"})
    async with serve_mcp(server, graceful_timeout=2) as port:
        url = f"http://127.0.0.1:{port}/mcp"
        async with httpx.AsyncClient(timeout=10) as http:
            owner = {**MCP_HEADERS, "authorization": token}  # no "Bearer " prefix
            opened = await http.post(url, json=INIT, headers=owner)
            assert opened.status_code == 200
            session = {"mcp-session-id": opened.headers["mcp-session-id"]}
            thief = await http.post(url, json=_call("ping"), headers={**MCP_HEADERS, **session})
            assert thief.status_code == 404
            assert (await http.delete(url, headers={**MCP_HEADERS, **session})).status_code == 404


@pytest.mark.asyncio
async def test_anonymous_callers_cannot_use_up_the_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(transport_module, "ANONYMOUS_SESSION_LIMIT", 3)
    server = MCPServer("s", auth=APIKeyAuth(KEYS))

    @server.tool(public=True)
    async def ping() -> str:
        """x"""
        return "pong"

    async with serve_mcp(server, graceful_timeout=2) as port:
        url = f"http://127.0.0.1:{port}/mcp"
        async with httpx.AsyncClient(timeout=10) as http:
            codes = [
                (await http.post(url, json=INIT, headers=MCP_HEADERS)).status_code for _ in range(5)
            ]
            assert codes == [200, 200, 200, 503, 503]
            bad_key = {**MCP_HEADERS, "x-api-key": "nope"}
            assert (await http.post(url, json=INIT, headers=bad_key)).status_code == 503
            good = {**MCP_HEADERS, "x-api-key": "user-key"}
            assert (await http.post(url, json=INIT, headers=good)).status_code == 200


@pytest.mark.asyncio
async def test_a_provider_that_is_falsy_still_gets_the_http_gate() -> None:
    class Sized(APIKeyAuth):
        def __len__(self) -> int:
            return 0

    server = MCPServer("s", auth=Sized(KEYS))

    @server.tool()
    async def secret() -> str:
        """x"""
        return "SECRET"

    assert server._transport_auth_gate() is not None
    async with serve_mcp(server, graceful_timeout=2) as port:
        async with httpx.AsyncClient(timeout=10) as http:
            refused = await http.post(
                f"http://127.0.0.1:{port}/mcp", json=INIT, headers=MCP_HEADERS
            )
            assert refused.status_code == 401


# ---------------------------------------------------------------------------
# Rules reach definitions registered late
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_require_tenant_reaches_a_tool_registered_after_the_app_was_built() -> None:
    server = MCPServer(
        "s", auth=APIKeyAuth({"no-tenant": {"client_id": "a", "roles": []}}), require_tenant=True
    )
    server.asgi_app()

    @server.tool()
    async def data() -> str:
        """x"""
        return "TENANT-DATA"

    assert any(
        type(g).__name__ == "RequireTenant" for g in server._tool_registry.get("data").guards
    )
    out = str(await TestClient(server).call_tool("data", {}, headers={"x-api-key": "no-tenant"}))
    assert "TENANT-DATA" not in out and _code(out) == "ACCESS_DENIED"


def test_mounting_an_auth_server_into_a_plain_one_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    child = MCPServer("billing", auth=APIKeyAuth(KEYS))
    with caplog.at_level(logging.WARNING, logger="promptise.server"):
        mount(MCPServer("plain"), child, prefix="b")
    assert "created with auth=" in caplog.text


def test_starting_an_auth_server_on_stdio_warns() -> None:
    import inspect

    source = inspect.getsource(MCPServer.run_async)
    assert "starting on stdio" in source


def test_no_deprecation_warning_text_promises_public_on_a_require_auth_server() -> None:
    server = MCPServer("s", auth=APIKeyAuth(KEYS), require_auth=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        @server.tool(auth=True)
        async def t() -> str:
            """x"""
            return ""

    assert len(caught) == 1 and "public=True" not in str(caught[0].message)
    assert caught[0].filename == __file__


def test_a_non_bool_auth_raises_type_error_without_a_deprecation_warning() -> None:
    import warnings as _warnings

    server = MCPServer("s", auth=APIKeyAuth({"k": "a"}))
    with _warnings.catch_warnings():
        _warnings.simplefilter("error", DeprecationWarning)
        with pytest.raises(TypeError, match="takes True or False"):

            @server.tool(auth=1)
            async def tool() -> str:
                """Bad flag."""
                return "x"
