"""``auth=True`` holds even when no AuthMiddleware covers the call (2026-12 security review)."""

from __future__ import annotations

import json

import pytest

from promptise.mcp.server import (
    APIKeyAuth,
    AuthMiddleware,
    MCPRouter,
    MCPServer,
    TestClient,
    mount,
)
from promptise.mcp.server._errors import AuthenticationError


def _keys() -> AuthMiddleware:
    return AuthMiddleware(APIKeyAuth({"k1": {"client_id": "agent"}}))


def _code(result: list) -> str | None:
    try:
        return json.loads(result[0].text)["error"]["code"]
    except (ValueError, KeyError, TypeError):
        return None


async def test_require_auth_without_auth_middleware_refuses_calls() -> None:
    server = MCPServer("locked", require_auth=True)

    @server.tool()
    async def secret() -> str:
        return "SECRET"

    @server.resource("cfg://x")
    async def cfg() -> str:
        return "RES-SECRET"

    client = TestClient(server)
    assert _code(await client.call_tool("secret", {})) == "AUTHENTICATION_ERROR"
    with pytest.raises(AuthenticationError):
        await client.read_resource("cfg://x")


async def test_auth_true_tool_without_any_middleware_is_refused() -> None:
    server = MCPServer("s")

    @server.tool(auth=True)
    async def payroll() -> str:
        return "SALARIES"

    assert _code(await TestClient(server).call_tool("payroll", {})) == "AUTHENTICATION_ERROR"


async def test_mounted_child_keeps_its_authentication() -> None:
    child = MCPServer("child", require_auth=True)
    child.add_middleware(_keys())

    @child.tool()
    async def payroll() -> str:
        return "SALARIES"

    parent = MCPServer("gateway")
    mount(parent, child, prefix="hr")
    assert _code(await TestClient(parent).call_tool("hr_payroll", {})) == "AUTHENTICATION_ERROR"
    ok = await TestClient(parent, meta={"x-api-key": "k1"}).call_tool("hr_payroll", {})
    assert ok[0].text == "SALARIES"


async def test_router_added_while_serving_gets_its_middleware_and_limits() -> None:
    server = MCPServer("s")

    @server.tool()
    async def ping() -> str:
        return "pong"

    ll = server._build_lowlevel_server()  # serving: chains are compiled now
    late = MCPRouter(prefix="late", auth=True, middleware=[_keys()])

    @late.tool(rate_limit="1/min")
    async def wipe() -> str:
        return "wiped"

    server.include_router(late)
    from mcp.types import CallToolRequest, CallToolRequestParams

    # The low-level handler table is an SDK internal: mcp 1.x only (the
    # "MCP tests with the mcp 1.x SDK" CI job runs this).
    handlers = getattr(ll, "request_handlers", None)
    if not isinstance(handlers, dict) or CallToolRequest not in handlers:
        pytest.skip("needs the mcp 1.x low-level handler table")
    handler = handlers[CallToolRequest]
    request = CallToolRequest(
        method="tools/call", params=CallToolRequestParams(name="late_wipe", arguments={})
    )
    result = await handler(request)
    text = result.root.content[0].text
    assert json.loads(text)["error"]["code"] == "AUTHENTICATION_ERROR"


# -- resource templates and health ------------------------------------------


def test_template_param_cannot_smuggle_a_path_separator() -> None:
    server = MCPServer("files")

    @server.resource_template("files://pub/{name}")
    async def read(name: str) -> str:
        return name

    registry = server._resource_registry
    assert registry.match_template("files://pub/a.txt")[1] == {"name": "a.txt"}
    assert registry.match_template("files://pub/a%20b.txt")[1] == {"name": "a b.txt"}
    for uri in (
        "files://pub/..%2Fsecret.txt",
        "files://pub/..%2F..%2Fetc%2Fpasswd",
        "files://pub/%2e%2e",
        "files://pub/..%5Csecret.txt",
    ):
        assert registry.match_template(uri) is None, uri


async def test_readiness_resource_does_not_carry_exception_text() -> None:
    from promptise.mcp.server import HealthCheck

    server = MCPServer("s")
    health = HealthCheck()

    async def db() -> bool:
        raise RuntimeError("could not connect to postgres://admin:hunter2@10.0.0.5/prod")

    health.add_check("db", db)
    health.register_resources(server)
    text = str(await TestClient(server).read_resource("health://readiness"))
    assert "hunter2" not in text and "not_ready" in text
