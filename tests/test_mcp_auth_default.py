"""``MCPServer(auth=...)``: authenticated unless ``public=True``.

One provider on the server protects every tool, resource and prompt.
``public=True`` is the only way to open one.  Rules from the server, the
routers and the definition add up, and nothing below can remove a rule
from above.
"""

from __future__ import annotations

import asyncio
import logging
import warnings
from typing import Any

import pytest

from promptise.mcp.server import (
    APIKeyAuth,
    AuthMiddleware,
    HasRole,
    HasScope,
    JWTAuth,
    MCPRouter,
    MCPServer,
    RequestContext,
    RequireAuth,
    TestClient,
    mount,
)
from promptise.mcp.server._errors import AuthenticationError

CLERK = {"x-api-key": "clerk-key"}
ADMIN = {"x-api-key": "admin-key"}
WRONG = {"x-api-key": "not-a-key"}
EMPTY = {"x-api-key": ""}


def _keys() -> APIKeyAuth:
    return APIKeyAuth(
        {
            "clerk-key": {"client_id": "clerk-1", "roles": ["clerk"]},
            "admin-key": {"client_id": "root", "roles": ["admin"]},
        }
    )


def _server(**kwargs: Any) -> MCPServer:
    return MCPServer("hr", auth=_keys(), **kwargs)


def _full(server: MCPServer | MCPRouter) -> None:
    """One protected and one public tool, resource, template and prompt."""

    @server.tool()
    async def secret() -> str:
        """Protected by default."""
        return "TOOL-SECRET"

    @server.tool(public=True)
    async def health() -> str:
        """Open to everyone."""
        return "TOOL-PUBLIC"

    @server.resource("data://secret")
    async def secret_resource() -> str:
        return "RESOURCE-SECRET"

    @server.resource("data://public", public=True)
    async def public_resource() -> str:
        return "RESOURCE-PUBLIC"

    @server.resource_template("data://secret/{item}")
    async def secret_template(item: str) -> str:
        return f"TEMPLATE-SECRET-{item}"

    @server.resource_template("data://public/{item}", public=True)
    async def public_template(item: str) -> str:
        return f"TEMPLATE-PUBLIC-{item}"

    @server.prompt()
    async def secret_prompt() -> str:
        """Protected by default."""
        return "PROMPT-SECRET"

    @server.prompt(public=True)
    async def public_prompt() -> str:
        """Open to everyone."""
        return "PROMPT-PUBLIC"


async def _get(client: TestClient, kind: str, which: str, headers: dict[str, str] | None) -> str:
    """The text a request returns; an error's text when it is refused."""
    try:
        if kind == "tool":
            name = "secret" if which == "secret" else "health"
            return str(await client.call_tool(name, {}, headers=headers))
        if kind == "resource":
            return str(await client.read_resource(f"data://{which}", headers=headers))
        if kind == "template":
            return str(await client.read_resource(f"data://{which}/7", headers=headers))
        return str(await client.get_prompt(f"{which}_prompt", {}, headers=headers))
    except Exception as exc:
        return f"REFUSED {type(exc).__name__}: {exc}"


KINDS = ["tool", "resource", "template", "prompt"]


# ---------------------------------------------------------------------------
# The default: every definition needs a verified caller
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("headers", [None, WRONG, EMPTY, {}], ids=["none", "wrong", "empty", "{}"])
async def test_no_valid_credential_never_reaches_a_protected_definition(kind, headers) -> None:
    server = _server()
    _full(server)
    out = await _get(TestClient(server), kind, "secret", headers)
    assert "SECRET" not in out


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("headers", [CLERK, ADMIN])
async def test_a_valid_credential_reaches_a_protected_definition(kind, headers) -> None:
    server = _server()
    _full(server)
    assert "SECRET" in await _get(TestClient(server), kind, "secret", headers)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("headers", [None, WRONG, CLERK], ids=["none", "wrong", "valid"])
async def test_public_definitions_answer_everyone(kind, headers) -> None:
    server = _server()
    _full(server)
    assert "PUBLIC" in await _get(TestClient(server), kind, "public", headers)


@pytest.mark.asyncio
async def test_the_refusal_is_an_authentication_error() -> None:
    server = _server()
    _full(server)
    out = str(await TestClient(server).call_tool("secret", {}))
    assert "AUTHENTICATION_ERROR" in out


@pytest.mark.asyncio
async def test_the_handler_does_not_run_for_a_refused_call() -> None:
    server = _server()
    ran: list[str] = []

    @server.tool()
    async def wipe() -> str:
        """Has a side effect."""
        ran.append("wipe")
        return "done"

    client = TestClient(server)
    await client.call_tool("wipe", {})
    await client.call_tool("wipe", {}, headers=WRONG)
    assert ran == []
    await client.call_tool("wipe", {}, headers=CLERK)
    assert ran == ["wipe"]


@pytest.mark.asyncio
async def test_the_caller_is_on_the_context() -> None:
    server = _server()

    @server.tool()
    async def whoami(ctx: RequestContext) -> str:
        """Who is calling."""
        return f"{ctx.client_id}:{sorted(ctx.client.roles)}"

    assert "root:['admin']" in str(await TestClient(server).call_tool("whoami", {}, headers=ADMIN))


@pytest.mark.asyncio
async def test_auth_runs_before_every_other_middleware() -> None:
    server = _server()
    seen: list[str | None] = []

    @server.middleware
    async def spy(ctx: RequestContext, call_next: Any) -> Any:
        seen.append(ctx.client_id)
        return await call_next(ctx)

    _full(server)
    client = TestClient(server)
    await client.call_tool("secret", {})
    assert seen == []  # refused before the spy
    await client.call_tool("secret", {}, headers=CLERK)
    assert seen == ["clerk-1"]


@pytest.mark.asyncio
async def test_a_jwt_provider_works_the_same_way() -> None:
    jwt_auth = JWTAuth(secret="auth-default-test-secret-32-bytes-long!")
    server = MCPServer("hr", auth=jwt_auth)
    _full(server)
    client = TestClient(server)
    token = jwt_auth.create_token({"sub": "agent-7", "roles": ["clerk"]}, expires_in=60)
    forged = JWTAuth(secret="another-secret-that-is-32-bytes-long!!").create_token(
        {"sub": "agent-7"}, expires_in=60
    )
    assert "SECRET" in await _get(client, "tool", "secret", {"authorization": f"Bearer {token}"})
    assert "SECRET" not in await _get(
        client, "tool", "secret", {"authorization": f"Bearer {forged}"}
    )
    assert "SECRET" not in await _get(client, "tool", "secret", {"authorization": "Bearer "})


@pytest.mark.asyncio
async def test_an_auth_middleware_instance_keeps_its_hook() -> None:
    enriched: list[str] = []

    def enrich(client: Any, ctx: RequestContext) -> None:
        enriched.append(client.client_id)
        client.extra["plan"] = "pro"

    server = MCPServer("hr", auth=AuthMiddleware(_keys(), on_authenticate=enrich))

    @server.tool()
    async def plan(ctx: RequestContext) -> str:
        """The caller's plan."""
        return str(ctx.client.extra["plan"])

    client = TestClient(server)
    assert "pro" in str(await client.call_tool("plan", {}, headers=CLERK))
    assert enriched == ["clerk-1"]
    assert "AUTHENTICATION_ERROR" in str(await client.call_tool("plan", {}))


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [None, False, "", "   ", True])
async def test_a_provider_that_returns_no_client_id_authenticates_nobody(answer) -> None:
    class Lenient:
        async def authenticate(self, ctx: RequestContext) -> Any:
            return answer

    server = MCPServer("hr", auth=Lenient())
    _full(server)
    assert "SECRET" not in await _get(TestClient(server), "tool", "secret", CLERK)


@pytest.mark.asyncio
async def test_a_provider_that_raises_something_else_does_not_open_the_tool() -> None:
    class Broken:
        async def authenticate(self, ctx: RequestContext) -> str:
            raise RuntimeError("key store is down")

    server = MCPServer("hr", auth=Broken())
    _full(server)
    assert "SECRET" not in await _get(TestClient(server), "tool", "secret", CLERK)


# ---------------------------------------------------------------------------
# Roles and guards on top of the default
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_roles_need_no_auth_flag() -> None:
    server = _server()

    @server.tool(roles=["admin"])
    async def delete_user() -> str:
        """Admins only."""
        return "DELETED"

    client = TestClient(server)
    assert "AUTHENTICATION_ERROR" in str(await client.call_tool("delete_user", {}))
    denied = str(await client.call_tool("delete_user", {}, headers=CLERK))
    assert "ACCESS_DENIED" in denied and "DELETED" not in denied
    assert "DELETED" in str(await client.call_tool("delete_user", {}, headers=ADMIN))


@pytest.mark.asyncio
async def test_roles_and_guard_both_apply() -> None:
    server = _server()

    @server.tool(roles=["admin", "clerk"], guard=~HasRole("clerk"))
    async def audit() -> str:
        """Admin or clerk by role, but the guard excludes clerks."""
        return "AUDIT"

    client = TestClient(server)
    assert "AUDIT" not in str(await client.call_tool("audit", {}, headers=CLERK))
    assert "AUDIT" in str(await client.call_tool("audit", {}, headers=ADMIN))


@pytest.mark.asyncio
async def test_guards_list_and_guard_both_apply() -> None:
    server = _server()

    @server.tool(guards=[HasRole("admin", "clerk")], guard=HasRole("admin"))
    async def audit() -> str:
        """Both must pass."""
        return "AUDIT"

    client = TestClient(server)
    assert "AUDIT" not in str(await client.call_tool("audit", {}, headers=CLERK))
    assert "AUDIT" in str(await client.call_tool("audit", {}, headers=ADMIN))


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["resource", "prompt"])
async def test_roles_apply_to_resources_and_prompts(kind) -> None:
    server = _server()

    @server.resource("data://secret", roles=["admin"])
    async def secret_resource() -> str:
        return "RESOURCE-SECRET"

    @server.prompt(guard=HasRole("admin"))
    async def secret_prompt() -> str:
        """Admins only."""
        return "PROMPT-SECRET"

    client = TestClient(server)
    assert "SECRET" not in await _get(client, kind, "secret", None)
    assert "SECRET" not in await _get(client, kind, "secret", CLERK)
    assert "SECRET" in await _get(client, kind, "secret", ADMIN)


@pytest.mark.asyncio
async def test_a_custom_guard_on_a_public_tool_still_runs() -> None:
    class Closed:
        async def check(self, ctx: RequestContext) -> bool:
            return False

    server = _server()

    @server.tool(public=True, guard=Closed())
    async def status() -> str:
        """Public, but the feature is switched off."""
        return "STATUS"

    out = str(await TestClient(server).call_tool("status", {}, headers=ADMIN))
    assert "ACCESS_DENIED" in out and "STATUS" not in out


# ---------------------------------------------------------------------------
# public=True cannot be combined with anything that needs a caller
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "options",
    [
        {"auth": True},
        {"roles": ["admin"]},
        {"guard": HasRole("admin")},
        {"guards": [HasScope("read")]},
        {"guard": RequireAuth()},
        {"guard": ~HasRole("banned")},
        {"guard": HasRole("admin") | HasScope("read")},
    ],
    ids=["auth", "roles", "guard", "guards", "require-auth", "not", "or"],
)
@pytest.mark.parametrize("kind", ["tool", "resource", "template", "prompt"])
def test_public_with_a_caller_requirement_is_refused_at_registration(kind, options) -> None:
    for target in (_server(), MCPServer("legacy"), MCPRouter()):
        register = {
            "tool": lambda t=target: t.tool(public=True, **options),
            "resource": lambda t=target: t.resource("data://x", public=True, **options),
            "template": lambda t=target: t.resource_template(
                "data://x/{i}", public=True, **options
            ),
            "prompt": lambda t=target: t.prompt(public=True, **options),
        }[kind]

        async def handler(i: str = "") -> str:
            return "x"

        with pytest.raises(ValueError, match="public"), warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            register()(handler)


@pytest.mark.parametrize("value", ["yes", 1, None, "false"])
def test_public_must_be_a_real_boolean(value) -> None:
    server = _server()
    with pytest.raises(TypeError, match="public="):

        @server.tool(public=value)
        async def x() -> str:
            return "x"


@pytest.mark.parametrize("flag", ["require_auth", "require_tenant"])
def test_require_auth_allows_no_public_definitions(flag) -> None:
    server = MCPServer("hr", auth=_keys(), **{flag: True})
    with pytest.raises(ValueError, match="require_auth"):

        @server.tool(public=True)
        async def health() -> str:
            return "ok"

    router = MCPRouter()

    @router.tool(public=True)
    async def ping() -> str:
        return "pong"

    with pytest.raises(ValueError, match="require_auth"):
        server.include_router(router)


@pytest.mark.asyncio
async def test_public_is_harmless_on_a_server_without_auth() -> None:
    server = MCPServer("open")

    @server.tool(public=True)
    async def health() -> str:
        """Public either way."""
        return "ok"

    @server.tool()
    async def plain() -> str:
        """Unprotected, as before."""
        return "plain"

    client = TestClient(server)
    assert "ok" in str(await client.call_tool("health", {}))
    assert "plain" in str(await client.call_tool("plain", {}))
    assert [t.name for t in await client.list_tools()] == ["health", "plain"]


# ---------------------------------------------------------------------------
# Misconfiguration fails at once
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [True, False, "secret", JWTAuth, APIKeyAuth, 0, object()])
def test_auth_must_be_a_provider(value) -> None:
    with pytest.raises(TypeError, match="auth provider"):
        MCPServer("hr", auth=value)


def test_auth_cannot_be_configured_twice() -> None:
    server = _server()
    with pytest.raises(ValueError, match="configured twice"):
        server.add_middleware(AuthMiddleware(_keys()))
    # Nothing was added.
    assert sum(isinstance(m, AuthMiddleware) for m in server._middlewares) == 1


def test_roles_must_be_a_list() -> None:
    server = _server()
    with pytest.raises(TypeError, match="list of role names"):

        @server.tool(roles="admin")
        async def x() -> str:
            return "x"

    with pytest.raises(TypeError, match="list of role names"):
        MCPRouter(roles="admin")


@pytest.mark.parametrize("bad", [HasRole, "admin", 1, lambda ctx: True])
def test_a_guard_must_be_a_guard_instance(bad) -> None:
    server = _server()
    for options in ({"guard": bad}, {"guards": [bad]}):
        with pytest.raises(TypeError, match="guard"):

            @server.tool(**options)
            async def x() -> str:
                return "x"

    with pytest.raises(TypeError, match="guard"):
        MCPRouter(guard=bad)


def test_auth_true_on_an_auth_server_warns_once_it_is_redundant() -> None:
    server = _server()
    with pytest.warns(DeprecationWarning, match="auth=True is not needed"):

        @server.tool(auth=True)
        async def x() -> str:
            return "x"

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        @server.tool()
        async def y() -> str:
            return "y"


def test_auth_true_without_server_auth_does_not_warn() -> None:
    server = MCPServer("legacy")
    with warnings.catch_warnings():
        warnings.simplefilter("error")

        @server.tool(auth=True)
        async def x() -> str:
            return "x"


# ---------------------------------------------------------------------------
# Routers: rules add up, nothing below removes a rule from above
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("router_auth", [None, False, True])
async def test_router_tools_are_protected_by_the_server_default(router_auth) -> None:
    server = _server()
    router = MCPRouter(prefix="r", auth=router_auth)

    @router.tool()
    async def secret() -> str:
        """No flag of its own."""
        return "ROUTER-SECRET"

    server.include_router(router)
    client = TestClient(server)
    assert "SECRET" not in str(await client.call_tool("r_secret", {}))
    assert "SECRET" in str(await client.call_tool("r_secret", {}, headers=CLERK))


@pytest.mark.asyncio
async def test_a_public_tool_in_a_plain_router_stays_public() -> None:
    server = _server()
    router = MCPRouter(auth=False)
    _full(router)
    server.include_router(router)
    client = TestClient(server)
    for kind in KINDS:
        assert "PUBLIC" in await _get(client, kind, "public", None)
        assert "SECRET" not in await _get(client, kind, "secret", None)
        assert "SECRET" in await _get(client, kind, "secret", CLERK)


@pytest.mark.asyncio
async def test_router_roles_cover_every_definition_in_it() -> None:
    server = _server()
    admin = MCPRouter(roles=["admin"])

    @admin.tool()
    async def secret() -> str:
        """Admin router."""
        return "TOOL-SECRET"

    @admin.resource("data://secret")
    async def secret_resource() -> str:
        return "RESOURCE-SECRET"

    @admin.prompt()
    async def secret_prompt() -> str:
        """Admin router."""
        return "PROMPT-SECRET"

    server.include_router(admin)
    client = TestClient(server)
    for kind in ["tool", "resource", "prompt"]:
        assert "SECRET" not in await _get(client, kind, "secret", None)
        assert "SECRET" not in await _get(client, kind, "secret", CLERK)
        assert "SECRET" in await _get(client, kind, "secret", ADMIN)


@pytest.mark.asyncio
async def test_router_and_tool_rules_both_apply() -> None:
    server = _server()
    staff = MCPRouter(guard=HasRole("admin") | HasRole("clerk"))

    @staff.tool(roles=["admin"])
    async def secret() -> str:
        """Router lets staff in; the tool narrows to admins."""
        return "TOOL-SECRET"

    @staff.tool()
    async def lookup() -> str:
        """Any staff."""
        return "LOOKUP"

    server.include_router(staff)
    client = TestClient(server)
    assert "SECRET" not in str(await client.call_tool("secret", {}, headers=CLERK))
    assert "SECRET" in str(await client.call_tool("secret", {}, headers=ADMIN))
    assert "LOOKUP" in str(await client.call_tool("lookup", {}, headers=CLERK))
    assert "LOOKUP" not in str(await client.call_tool("lookup", {}))


@pytest.mark.asyncio
async def test_nested_routers_inherit_every_rule_above() -> None:
    server = _server()
    outer = MCPRouter(prefix="o", roles=["admin"])
    inner = MCPRouter(prefix="i", auth=False)

    @inner.tool()
    async def secret() -> str:
        """Two routers deep."""
        return "TOOL-SECRET"

    outer.include_router(inner)
    server.include_router(outer)
    client = TestClient(server)
    assert "SECRET" not in str(await client.call_tool("o_i_secret", {}))
    assert "SECRET" not in str(await client.call_tool("o_i_secret", {}, headers=CLERK))
    assert "SECRET" in str(await client.call_tool("o_i_secret", {}, headers=ADMIN))


@pytest.mark.parametrize(
    "router_options",
    [
        {"auth": True},
        {"roles": ["admin"]},
        {"guard": HasRole("admin")},
        {"guards": [RequireAuth()]},
    ],
    ids=["auth", "roles", "guard", "guards"],
)
@pytest.mark.parametrize("nested", [False, True])
def test_a_public_tool_cannot_hide_in_a_protected_router(router_options, nested) -> None:
    protected = MCPRouter(**router_options)
    holder = protected
    if nested:
        holder = MCPRouter(auth=False)
        protected.include_router(holder)

    @holder.tool(public=True)
    async def health() -> str:
        return "ok"

    for server in (_server(), MCPServer("legacy")):
        with pytest.raises(ValueError, match="public=True but its router requires"):
            server.include_router(protected)


@pytest.mark.asyncio
async def test_mounted_tools_are_protected_by_the_parent() -> None:
    child = MCPServer("child")

    @child.tool()
    async def secret() -> str:
        """Unprotected on its own server."""
        return "CHILD-SECRET"

    parent = _server()
    mount(parent, child, prefix="c")
    client = TestClient(parent)
    assert "SECRET" not in str(await client.call_tool("c_secret", {}))
    assert "SECRET" in str(await client.call_tool("c_secret", {}, headers=CLERK))


def _child_with_router_tool(**server_options: Any) -> MCPServer:
    child = MCPServer("child", **server_options)
    router = MCPRouter()

    @router.tool()
    async def secret() -> str:
        """Came in through a router, with no flag of its own."""
        return "CHILD-SECRET"

    @router.resource("data://child-secret")
    async def secret_resource() -> str:
        return "CHILD-SECRET"

    child.include_router(router)
    return child


@pytest.mark.asyncio
@pytest.mark.parametrize("style", ["auth", "require_auth"])
async def test_a_mounted_child_brings_its_own_protection(style) -> None:
    """Mounted before the child was ever built, into a parent with no auth."""
    if style == "auth":
        child = _child_with_router_tool(auth=_keys())
    else:
        child = _child_with_router_tool(require_auth=True)
        child.add_middleware(AuthMiddleware(_keys()))
    parent = MCPServer("parent")
    mount(parent, child, prefix="c")
    client = TestClient(parent)
    assert "SECRET" not in str(await client.call_tool("c_secret", {}))
    assert "SECRET" not in str(await client.call_tool("c_secret", {}, headers=WRONG))
    assert "SECRET" in str(await client.call_tool("c_secret", {}, headers=CLERK))
    try:
        read = str(await client.read_resource("data://child-secret"))
    except Exception as exc:
        read = f"REFUSED {exc}"
    assert "SECRET" not in read
    assert "SECRET" in str(await client.read_resource("data://child-secret", headers=CLERK))


@pytest.mark.asyncio
async def test_a_mounted_public_tool_stays_public_and_opens_nothing_else() -> None:
    child = MCPServer("child", auth=_keys())

    @child.tool(public=True)
    async def health() -> str:
        """Public on the child."""
        return "CHILD-PUBLIC"

    @child.tool()
    async def secret() -> str:
        """Protected on the child."""
        return "CHILD-SECRET"

    parent = _server()
    _full(parent)
    mount(parent, child, prefix="c")
    client = TestClient(parent)
    assert "PUBLIC" in str(await client.call_tool("c_health", {}))
    assert "SECRET" not in str(await client.call_tool("c_secret", {}))
    assert "SECRET" not in str(await client.call_tool("secret", {}))
    assert {t.name for t in await client.list_tools()} == {"health", "c_health"}


@pytest.mark.asyncio
async def test_a_parent_with_require_auth_closes_a_mounted_public_tool() -> None:
    child = MCPServer("child", auth=_keys())

    @child.tool(public=True)
    async def health() -> str:
        """Public on the child."""
        return "CHILD-PUBLIC"

    parent = _server(require_auth=True)
    mount(parent, child, prefix="c")
    client = TestClient(parent)
    assert "PUBLIC" not in str(await client.call_tool("c_health", {}))
    assert "PUBLIC" in str(await client.call_tool("c_health", {}, headers=CLERK))


# ---------------------------------------------------------------------------
# Listing: a caller without valid credentials sees only what is public
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [None, WRONG, EMPTY], ids=["none", "wrong", "empty"])
async def test_lists_show_only_public_definitions_to_an_unverified_caller(headers) -> None:
    server = _server()
    _full(server)
    client = TestClient(server)
    assert [t.name for t in await client.list_tools(headers=headers)] == ["health"]
    assert [str(r.uri) for r in await client.list_resources(headers=headers)] == ["data://public"]
    templates = await client.list_resource_templates(headers=headers)
    assert [getattr(t, "uri_template", None) or t.uriTemplate for t in templates] == [
        "data://public/{item}"
    ]
    assert [p.name for p in await client.list_prompts(headers=headers)] == ["public_prompt"]


@pytest.mark.asyncio
async def test_lists_show_everything_to_a_verified_caller() -> None:
    server = _server()
    _full(server)
    client = TestClient(server)
    assert {t.name for t in await client.list_tools(headers=CLERK)} == {"secret", "health"}
    assert len(await client.list_resources(headers=CLERK)) >= 2
    assert {p.name for p in await client.list_prompts(headers=CLERK)} == {
        "secret_prompt",
        "public_prompt",
    }


@pytest.mark.asyncio
async def test_hide_unauthorized_tools_still_filters_by_role() -> None:
    server = _server(hide_unauthorized_tools=True)
    _full(server)

    @server.tool(roles=["admin"])
    async def delete_user() -> str:
        """Admins only."""
        return "DELETED"

    client = TestClient(server)
    assert {t.name for t in await client.list_tools()} == {"health"}
    assert {t.name for t in await client.list_tools(headers=CLERK)} == {"secret", "health"}
    assert {t.name for t in await client.list_tools(headers=ADMIN)} == {
        "secret",
        "health",
        "delete_user",
    }


@pytest.mark.asyncio
async def test_the_manifest_is_not_served_to_an_unverified_caller() -> None:
    server = _server()
    _full(server)
    server._build_lowlevel_server()  # registers docs://manifest
    client = TestClient(server)
    try:
        out = str(await client.read_resource("docs://manifest"))
    except Exception as exc:
        out = f"REFUSED {exc}"
    assert "secret" not in out
    assert "secret" in str(await client.read_resource("docs://manifest", headers=CLERK))


# ---------------------------------------------------------------------------
# The HTTP gate
# ---------------------------------------------------------------------------


def test_the_http_gate_is_on_while_nothing_is_public() -> None:
    server = _server()

    @server.tool()
    async def secret() -> str:
        return "x"

    assert server._gate_all_requests() is True
    assert server._transport_auth_gate() is not None

    @server.tool(public=True)
    async def health() -> str:
        return "ok"

    # The gate stays installed: it stops refusing, and still binds a session
    # to the credential that opened it.
    assert server._gate_all_requests() is False
    gate = server._transport_auth_gate()
    assert gate is not None and gate.required() is False


def test_a_server_without_auth_has_no_gate() -> None:
    server = MCPServer("open")
    assert server._gate_all_requests() is False


# ---------------------------------------------------------------------------
# Fail closed when something is off
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_tool_registered_while_serving_is_protected() -> None:
    server = _server()
    server._build_lowlevel_server()
    server._loop = asyncio.get_running_loop()  # as when a client is connected

    @server.tool()
    async def late() -> str:
        """Added after startup."""
        return "LATE-SECRET"

    router = MCPRouter(prefix="late")

    @router.tool()
    async def also() -> str:
        """Added after startup through a router."""
        return "LATE-SECRET"

    server.include_router(router)
    assert server._tool_registry.get("late").auth is True
    assert server._tool_registry.get("late_also").auth is True
    client = TestClient(server)
    for name in ("late", "late_also"):
        assert "SECRET" not in str(await client.call_tool(name, {}))
        assert "SECRET" in str(await client.call_tool(name, {}, headers=CLERK))


@pytest.mark.asyncio
async def test_removing_the_middleware_refuses_calls_instead_of_opening_them() -> None:
    server = _server()
    _full(server)
    server._middlewares.clear()
    client = TestClient(server)
    for kind in KINDS:
        assert "SECRET" not in await _get(client, kind, "secret", None)
        assert "SECRET" not in await _get(client, kind, "secret", CLERK)


@pytest.mark.asyncio
async def test_a_cleared_auth_flag_does_not_open_a_tool() -> None:
    server = _server()
    _full(server)
    client = TestClient(server)
    await client.call_tool("secret", {}, headers=CLERK)  # flags applied
    object.__setattr__(server._tool_registry.get("secret"), "auth", False)
    assert "SECRET" not in str(await client.call_tool("secret", {}))


@pytest.mark.asyncio
async def test_a_request_without_a_definition_is_authenticated() -> None:
    server = _server()
    middleware = server._auth_middleware
    ctx = RequestContext(server_name="hr", meta={})

    async def call_next(ctx: RequestContext) -> str:
        return "REACHED"

    with pytest.raises(AuthenticationError):
        await middleware(ctx, call_next)


@pytest.mark.asyncio
async def test_public_set_after_the_fact_on_a_guarded_tool_is_ignored(caplog) -> None:
    server = _server()

    @server.tool(roles=["admin"])
    async def delete_user() -> str:
        """Admins only."""
        return "DELETED"

    object.__setattr__(server._tool_registry.get("delete_user"), "public", True)
    client = TestClient(server)
    with caplog.at_level(logging.WARNING):
        assert "DELETED" not in str(await client.call_tool("delete_user", {}))
        assert "DELETED" not in str(await client.call_tool("delete_user", {}, headers=CLERK))
    assert "requires authentication" in caplog.text
    assert [t.name for t in await client.list_tools()] == []


@pytest.mark.asyncio
async def test_public_is_not_a_truthy_check() -> None:
    server = _server()
    _full(server)
    object.__setattr__(server._tool_registry.get("secret"), "public", "no")
    client = TestClient(server)
    assert "SECRET" not in str(await client.call_tool("secret", {}))


@pytest.mark.asyncio
async def test_versioned_tools_are_protected_under_every_name() -> None:
    server = _server()

    @server.tool(version="1.0")
    async def charge() -> str:
        """Version 1."""
        return "CHARGED-V1"

    @server.tool(version="2.0")
    async def charge() -> str:  # noqa: F811
        """Version 2."""
        return "CHARGED-V2"

    client = TestClient(server)
    names = [t.name for t in await client.list_tools(headers=CLERK)]
    assert len(names) >= 2
    for name in names:
        assert "CHARGED" not in str(await client.call_tool(name, {}))
        assert "CHARGED" in str(await client.call_tool(name, {}, headers=CLERK))
    assert await client.list_tools() == []


@pytest.mark.asyncio
async def test_tools_from_an_openapi_spec_are_protected() -> None:
    from promptise.mcp.server import OpenAPIProvider

    spec = {
        "openapi": "3.0.0",
        "info": {"title": "vendor", "version": "1"},
        "servers": [{"url": "http://93.184.215.14"}],  # a public literal; never contacted
        "paths": {"/status": {"get": {"operationId": "vendor_status", "summary": "Status"}}},
    }
    server = _server()
    OpenAPIProvider(spec).register(server)
    client = TestClient(server)
    out = str(await client.call_tool("vendor_status", {}))
    assert "AUTHENTICATION_ERROR" in out
    assert await client.list_tools() == []
    assert server._tool_registry.get("vendor_status").auth is True


@pytest.mark.asyncio
async def test_require_tenant_on_top_of_auth() -> None:
    keys = APIKeyAuth(
        {
            "t-key": {"client_id": "a", "tenant_id": "acme"},
            "no-tenant": {"client_id": "b"},
        }
    )
    server = MCPServer("hr", auth=keys, require_tenant=True)

    @server.tool()
    async def secret() -> str:
        """Needs a tenant."""
        return "TOOL-SECRET"

    client = TestClient(server)
    assert "SECRET" not in str(await client.call_tool("secret", {}))
    assert "SECRET" not in str(
        await client.call_tool("secret", {}, headers={"x-api-key": "no-tenant"})
    )
    assert "SECRET" in str(await client.call_tool("secret", {}, headers={"x-api-key": "t-key"}))


# ---------------------------------------------------------------------------
# Servers without auth= behave as before
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_old_spelling_still_works() -> None:
    server = MCPServer("legacy")
    server.add_middleware(AuthMiddleware(_keys()))

    @server.tool(auth=True, roles=["admin"])
    async def delete_user() -> str:
        """Admins only."""
        return "DELETED"

    @server.tool(auth=True)
    async def secret() -> str:
        """Any caller."""
        return "TOOL-SECRET"

    @server.tool()
    async def health() -> str:
        """Public, as before."""
        return "ok"

    client = TestClient(server)
    assert "ok" in str(await client.call_tool("health", {}))
    assert "SECRET" not in str(await client.call_tool("secret", {}))
    assert "SECRET" in str(await client.call_tool("secret", {}, headers=CLERK))
    assert "DELETED" not in str(await client.call_tool("delete_user", {}, headers=CLERK))
    assert "DELETED" in str(await client.call_tool("delete_user", {}, headers=ADMIN))
    # Lists are not filtered without auth= or hide_unauthorized_tools.
    assert {t.name for t in await client.list_tools()} == {"delete_user", "secret", "health"}


# ---------------------------------------------------------------------------
# before_auth=True: observers that also see refused calls
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_before_auth_middleware_sees_refused_calls_and_cannot_open_them() -> None:
    server = _server()
    outcomes: list[tuple[str | None, str]] = []

    async def audit(ctx: RequestContext, call_next: Any) -> Any:
        try:
            result = await call_next(ctx)
        except Exception as exc:
            outcomes.append((ctx.client_id, type(exc).__name__))
            raise
        outcomes.append((ctx.client_id, "ok"))
        return result

    after: list[str | None] = []

    async def inner(ctx: RequestContext, call_next: Any) -> Any:
        after.append(ctx.client_id)
        return await call_next(ctx)

    server.add_middleware(inner)
    server.add_middleware(audit, before_auth=True)
    _full(server)
    assert server._middlewares.index(audit) < server._middlewares.index(server._auth_middleware)

    client = TestClient(server)
    assert "SECRET" not in str(await client.call_tool("secret", {}))
    assert "SECRET" not in str(await client.call_tool("secret", {}, headers=WRONG))
    assert "SECRET" in str(await client.call_tool("secret", {}, headers=CLERK))
    assert outcomes == [
        (None, "AuthenticationError"),
        (None, "AuthenticationError"),
        ("clerk-1", "ok"),
    ]
    assert after == ["clerk-1"]  # the ordinary middleware never saw the refused calls


def test_before_auth_keeps_the_order_it_was_added_in() -> None:
    server = _server()

    async def first(ctx: RequestContext, call_next: Any) -> Any:
        return await call_next(ctx)

    async def second(ctx: RequestContext, call_next: Any) -> Any:
        return await call_next(ctx)

    server.add_middleware(first, before_auth=True)
    server.add_middleware(second, before_auth=True)
    assert server._middlewares == [first, second, server._auth_middleware]


def test_before_auth_refuses_middleware_that_could_answer_an_unverified_caller() -> None:
    from promptise.mcp.server import CacheMiddleware

    server = _server()
    with pytest.raises(ValueError, match="cannot run before authentication"):
        server.add_middleware(CacheMiddleware(), before_auth=True)
    with pytest.raises(ValueError, match="cannot run before authentication"):
        server.add_middleware(AuthMiddleware(_keys()), before_auth=True)
    assert server._middlewares == [server._auth_middleware]


def test_before_auth_needs_a_server_with_auth() -> None:
    async def spy(ctx: RequestContext, call_next: Any) -> Any:
        return await call_next(ctx)

    with pytest.raises(ValueError, match="before_auth=True needs a server created with"):
        MCPServer("legacy").add_middleware(spy, before_auth=True)


def test_the_approval_queue_tools_register_without_a_warning() -> None:
    from promptise.mcp.server import PendingApprover

    server = _server()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        PendingApprover(server)
    assert server._tool_registry.get("approvals_decide").auth is True
    legacy = MCPServer("legacy")
    PendingApprover(legacy)
    assert legacy._tool_registry.get("approvals_decide").auth is True


def test_public_with_roles_names_the_roles_not_auth() -> None:
    server = _server()
    with pytest.raises(ValueError, match="cannot require roles"):

        @server.tool(public=True, roles=["admin"])
        async def a() -> str:
            """x"""
            return ""

    with pytest.raises(ValueError, match="contradict"):

        @server.tool(public=True, auth=True)
        async def b() -> str:
            """x"""
            return ""


def test_rate_limit_warning_for_a_public_tool_does_not_suggest_auth_true() -> None:
    from promptise.mcp.server import RateLimitMiddleware
    from promptise.mcp.server._rate_limit import shared_bucket_warnings

    server = _server()
    server.add_middleware(RateLimitMiddleware(rate_per_minute=10))

    @server.tool(public=True)
    async def ping() -> str:
        """x"""
        return "pong"

    @server.tool()
    async def private() -> str:
        """x"""
        return ""

    found = shared_bucket_warnings(list(server._tool_registry.list_all()), server._middlewares)
    assert len(found) == 1
    assert "'ping'" in found[0] and "public=True" in found[0] and "key_func" in found[0]
    assert "auth=True" not in found[0] and "private" not in found[0]


@pytest.mark.asyncio
async def test_queue_auth_flag_is_quiet_and_still_protected_on_an_auth_server() -> None:
    from promptise.mcp.server import MCPQueue

    server = _server()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        queue = MCPQueue(server, auth=True)

        @queue.job(name="work")
        async def work() -> str:
            """x"""
            return "done"

        client = TestClient(server)
        names = [t.name for t in await client.list_tools(headers=CLERK)]
    assert names and await client.list_tools() == []
    for name in names:
        assert server._tool_registry.get(name).auth is True


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [0, 0.0, [], {}, (), "", "  ", None, True, False])
async def test_a_provider_that_returns_an_empty_value_does_not_authenticate(answer: Any) -> None:
    class Provider:
        async def authenticate(self, ctx: Any) -> Any:
            return answer

    server = MCPServer("s", auth=Provider())

    @server.tool()
    async def secret() -> str:
        """x"""
        return "S3CR3T"

    client = TestClient(server)
    assert "S3CR3T" not in str(await client.call_tool("secret", {}))
    assert await client.list_tools() == []


def test_before_auth_refuses_the_approval_gate() -> None:
    from promptise.mcp.server import ApprovalGateMiddleware, PendingApprover

    server = _server()
    gate = ApprovalGateMiddleware(PendingApprover(server, approver_role="admin"))
    with pytest.raises(ValueError, match="before authentication"):
        server.add_middleware(gate, before_auth=True)
    server.add_middleware(gate)


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [None, WRONG], ids=["none", "wrong"])
async def test_an_unverified_caller_cannot_tell_a_missing_name_from_a_protected_one(
    headers: Any,
) -> None:
    server = _server()

    @server.tool()
    async def secret() -> str:
        """x"""
        return "S"

    @server.tool(public=True)
    async def ping() -> str:
        """x"""
        return "pong"

    @server.resource("data://a")
    async def a() -> str:
        return "A"

    @server.prompt()
    async def p() -> str:
        """x"""
        return "P"

    client = TestClient(server)
    known = str(await client.call_tool("secret", {}, headers=headers))
    unknown = str(await client.call_tool("no_such_tool", {}, headers=headers))
    assert "AUTHENTICATION_ERROR" in known and "AUTHENTICATION_ERROR" in unknown
    assert "NOT_FOUND" not in unknown
    for call, name in (
        (client.read_resource, "data://a"),
        (client.read_resource, "data://missing"),
        (client.get_prompt, "p"),
        (client.get_prompt, "missing"),
    ):
        with pytest.raises(AuthenticationError):
            await call(name, headers=headers)
    # A verified caller still gets the plain answer.
    assert "TOOL_NOT_FOUND" in str(await client.call_tool("no_such_tool", {}, headers=CLERK))


def test_an_auth_middleware_of_an_auth_server_is_not_shared_with_another_server() -> None:
    from promptise.mcp.server import AuthMiddleware

    shared = AuthMiddleware(_keys())
    MCPServer("a", auth=shared)
    with pytest.raises(ValueError, match="separate AuthMiddleware"):
        MCPServer("b").add_middleware(shared)


def test_mounting_a_server_with_another_provider_warns(caplog: pytest.LogCaptureFixture) -> None:
    from promptise.mcp.server import mount

    parent, child, sibling = _server(), MCPServer("child", auth=_keys()), MCPServer("plain")
    with caplog.at_level(logging.WARNING, logger="promptise.server"):
        mount(parent, sibling, prefix="s")
        assert "own auth provider" not in caplog.text
        mount(parent, child, prefix="c")
    assert "own auth provider" in caplog.text
