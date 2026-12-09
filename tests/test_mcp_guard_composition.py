"""Guards combine with ``&``, ``|`` and ``~``, and a combination never
lets through a caller that a plain guard would refuse."""

from __future__ import annotations

import itertools
from typing import Any

import pytest

from promptise.mcp.server import (
    AllOf,
    AnyOf,
    APIKeyAuth,
    AuthMiddleware,
    GuardBase,
    HasAllRoles,
    HasRole,
    HasScope,
    HasTenant,
    MCPServer,
    Not,
    RequestContext,
    RequireAuth,
    RequireClientId,
    TestClient,
)
from promptise.mcp.server._guards import enforces_identity, needs_identity


class Fixed(GuardBase):
    """A custom guard with a fixed answer; counts how often it ran."""

    def __init__(self, answer: Any) -> None:
        self.answer = answer
        self.calls = 0

    async def check(self, ctx: RequestContext) -> Any:
        self.calls += 1
        return self.answer

    def describe_denial(self, ctx: RequestContext) -> str:
        return f"fixed({self.answer})"


class Plain:
    """A guard that follows the protocol but has no operators."""

    def __init__(self, answer: bool) -> None:
        self.answer = answer

    async def check(self, ctx: RequestContext) -> bool:
        return self.answer


class Raises(GuardBase):
    async def check(self, ctx: RequestContext) -> bool:
        raise RuntimeError("policy service is down")


def _ctx() -> RequestContext:
    return RequestContext(server_name="t", meta={})


# ---------------------------------------------------------------------------
# Truth tables
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("a,b", list(itertools.product([True, False], repeat=2)))
async def test_and_or_truth_tables(a: bool, b: bool) -> None:
    assert await (Fixed(a) & Fixed(b)).check(_ctx()) is (a and b)
    assert await (Fixed(a) | Fixed(b)).check(_ctx()) is (a or b)
    assert await AllOf(Plain(a), Plain(b)).check(_ctx()) is (a and b)
    assert await AnyOf(Plain(a), Plain(b)).check(_ctx()) is (a or b)


@pytest.mark.asyncio
@pytest.mark.parametrize("a,b,c", list(itertools.product([True, False], repeat=3)))
async def test_nested_expressions(a: bool, b: bool, c: bool) -> None:
    assert await (Fixed(a) | (Fixed(b) & ~Fixed(c))).check(_ctx()) is (a or (b and not c))
    assert await ((Fixed(a) | Fixed(b)) & ~Fixed(c)).check(_ctx()) is ((a or b) and not c)
    assert await (~(Fixed(a) & Fixed(b)) | Fixed(c)).check(_ctx()) is (not (a and b) or c)


@pytest.mark.asyncio
async def test_not_inverts_a_real_boolean() -> None:
    assert await (~Fixed(False)).check(_ctx()) is True
    assert await (~Fixed(True)).check(_ctx()) is False
    assert await (~~Fixed(True)).check(_ctx()) is True
    assert await (~~Fixed(False)).check(_ctx()) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [None, 0, "", [], "no", 1, "yes"])
async def test_not_passes_only_for_exactly_false(answer: Any) -> None:
    """A guard that forgets to return, or returns 0, does not turn into a pass."""
    assert await Not(Fixed(answer)).check(_ctx()) is False


@pytest.mark.asyncio
async def test_a_guard_that_raises_never_allows() -> None:
    for expression in (Raises() & Fixed(True), Raises() | Fixed(True), ~Raises()):
        with pytest.raises(RuntimeError):
            await expression.check(_ctx())


@pytest.mark.asyncio
async def test_short_circuit() -> None:
    first, second = Fixed(False), Fixed(True)
    await (first & second).check(_ctx())
    assert (first.calls, second.calls) == (1, 0)
    first, second = Fixed(True), Fixed(False)
    await (first | second).check(_ctx())
    assert (first.calls, second.calls) == (1, 0)


def test_chains_flatten_but_keep_the_grouping() -> None:
    a, b, c, d = Fixed(True), Fixed(True), Fixed(True), Fixed(True)
    assert (a & b & c).guards == (a, b, c)
    assert (a | b | c).guards == (a, b, c)
    mixed = (a & b) | (c & d)
    assert isinstance(mixed, AnyOf) and all(isinstance(g, AllOf) for g in mixed.guards)


def test_operators_work_with_a_plain_guard_on_either_side() -> None:
    plain = Plain(True)
    assert isinstance(HasRole("a") & plain, AllOf)
    assert isinstance(HasRole("a") | plain, AnyOf)
    assert isinstance(AllOf(plain, HasRole("a")), AllOf)


@pytest.mark.parametrize("factory", [AllOf, AnyOf])
def test_an_empty_combination_is_refused(factory) -> None:
    with pytest.raises(ValueError, match="at least one guard"):
        factory()


@pytest.mark.parametrize("bad", [HasRole, "admin", None, 1, lambda ctx: True])
def test_only_guard_instances_combine(bad) -> None:
    for build in (
        lambda: AllOf(HasRole("a"), bad),
        lambda: AnyOf(bad),
        lambda: Not(bad),
        lambda: HasRole("a") & bad,
        lambda: HasRole("a") | bad,
    ):
        with pytest.raises(TypeError, match="guard"):
            build()


# ---------------------------------------------------------------------------
# Denial messages
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_denial_messages_explain_the_combination() -> None:
    ctx = _ctx()
    either = HasRole("admin") | HasScope("users:write")
    assert not await either.check(ctx)
    message = either.describe_denial(ctx)
    assert "Needs one of" in message and "admin" in message and "users:write" in message
    both = Fixed(False) & HasRole("admin")
    assert "fixed(False)" in both.describe_denial(ctx)


def test_a_denial_never_lists_who_is_allowed() -> None:
    ctx = _ctx()
    for guard in (RequireClientId("billing-bot"), HasTenant("acme", "globex")):
        for expression in (~guard, guard | HasRole("admin"), guard & HasRole("admin")):
            text = expression.describe_denial(ctx) + repr(expression)
            assert "billing-bot" not in text and "acme" not in text and "globex" not in text


# ---------------------------------------------------------------------------
# Which expressions need a caller
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expression", "needs", "enforces"),
    [
        (HasRole("a"), True, True),
        (Fixed(True), False, False),
        (HasRole("a") & Fixed(True), True, True),
        (HasRole("a") | Fixed(True), True, False),
        (HasRole("a") | HasScope("s"), True, True),
        (~HasRole("a"), True, False),
        (~Fixed(True), False, False),
        (Fixed(True) & (HasRole("a") | RequireAuth()), True, True),
        (Fixed(True) | (HasRole("a") & HasScope("s")), True, False),
        (~(HasRole("a") | Fixed(True)), True, False),
        (HasAllRoles("a", "b") & ~HasRole("c"), True, True),
    ],
)
def test_identity_analysis(expression, needs: bool, enforces: bool) -> None:
    assert needs_identity([expression]) is needs
    assert enforces_identity([expression]) is enforces


def test_separate_guards_all_apply_so_one_identity_guard_is_enough() -> None:
    assert enforces_identity([Fixed(True), HasRole("a")]) is True
    assert enforces_identity([Fixed(True), ~HasRole("a")]) is False
    assert needs_identity([]) is False and enforces_identity(None) is False


# ---------------------------------------------------------------------------
# End to end: a combination never serves an anonymous caller
# ---------------------------------------------------------------------------

KEYS = {
    "clerk-key": {"client_id": "clerk-1", "roles": ["clerk"]},
    "admin-key": {"client_id": "root", "roles": ["admin"]},
    "banned-key": {"client_id": "x", "roles": ["clerk", "banned"]},
}
CLERK = {"x-api-key": "clerk-key"}
ADMIN = {"x-api-key": "admin-key"}
BANNED = {"x-api-key": "banned-key"}

# Expressions an anonymous request would satisfy if nobody authenticated it.
OPEN_TO_ANONYMOUS = [
    lambda: ~HasRole("banned"),
    lambda: HasRole("admin") | Fixed(True),
    lambda: Fixed(True) | HasRole("admin"),
    lambda: ~HasRole("banned") & Fixed(True),
    lambda: ~(HasRole("banned") & HasRole("clerk")),
    lambda: AnyOf(Plain(True), HasScope("x")),
]


def _servers(expression_factory) -> list[MCPServer]:
    """The same tool on the three kinds of server: auth=, old style, no auth at all."""
    new = MCPServer("new", auth=APIKeyAuth(KEYS))
    old = MCPServer("old")
    old.add_middleware(AuthMiddleware(APIKeyAuth(KEYS)))
    bare = MCPServer("bare")
    for server in (new, old, bare):

        @server.tool(guard=expression_factory())
        async def act() -> str:
            """Guarded by an expression."""
            return "DONE"

    return [new, old, bare]


@pytest.mark.asyncio
@pytest.mark.parametrize("factory", OPEN_TO_ANONYMOUS)
@pytest.mark.parametrize("headers", [None, {"x-api-key": "wrong"}], ids=["none", "wrong"])
async def test_an_expression_with_an_identity_guard_needs_a_verified_caller(
    factory, headers
) -> None:
    for server in _servers(factory):
        out = str(await TestClient(server).call_tool("act", {}, headers=headers))
        assert "DONE" not in out, server.name
        assert server._tool_registry.get("act").auth is True


@pytest.mark.asyncio
async def test_expressions_decide_between_verified_callers() -> None:
    new, old, _ = _servers(lambda: (HasRole("admin") | HasRole("clerk")) & ~HasRole("banned"))
    for server in (new, old):
        client = TestClient(server)
        assert "DONE" in str(await client.call_tool("act", {}, headers=CLERK))
        assert "DONE" in str(await client.call_tool("act", {}, headers=ADMIN))
        denied = str(await client.call_tool("act", {}, headers=BANNED))
        assert "ACCESS_DENIED" in denied and "DONE" not in denied


@pytest.mark.asyncio
async def test_a_custom_only_expression_does_not_force_auth_on_an_old_style_server() -> None:
    """Without auth=, a tool guarded only by your own guard stays as open as before."""
    server = MCPServer("old")

    @server.tool(guard=Fixed(True) & ~Fixed(False))
    async def act() -> str:
        """Custom guards only."""
        return "DONE"

    assert server._tool_registry.get("act").auth is False
    assert "DONE" in str(await TestClient(server).call_tool("act", {}))


@pytest.mark.asyncio
async def test_hide_unauthorized_tools_evaluates_expressions() -> None:
    server = MCPServer("new", auth=APIKeyAuth(KEYS), hide_unauthorized_tools=True)

    @server.tool(guard=HasRole("admin") | (HasRole("clerk") & ~HasRole("banned")))
    async def act() -> str:
        """Staff that are not banned."""
        return "DONE"

    client = TestClient(server)
    assert [t.name for t in await client.list_tools(headers=CLERK)] == ["act"]
    assert [t.name for t in await client.list_tools(headers=ADMIN)] == ["act"]
    assert await client.list_tools(headers=BANNED) == []
    assert await client.list_tools() == []
