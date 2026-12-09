"""Guard protocol and built-in guards for role-based access control.

Guards check fine-grained permissions after authentication. JWT payload
carries roles, auth middleware extracts them, guards enforce them.

When a guard denies access, the error message includes *why* — which
roles were required, which the client has, and what's missing.  This
makes debugging auth issues straightforward instead of guessing.

Example::

    from promptise.mcp.server import MCPServer, HasRole, HasScope

    @server.tool(roles=["admin"])
    async def delete_user(user_id: str) -> str:
        return f"Deleted {user_id}"

    # Scope-based guard (OAuth2):
    @server.tool(guard=HasScope("write"))
    async def update_record(record_id: str) -> str:
        return f"Updated {record_id}"
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from ._context import RequestContext


@runtime_checkable
class Guard(Protocol):
    """Protocol for tool access guards."""

    async def check(self, ctx: RequestContext) -> bool:
        """Check whether the request is allowed.

        Args:
            ctx: The current request context.

        Returns:
            ``True`` if allowed, ``False`` to deny.
        """
        ...

    def describe_denial(self, ctx: RequestContext) -> str:
        """Return a human-readable explanation of why access was denied.

        Guards should override this to provide helpful error messages.
        The default returns a generic message with the guard class name.
        """
        return f"Access denied by {type(self).__name__}"


class GuardBase:
    """Adds ``&``, ``|`` and ``~`` to a guard.

    The built-in guards have it.  Inherit from it in your own guard to
    combine it the same way::

        class OfficeHours(GuardBase):
            async def check(self, ctx): ...

        @server.tool(guard=HasRole("admin") | (HasRole("clerk") & OfficeHours()))
        async def refund(order_id: str) -> str: ...

    A guard without it still combines through :class:`AllOf`, :class:`AnyOf`
    and :class:`Not`.
    """

    def __and__(self, other: object) -> AllOf:
        return AllOf(self, other)

    def __rand__(self, other: object) -> AllOf:
        return AllOf(other, self)

    def __or__(self, other: object) -> AnyOf:
        return AnyOf(self, other)

    def __ror__(self, other: object) -> AnyOf:
        return AnyOf(other, self)

    def __invert__(self) -> Not:
        return Not(self)

    def __bool__(self) -> bool:
        # ``a and b`` evaluates to ``b`` alone and ``a or b`` to ``a`` alone,
        # so one guard would vanish without a word.  ``not a`` would be False.
        raise TypeError(
            f"A guard has no truth value: {type(self).__name__} was used with "
            "'and', 'or', 'not' or in an 'if'. Combine guards with '&', '|' and '~', "
            "and compare with 'is None' to test whether one was given."
        )

    def __repr__(self) -> str:
        # Roles and scopes are shown; allowed client ids and tenants are not.
        required = getattr(self, "_required", None)
        inner = ", ".join(repr(r) for r in sorted(required)) if required else ""
        return f"{type(self).__name__}({inner})"


def _require_guard(candidate: object) -> None:
    """Raise ``TypeError`` unless *candidate* is a guard instance."""
    if isinstance(candidate, type):
        raise TypeError(
            f"{candidate.__name__} is a guard class, not a guard: write {candidate.__name__}(...)"
        )
    if not callable(getattr(candidate, "check", None)):
        raise TypeError(
            f"{candidate!r} is not a guard: a guard has an 'async def check(self, ctx) -> bool'"
        )


def as_guard_list(guards: Any) -> list[Any]:
    """``guards=`` as a list: ``None``, one guard or several."""
    if guards is None:
        return []
    if isinstance(guards, (list, tuple)):
        return list(guards)
    return [guards]  # guards=HasRole("admin") means the same as guard=


def passed(result: object) -> bool:
    """Whether a guard's answer allows the call: only ``True`` does.

    A guard that forgets to return, returns an un-awaited coroutine or any
    other value denies.
    """
    return result is True


def _denial_of(guard: object, ctx: RequestContext) -> str:
    describe = getattr(guard, "describe_denial", None)
    if callable(describe):
        return str(describe(ctx))
    return f"Access denied by {type(guard).__name__}"


class AllOf(GuardBase):
    """Passes when **every** guard passes (``a & b``).

    Guards run in order and stop at the first that denies.
    """

    def __init__(self, *guards: object) -> None:
        if not guards:
            raise ValueError("AllOf() needs at least one guard")
        flat: list[Any] = []
        for guard in guards:
            _require_guard(guard)
            flat.extend(guard.guards if type(guard) is AllOf else [guard])
        self.guards: tuple[Any, ...] = tuple(flat)

    async def _first_denial(self, ctx: RequestContext) -> object | None:
        for guard in self.guards:
            if not passed(await guard.check(ctx)):
                return guard
        return None

    async def check(self, ctx: RequestContext) -> bool:
        denied = await self._first_denial(ctx)
        # Remember which guard refused, so the message names that one only.
        ctx.state.setdefault("_guard_denials", {})[id(self)] = denied
        return denied is None

    def describe_denial(self, ctx: RequestContext) -> str:
        denied = ctx.state.get("_guard_denials", {}).get(id(self))
        if denied is not None:
            return _denial_of(denied, ctx)
        return "; ".join(_denial_of(g, ctx) for g in self.guards)

    def __repr__(self) -> str:
        return "(" + " & ".join(repr(g) for g in self.guards) + ")"


class AnyOf(GuardBase):
    """Passes when **at least one** guard passes (``a | b``).

    Guards run in order and stop at the first that allows.
    """

    def __init__(self, *guards: object) -> None:
        if not guards:
            raise ValueError("AnyOf() needs at least one guard")
        flat: list[Any] = []
        for guard in guards:
            _require_guard(guard)
            flat.extend(guard.guards if type(guard) is AnyOf else [guard])
        self.guards: tuple[Any, ...] = tuple(flat)

    async def check(self, ctx: RequestContext) -> bool:
        for guard in self.guards:
            if passed(await guard.check(ctx)):
                return True
        return False

    def describe_denial(self, ctx: RequestContext) -> str:
        return "Needs one of: " + " | ".join(f"({_denial_of(g, ctx)})" for g in self.guards)

    def __repr__(self) -> str:
        return "(" + " | ".join(repr(g) for g in self.guards) + ")"


class Not(GuardBase):
    """Passes when the guard denies (``~a``).

    Fails closed: it passes only when the guard returns exactly ``False``.
    A guard that returns ``None`` or raises does not turn into an approval.
    A tool with ``~HasRole("suspended")`` still needs an authenticated
    caller, so an anonymous request is refused and not waved through.
    """

    def __init__(self, guard: object) -> None:
        _require_guard(guard)
        self.guard: Any = guard

    async def check(self, ctx: RequestContext) -> bool:
        return await self.guard.check(ctx) is False

    def describe_denial(self, ctx: RequestContext) -> str:
        # The inner guard's own message explains a denial, not a pass, and its
        # repr could list who is allowed: name the guard only.
        return f"Not allowed for a caller that passes {type(self.guard).__name__}"

    def __repr__(self) -> str:
        return f"~{self.guard!r}"


class RequireAuth(GuardBase, Guard):
    """Guard that requires an authenticated ``client_id`` on the context."""

    async def check(self, ctx: RequestContext) -> bool:
        return ctx.client_id is not None

    def describe_denial(self, ctx: RequestContext) -> str:
        return "Authentication required: no client identity found on the request"


class HasRole(GuardBase, Guard):
    """Guard that requires **any** of the given roles.

    Reads roles from ``ctx.client.roles`` (or ``ctx.state["roles"]``),
    populated by ``AuthMiddleware`` from the JWT payload.

    Args:
        roles: One or more role names. Access granted if the client
            has **at least one** of these roles.
    """

    def __init__(self, *roles: str) -> None:
        self._required = set(roles)

    async def check(self, ctx: RequestContext) -> bool:
        # Prefer auth-verified ctx.client.roles if populated, fall back to
        # ctx.state["roles"] for backward compat with custom middleware
        client_roles = (
            ctx.client.roles if ctx.client and ctx.client.roles else ctx.state.get("roles", set())
        )
        return bool(self._required & client_roles)

    def describe_denial(self, ctx: RequestContext) -> str:
        client_roles = (
            ctx.client.roles if ctx.client and ctx.client.roles else ctx.state.get("roles", set())
        )
        required = ", ".join(sorted(self._required))
        actual = ", ".join(sorted(client_roles)) if client_roles else "(none)"
        return f"Requires any of roles [{required}], but client has [{actual}]"


class HasAllRoles(GuardBase, Guard):
    """Guard that requires **all** of the given roles.

    Args:
        roles: All of these roles must be present on the client.
    """

    def __init__(self, *roles: str) -> None:
        self._required = set(roles)

    async def check(self, ctx: RequestContext) -> bool:
        client_roles = (
            ctx.client.roles if ctx.client and ctx.client.roles else ctx.state.get("roles", set())
        )
        return self._required.issubset(client_roles)

    def describe_denial(self, ctx: RequestContext) -> str:
        client_roles = (
            ctx.client.roles if ctx.client and ctx.client.roles else ctx.state.get("roles", set())
        )
        missing = self._required - client_roles
        actual = ", ".join(sorted(client_roles)) if client_roles else "(none)"
        missing_str = ", ".join(sorted(missing))
        return (
            f"Requires all roles [{', '.join(sorted(self._required))}], "
            f"client has [{actual}], missing [{missing_str}]"
        )


class RequireClientId(GuardBase, Guard):
    """Guard that requires a specific ``client_id``.

    Args:
        allowed_ids: Set of allowed client identifiers.
    """

    def __init__(self, *allowed_ids: str) -> None:
        self._allowed = set(allowed_ids)

    async def check(self, ctx: RequestContext) -> bool:
        return ctx.client_id in self._allowed

    def describe_denial(self, ctx: RequestContext) -> str:
        # Never list the allowed clients: that would tell every refused
        # caller who else may call the tool.
        return f"Client '{ctx.client_id}' is not allowed to call this tool"


class RequireTenant(GuardBase, Guard):
    """Guard that requires the client to belong to *some* tenant.

    Reads ``ctx.client.tenant_id``, populated by ``AuthMiddleware`` from
    the configured JWT tenant claim (default ``tenant_id``) or from the
    API-key config dict.  Fails closed: no authentication → no tenant →
    denied.  Auto-applied to every tool when the server is built with
    ``MCPServer(require_tenant=True)``.

    Example::

        @server.tool(guard=RequireTenant())
        async def list_records() -> list:
            ...
    """

    async def check(self, ctx: RequestContext) -> bool:
        client = getattr(ctx, "client", None)
        return bool(client is not None and getattr(client, "tenant_id", None))

    def describe_denial(self, ctx: RequestContext) -> str:
        return (
            "This tool requires a tenant identity, but the client presented "
            "no tenant claim (check the token's tenant claim or the API-key "
            "config's tenant_id)"
        )


class HasTenant(GuardBase, Guard):
    """Guard that requires the client to belong to one of the given tenants.

    Args:
        tenant_ids: One or more allowed tenant identifiers.

    Example::

        @server.tool(guard=HasTenant("acme", "globex"))
        async def partner_tool() -> str:
            ...
    """

    def __init__(self, *tenant_ids: str) -> None:
        self._allowed = set(tenant_ids)

    async def check(self, ctx: RequestContext) -> bool:
        client = getattr(ctx, "client", None)
        tenant = getattr(client, "tenant_id", None) if client is not None else None
        return tenant in self._allowed

    def describe_denial(self, ctx: RequestContext) -> str:
        client = getattr(ctx, "client", None)
        tenant = getattr(client, "tenant_id", None) if client is not None else None
        # Never list the allowed tenants: they are other customers.
        if not tenant:
            return "This tool requires a tenant identity, but the client presented none"
        return f"This tool is not available to tenant '{tenant}'"


class HasScope(GuardBase, Guard):
    """Guard that requires **any** of the given OAuth2 scopes.

    Reads scopes from ``ctx.client.scopes``, populated by
    ``AuthMiddleware`` from the JWT ``scope`` claim (space-separated
    string per RFC 8693).

    .. note::

        Scopes are a JWT concept. When using ``APIKeyAuth`` without
        JWT, ``ctx.client.scopes`` will be empty and scope guards
        will always deny.  Use role-based guards (``HasRole``) for
        API key auth.

    Args:
        scopes: One or more scope strings. Access granted if the client
            has **at least one** of these scopes.

    Example::

        @server.tool(guard=HasScope("read", "admin"))
        async def get_data() -> str:
            return "data"
    """

    def __init__(self, *scopes: str) -> None:
        self._required = set(scopes)

    async def check(self, ctx: RequestContext) -> bool:
        if ctx.client is None:
            return False
        return bool(self._required & ctx.client.scopes)

    def describe_denial(self, ctx: RequestContext) -> str:
        client_scopes = ctx.client.scopes if ctx.client else set()
        required = ", ".join(sorted(self._required))
        actual = ", ".join(sorted(client_scopes)) if client_scopes else "(none)"
        return f"Requires any of scopes [{required}], but client has [{actual}]"


class HasAllScopes(GuardBase, Guard):
    """Guard that requires **all** of the given OAuth2 scopes.

    Args:
        scopes: All of these scopes must be present on the client.
    """

    def __init__(self, *scopes: str) -> None:
        self._required = set(scopes)

    async def check(self, ctx: RequestContext) -> bool:
        if ctx.client is None:
            return False
        return self._required.issubset(ctx.client.scopes)

    def describe_denial(self, ctx: RequestContext) -> str:
        client_scopes = ctx.client.scopes if ctx.client else set()
        missing = self._required - client_scopes
        actual = ", ".join(sorted(client_scopes)) if client_scopes else "(none)"
        missing_str = ", ".join(sorted(missing))
        return (
            f"Requires all scopes [{', '.join(sorted(self._required))}], "
            f"client has [{actual}], missing [{missing_str}]"
        )


#: Built-in guards that check who the caller is.  They can only pass once
#: ``AuthMiddleware`` has identified the caller, which it does only for
#: ``auth=True`` definitions.
_IDENTITY_GUARDS: tuple[type, ...] = (
    RequireAuth,
    HasRole,
    HasAllRoles,
    RequireClientId,
    RequireTenant,
    HasTenant,
    HasScope,
    HasAllScopes,
)


def _guard_needs_identity(guard: object) -> bool:
    if isinstance(guard, (AllOf, AnyOf)):
        return any(_guard_needs_identity(g) for g in guard.guards)
    if isinstance(guard, Not):
        return _guard_needs_identity(guard.guard)
    return isinstance(guard, _IDENTITY_GUARDS)


def needs_identity(guards: list[object] | None) -> bool:
    """Whether *guards* use a built-in guard that checks the caller's identity.

    Registering a tool, resource or prompt with such a guard implies
    ``auth=True`` (as ``roles=`` does): without it ``AuthMiddleware``
    never identifies the caller and the guard denies every call, even one
    with valid credentials.  Looks inside ``&``, ``|`` and ``~``
    combinations; an identity guard anywhere in one requires
    authentication.  Custom guards are not inspected.
    """
    return any(_guard_needs_identity(g) for g in guards or ())


def _guard_enforces_identity(guard: object) -> bool:
    if isinstance(guard, AllOf):
        return any(_guard_enforces_identity(g) for g in guard.guards)
    if isinstance(guard, AnyOf):
        return all(_guard_enforces_identity(g) for g in guard.guards)
    if isinstance(guard, Not):
        return False
    return isinstance(guard, _IDENTITY_GUARDS)


def enforces_identity(guards: list[object] | None) -> bool:
    """Whether *guards* can only pass for an identified caller.

    True when one of the guards, all of which must pass, is a built-in
    identity guard, or a combination that needs one on every path
    (``a & b`` with one identity guard, ``a | b`` with two).  ``~a`` never
    counts: it passes for a caller without the identity.
    """
    return any(_guard_enforces_identity(g) for g in guards or ())


def resolve_access(
    *,
    what: str,
    public: bool,
    auth: bool,
    roles: list[str] | None,
    guards: list[Any] | None,
    guard: object | None,
) -> tuple[bool, list[Any]]:
    """Validate one definition's access options; return ``(auth, guards)``.

    ``guard=`` is appended to ``guards=`` (all must pass); ``roles=`` is
    left to the caller, which adds its ``HasRole``.  ``public=True`` cannot
    be combined with anything that needs a caller.
    """
    if isinstance(roles, str):
        raise TypeError(f"{what}: roles= takes a list of role names, got the string {roles!r}")
    if not isinstance(auth, bool):
        raise TypeError(
            f"{what}: auth= takes True or False, got {type(auth).__name__}. The auth "
            "provider belongs on the server: MCPServer(auth=provider)."
        )
    all_guards = as_guard_list(guards)
    if guard is not None:
        all_guards.append(guard)
    for candidate in all_guards:
        _require_guard(candidate)
    if public is not True and public is not False:
        raise TypeError(f"{what}: public= must be True or False, got {public!r}")
    if public:
        if roles:
            raise ValueError(f"{what}: a public {what.split()[0]} cannot require roles")
        if needs_identity(all_guards):
            raise ValueError(
                f"{what}: a public {what.split()[0]} cannot have a guard that checks the "
                "caller's identity (roles, scopes, client id or tenant)"
            )
        if auth:
            raise ValueError(f"{what}: public=True and auth=True contradict each other")
    return bool(auth), all_guards
