"""MCPServer — production-grade MCP server with decorator-based registration.

Example::

    from promptise.mcp.server import MCPServer

    server = MCPServer(name="my-tools", version="1.0.0")

    @server.tool()
    async def add(a: int, b: int) -> int:
        \"\"\"Add two numbers.\"\"\"
        return a + b

    server.run()  # stdio by default
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import secrets
import warnings
import weakref
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from pydantic import AnyUrl

    from ._types import PromptDef

from mcp.server.lowlevel import NotificationOptions
from mcp.server.lowlevel import Server as LowLevelServer
from mcp.server.lowlevel.helper_types import ReadResourceContents
from mcp.types import (
    EmbeddedResource as MCPEmbeddedResource,
)
from mcp.types import (
    GetPromptResult,
    PromptArgument,
    Resource,
    ResourceTemplate,
    TextContent,
    Tool,
)
from mcp.types import (
    ImageContent as MCPImageContent,
)
from mcp.types import (
    ToolAnnotations as MCPToolAnnotations,
)
from pydantic import BaseModel

from . import _dispatch, _sdk
from ._context import RequestContext, _current_context, clear_context, set_context
from ._decorators import build_prompt_def, build_resource_def, build_tool_def
from ._di import DependencyResolver
from ._errors import MCPError, ValidationError
from ._lifecycle import LifecycleManager
from ._middleware import compile_middleware_chain, with_tool_timeout
from ._registry import PromptRegistry, ResourceRegistry, ToolRegistry
from ._transport import TransportType, run_transport
from ._validation import build_input_model, defer_validation_error, validate_arguments

logger = logging.getLogger("promptise.server")


class _LowLevelServer(LowLevelServer):  # type: ignore[type-arg]
    """``mcp`` low-level server that advertises ``listChanged`` by default.

    ``MCPServer`` sends ``notifications/{tools,resources,prompts}/list_changed``
    (see :meth:`MCPServer.notify_tools_changed`), so the capability is on
    however the initialisation options are created — including by the SDK's
    own in-memory test transport.
    """

    def create_initialization_options(
        self,
        notification_options: NotificationOptions | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if notification_options is None:
            notification_options = NotificationOptions(
                prompts_changed=True, resources_changed=True, tools_changed=True
            )
        return super().create_initialization_options(notification_options, *args, **kwargs)

    async def run(
        self,
        read_stream: Any,
        write_stream: Any,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Run the session, answering requests for unknown methods ourselves.

        A JSON-RPC request whose method this SDK does not know (an mcp 2.x
        client opens with ``server/discover``) would fail the SDK's request
        validation, which logs a ``WARNING`` with one line per request type
        (31 validation errors) and answers ``-32602 Invalid params``.  It
        gets ``-32601 Method not found`` instead, the JSON-RPC answer for
        an unknown method, logged at DEBUG; the 2.x client then falls back
        to ``initialize`` as before.  A notification of an unknown method
        is dropped, as JSON-RPC prescribes.  Every other message passes
        through untouched.
        """
        if _CLIENT_REQUEST_METHODS is None:  # SDK layout not recognised
            await super().run(read_stream, write_stream, *args, **kwargs)
            return

        import anyio

        send, receive = anyio.create_memory_object_stream[Any](0)

        async def pump() -> None:
            async with read_stream, send:
                try:
                    async for message in read_stream:
                        reply = _unknown_method_reply(message)
                        if reply is _DROP:
                            continue
                        if reply is not None:
                            await write_stream.send(reply)
                            continue
                        await send.send(message)
                except (anyio.ClosedResourceError, anyio.BrokenResourceError):
                    pass  # the session ended; the server is shutting down

        async with anyio.create_task_group() as tg:
            tg.start_soon(pump)
            try:
                await super().run(receive, write_stream, *args, **kwargs)
            finally:
                tg.cancel_scope.cancel()


def _literal_methods(root_model: Any) -> frozenset[str] | None:
    """The ``method`` literals of a ``mcp.types`` request/notification union."""
    from typing import get_args

    try:
        union = root_model.model_fields["root"].annotation
        methods = {
            method
            for member in get_args(union)
            for method in get_args(member.model_fields["method"].annotation)
        }
    except Exception:  # pragma: no cover - unexpected SDK layout
        return None
    return frozenset(methods) or None


def _client_methods() -> tuple[frozenset[str] | None, frozenset[str] | None]:
    from mcp import types as mcp_types

    return (
        _literal_methods(mcp_types.ClientRequest),
        _literal_methods(mcp_types.ClientNotification),
    )


_CLIENT_REQUEST_METHODS, _CLIENT_NOTIFICATION_METHODS = _client_methods()
_DROP = object()


def _unknown_method_reply(message: Any) -> Any:
    """A ``-32601`` reply for a request of an unknown method, ``_DROP`` or ``None``.

    ``None`` means "pass the message on to the SDK" (anything known, any
    response, anything not shaped like a JSON-RPC message).
    """
    from mcp.types import (
        METHOD_NOT_FOUND,
        ErrorData,
        JSONRPCError,
        JSONRPCMessage,
        JSONRPCNotification,
        JSONRPCRequest,
    )

    root = getattr(getattr(message, "message", None), "root", None)
    if isinstance(root, JSONRPCRequest):
        if _CLIENT_REQUEST_METHODS is None or root.method in _CLIENT_REQUEST_METHODS:
            return None
        logger.debug("Answering request for unknown method %r with -32601", root.method)
        error = JSONRPCError(
            jsonrpc="2.0",
            id=root.id,
            error=ErrorData(code=METHOD_NOT_FOUND, message="Method not found", data=root.method),
        )
        return type(message)(message=JSONRPCMessage(error))  # type: ignore[operator]
    if isinstance(root, JSONRPCNotification):
        if _CLIENT_NOTIFICATION_METHODS is None or root.method in _CLIENT_NOTIFICATION_METHODS:
            return None
        logger.debug("Ignoring notification of unknown method %r", root.method)
        return _DROP
    return None


class _ToolErrorResult(Exception):
    """A tool call that failed; its message is the error payload (JSON text).

    Raised from the low-level ``call_tool`` handler, which the MCP SDK (or,
    with ``mcp`` 2.x, :mod:`._sdk`) turns into
    ``CallToolResult(content=[TextContent(text=<message>)], isError=True)``
    -- the spec's tool-execution error, so clients can tell a failure from a
    result.  (Returning a ``CallToolResult`` directly needs a newer SDK than
    the supported ``mcp>=1.9``.)
    """


class MCPServer:
    """Production-grade MCP server with decorator-based tool registration.

    Args:
        name: Server name advertised to MCP clients.
        version: Server version string.
        instructions: Optional instructions sent to clients on initialisation.
        auth: An auth provider (``JWTAuth``, ``JwksAuth``, ``APIKeyAuth``,
            your own) or a ready ``AuthMiddleware``.  The server
            authenticates with it before any other middleware, and every
            tool, resource and prompt needs a verified caller unless it is
            registered with ``public=True``.  A caller without valid
            credentials is shown only the public ones in ``tools/list``,
            ``resources/list`` and ``prompts/list``.  Without ``auth=``,
            a definition is protected only when it says ``auth=True``,
            ``roles=`` or has an identity guard.
        require_auth: Force authentication on every registered tool,
            resource and prompt, with no ``public=True`` exceptions.
        require_tenant: Make tenant identity a server-wide invariant: every
            tool, resource and prompt authenticates and carries a
            ``RequireTenant`` guard, so a client whose token lacks the
            tenant claim is denied on every call.  Implies ``require_auth``.
        hide_unauthorized_tools: Filter ``tools/list``, ``resources/list``,
            ``resources/templates/list``, ``prompts/list`` (and the
            ``docs://manifest`` resource) per request, so each caller sees
            only what its identity may use: the request is authenticated
            with the server's ``AuthMiddleware`` and every definition's
            guards are evaluated against it.  Off by default, in which case
            everything is listed to everyone and guards apply when a tool
            is called, a resource read or a prompt requested.  Guards that
            depend on state set by other middleware (not ``AuthMiddleware``
            or its ``on_authenticate`` hook) cannot be evaluated at list
            time and hide their definition.
        cancel_grace_period: When a client cancels a call to a tool that
            takes a ``CancellationToken``, the token is set and the handler
            gets this many seconds to stop on its own before its task is
            cancelled.  The client is answered immediately either way.
        request_state_security: How the ``request_state`` of 2026-07-28
            input rounds is sealed (mcp 2.x only): an
            ``mcp.server.request_state.RequestStateSecurity``.  The state
            carries a tool's earlier elicitation answers back to the server
            and is encrypted and bound to the tool, its arguments and this
            server's name.  ``None`` (default) seals it with a key made at
            startup and held by this process, so a round answered by
            another worker or after a restart is refused; with several
            workers or replicas pass ``RequestStateSecurity(keys=[...])``
            with a shared secret of at least 32 bytes.
    """

    def __init__(
        self,
        name: str = "promptise-server",
        version: str = "0.1.0",
        *,
        instructions: str | None = None,
        auto_manifest: bool = True,
        shutdown_timeout: float | None = 30.0,
        auth: Any = None,
        require_auth: bool = False,
        require_tenant: bool = False,
        hide_unauthorized_tools: bool = False,
        cancel_grace_period: float = 5.0,
        request_state_security: Any = None,
    ) -> None:
        from .._compat import MCP_V2

        if request_state_security is not None and not MCP_V2:
            raise ValueError(
                "request_state_security needs the mcp 2.x SDK (the 2026-07-28 protocol); "
                "mcp 1.x has no input rounds"
            )
        self._request_state_security = request_state_security
        self.name = name
        self.version = version
        self.instructions = instructions
        self._shutdown_timeout = shutdown_timeout
        self._require_auth = require_auth or require_tenant
        self._require_tenant = require_tenant
        self._hide_unauthorized_tools = hide_unauthorized_tools
        self._cancel_grace_period = cancel_grace_period

        # BackgroundTasks run after the response is sent, in tasks tracked
        # here so shutdown can let them finish.
        self._background_runs: set[asyncio.Task[None]] = set()
        self._background_drain_registered = False

        self._tool_registry = ToolRegistry(on_change=lambda: self._on_registry_change("tools"))
        self._resource_registry = ResourceRegistry(
            on_change=lambda: self._on_registry_change("resources")
        )
        self._prompt_registry = PromptRegistry(
            on_change=lambda: self._on_registry_change("prompts")
        )
        self._lifecycle = LifecycleManager()

        # MCP sessions seen by this server (for list_changed notifications),
        # and the event loop serving them (set by the first request).
        self._sessions: weakref.WeakSet[Any] = weakref.WeakSet()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._pending_notifications: set[str] = set()
        self._notification_tasks: set[asyncio.Task[Any]] = set()

        # Middleware chain
        self._middlewares: list[Any] = []
        # Shared-rate-limit-bucket warnings already logged (once each)
        self._rate_limit_warned: set[str] = set()
        self._queue_warned = False

        # Auth provider (auto-tracked from AuthMiddleware for transport gating)
        self._auth_provider: Any = None
        # MCPServer(auth=...): authenticated unless public=True
        self._auth_default = False
        self._auth_middleware: Any = None
        self._public_warned: set[str] = set()
        if auth is not None:
            self._install_auth(auth)

        # Exception handler registry
        from ._exception_handlers import ExceptionHandlerRegistry

        self._exception_handlers = ExceptionHandlerRegistry()

        # Pydantic models for input validation, keyed by tool name
        self._input_models: dict[str, type] = {}

        # Versions of @server.tool(version=...) tools, and the transforms
        # applied to tools/list (add_transform)
        from ._versioning import VersionedToolRegistry

        self._tool_versions = VersionedToolRegistry()
        self._transforms: list[Any] = []

        # Auto-register manifest resource
        self._auto_manifest = auto_manifest

        # Token endpoint (None until enable_token_endpoint() is called)
        self._token_endpoint: Any = None

        # Readiness checks behind GET /health/ready (set by
        # HealthCheck.register_resources)
        self._health_check: Any = None

        # Per-session state manager
        from ._session_state import SessionManager

        self._session_manager = SessionManager()

    # ------------------------------------------------------------------
    # Decorator API
    # ------------------------------------------------------------------

    def tool(
        self,
        name: str | None = None,
        *,
        description: str | None = None,
        tags: list[str] | None = None,
        auth: bool = False,
        rate_limit: str | None = None,
        timeout: float | None = None,
        guards: list[Any] | None = None,
        roles: list[str] | None = None,
        public: bool = False,
        guard: Any | None = None,
        # Tool annotations (MCP spec hints)
        title: str | None = None,
        read_only_hint: bool | None = None,
        destructive_hint: bool | None = None,
        idempotent_hint: bool | None = None,
        open_world_hint: bool | None = None,
        # Per-tool concurrency limit
        max_concurrent: int | None = None,
        # Server-side human-in-the-loop approval
        requires_approval: bool = False,
        # Opt out of CacheMiddleware
        cache: bool = True,
        # Several versions under one name
        version: str | None = None,
    ) -> Callable[..., Any]:
        """Register a function as an MCP tool.

        Args:
            name: Tool name (defaults to function name).
            description: Tool description (defaults to docstring first line).
            tags: Optional tags for categorisation.
            auth: Require authentication for this tool.
            rate_limit: Rate limit string, e.g. ``"100/min"``.
            timeout: Per-call timeout in seconds.
            public: ``True`` opens the tool to callers without credentials
                on a server created with ``auth=``.  Cannot be combined with
                ``auth=True``, ``roles=`` or an identity guard.
            guard: One guard or guard expression, for example
                ``HasRole("admin") | HasScope("users:write")``.  Applies in
                addition to ``guards=`` and ``roles=``.
            guards: Access control guards (checked before handler).  A
                built-in identity guard (``RequireAuth``, ``HasRole``,
                ``HasScope``, ``RequireClientId``, tenant guards) implies
                ``auth=True``: it can only pass once the caller is
                authenticated.
            roles: Required roles shorthand (creates ``HasRole`` guard;
                implies ``auth=True``).
            title: Human-readable title (MCP annotation hint).
            read_only_hint: Tool does not modify state (MCP annotation hint).
            destructive_hint: Tool may perform destructive operations
                (MCP annotation hint).
            idempotent_hint: Repeated calls with same args produce same
                result (MCP annotation hint).
            open_world_hint: Tool may interact with external systems
                (MCP annotation hint).
            max_concurrent: Maximum concurrent calls for this tool.
                When reached, additional calls receive a retryable error.
            requires_approval: Require a human approval decision before every
                call to this tool, enforced **server-side** for any MCP
                client.  The server must install an
                ``ApprovalGateMiddleware`` — building a server with an
                ungated ``requires_approval`` tool raises at build time
                rather than silently not enforcing it.
            cache: ``False`` keeps a server-wide ``CacheMiddleware`` from
                caching this tool's results (use it for tools that change
                data or must always be fresh).  Tools annotated
                ``destructive_hint=True`` are never cached either.
            version: Register this function as one version of the tool
                (``"1.0"``, ``"2.1"``).  Each version is served under a
                pinned name, ``search_v1_0`` (characters other than
                letters and digits become ``_``), and the bare name runs
                the highest version (compared numerically per
                dot-separated part).  Every registration of a versioned
                name needs a version; registering a version twice raises
                ``ValueError``.

        Example::

            @server.tool()
            async def search(query: str, limit: int = 10) -> list[dict]:
                \"\"\"Search records.\"\"\"
                return await db.search(query, limit)
        """
        auth = self._server_auth(auth, public, "tool")
        if public and requires_approval:
            raise ValueError(
                "A tool cannot be public=True and requires_approval=True: a caller that has "
                "not been verified could queue approval requests."
            )

        # roles shorthand → HasRole guard
        from ._guards import as_guard_list

        all_guards = as_guard_list(guards)
        if roles:
            from ._guards import HasRole

            all_guards.append(HasRole(*roles))
            # Roles cannot be enforced without authentication — the
            # HasRole guard reads ``ctx.state["roles"]`` which is only
            # populated by ``AuthMiddleware`` when ``tool_def.auth`` is
            # truthy.  Silently upgrading here prevents the footgun
            # where ``roles=[...]`` looks like it enforces RBAC but
            # actually always denies with "client has [(none)]".
            auth = True

        # Build annotations if any hint is provided
        from ._types import ToolAnnotations

        annotations = None
        if any(
            v is not None
            for v in [title, read_only_hint, destructive_hint, idempotent_hint, open_world_hint]
        ):
            annotations = ToolAnnotations(
                title=title,
                read_only_hint=read_only_hint,
                destructive_hint=destructive_hint,
                idempotent_hint=idempotent_hint,
                open_world_hint=open_world_hint,
            )

        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            tool_def = build_tool_def(
                func,
                name=name,
                description=description,
                tags=tags,
                auth=auth,
                rate_limit=rate_limit,
                timeout=timeout,
                guards=all_guards,
                roles=roles,
                public=public,
                guard=guard,
                annotations=annotations,
                max_concurrent=max_concurrent,
                requires_approval=requires_approval,
                cache=cache,
            )
            # Pre-build the Pydantic model for validation
            excluded = _excluded_params_for(func)
            model, _ = build_input_model(func, exclude=excluded)

            if version is not None:
                from ._versioning import register_tool_version

                register_tool_version(self, tool_def.name, version, tool_def, model)
                return func

            self._tool_registry.register(tool_def)
            self._input_models[tool_def.name] = model
            return func

        return decorator

    def resource(
        self,
        uri: str,
        *,
        name: str | None = None,
        description: str | None = None,
        mime_type: str | None = None,
        tags: list[str] | None = None,
        auth: bool = False,
        roles: list[str] | None = None,
        guards: list[Any] | None = None,
        public: bool = False,
        guard: Any | None = None,
        rate_limit: str | None = None,
        timeout: float | None = None,
    ) -> Callable[..., Any]:
        """Register a function as an MCP resource.

        Reads run through the server's middleware chain, like tool calls.

        Args:
            uri: Static resource URI (e.g. ``"config://app"``).
            name: Resource name (defaults to function name).
            description: Description (defaults to docstring).
            mime_type: MIME type of the resource content.  Defaults to
                ``application/json`` for a handler annotated ``-> dict`` /
                ``-> list`` (or a Pydantic model), ``application/octet-stream``
                for ``-> bytes``, and ``text/plain`` otherwise.
            tags: Optional tags for categorisation.
            auth: Require authentication to read this resource.
            roles: Required roles shorthand (adds a ``HasRole`` guard and
                implies ``auth=True``).
            guards: Access control guards, checked before the handler.
            rate_limit: Rate limit string, e.g. ``"100/min"``.
            timeout: Per-read timeout in seconds (enforced by
                ``TimeoutMiddleware``).
        """

        auth = self._server_auth(auth, public, "resource")

        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            res_def = build_resource_def(
                func,
                uri=uri,
                name=name,
                description=description,
                mime_type=mime_type,
                is_template=False,
                tags=tags,
                auth=auth,
                roles=roles,
                guards=guards,
                public=public,
                guard=guard,
                rate_limit=rate_limit,
                timeout=timeout,
            )
            self._resource_registry.register(res_def)
            return func

        return decorator

    def resource_template(
        self,
        uri_template: str,
        *,
        name: str | None = None,
        description: str | None = None,
        mime_type: str | None = None,
        tags: list[str] | None = None,
        auth: bool = False,
        roles: list[str] | None = None,
        guards: list[Any] | None = None,
        public: bool = False,
        guard: Any | None = None,
        rate_limit: str | None = None,
        timeout: float | None = None,
    ) -> Callable[..., Any]:
        """Register a function as an MCP resource template.

        Each ``{param}`` placeholder matches one path segment and is passed
        to the handler parameter of the same name, coerced to its type hint
        (``{page}`` → ``int``).  ``{param*}`` (or ``{+param}``) matches the
        rest of the URI including ``/``, for hierarchical ids such as
        ``docs://pages/{path*}``.

        Args:
            uri_template: URI template with ``{param}`` placeholders.
            name: Resource name.
            description: Description.
            mime_type: MIME type (see :meth:`resource`).
            tags: Optional tags for categorisation.
            auth: Require authentication to read these resources.
            roles: Required roles shorthand (implies ``auth=True``).
            guards: Access control guards, checked before the handler.
            rate_limit: Rate limit string, e.g. ``"100/min"``.
            timeout: Per-read timeout in seconds.
        """

        auth = self._server_auth(auth, public, "resource")

        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            res_def = build_resource_def(
                func,
                uri=uri_template,
                name=name,
                description=description,
                mime_type=mime_type,
                is_template=True,
                tags=tags,
                auth=auth,
                roles=roles,
                guards=guards,
                public=public,
                guard=guard,
                rate_limit=rate_limit,
                timeout=timeout,
            )
            self._resource_registry.register(res_def)
            return func

        return decorator

    def prompt(
        self,
        name: str | None = None,
        *,
        description: str | None = None,
        tags: list[str] | None = None,
        auth: bool = False,
        roles: list[str] | None = None,
        guards: list[Any] | None = None,
        public: bool = False,
        guard: Any | None = None,
        rate_limit: str | None = None,
        timeout: float | None = None,
    ) -> Callable[..., Any]:
        """Register a function as an MCP prompt.

        The handler may return a ``str`` (one user message), a
        ``PromptMessage``, a list mixing those (or ``{"role", "content"}``
        dicts), or a full ``GetPromptResult``.  MCP sends arguments as
        strings; they are coerced to the handler's type hints.  Requests run
        through the server's middleware chain, like tool calls.

        Args:
            name: Prompt name (defaults to function name).
            description: Description (defaults to docstring).
            tags: Optional tags for categorisation.
            auth: Require authentication to get this prompt.
            roles: Required roles shorthand (implies ``auth=True``).
            guards: Access control guards, checked before the handler.
            rate_limit: Rate limit string, e.g. ``"100/min"``.
            timeout: Per-request timeout in seconds.
        """

        auth = self._server_auth(auth, public, "prompt")

        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            prompt_def = build_prompt_def(
                func,
                name=name,
                description=description,
                tags=tags,
                auth=auth,
                roles=roles,
                guards=guards,
                public=public,
                guard=guard,
                rate_limit=rate_limit,
                timeout=timeout,
            )
            self._prompt_registry.register(prompt_def)
            return func

        return decorator

    # ------------------------------------------------------------------
    # Tool transforms
    # ------------------------------------------------------------------

    def add_transform(self, transform: Any) -> None:
        """Add a transform to the tool list clients discover.

        Transforms (``NamespaceTransform``, ``VisibilityTransform``,
        ``TagFilterTransform`` or your own ``ToolTransform``) run in the
        order they were added on every ``tools/list`` and on the
        ``docs://manifest`` resource, after ``hide_unauthorized_tools``
        filtering.  Each receives the listing request's context,
        authenticated with the server's ``AuthMiddleware`` when there is
        one.

        They change discovery only: a hidden tool can still be called by
        its name (use guards to refuse calls), and a renamed tool is called
        by its listed name through the transform's ``resolve_name()``.
        """
        if not callable(getattr(transform, "apply", None)):
            raise TypeError(
                f"{type(transform).__name__} is not a tool transform: it has no apply() method"
            )
        self._transforms.append(transform)
        self._on_registry_change("tools")

    async def _listed_tools(self, meta: dict[str, Any]) -> list[Any]:
        """The tool definitions ``tools/list`` shows the caller with headers *meta*."""
        tdefs = await self._listable(self._tool_registry.list_all(), meta, "tool")
        if self._transforms:
            from ._transforms import apply_transforms

            tdefs = await apply_transforms(
                self._transforms,
                tdefs,
                server_name=self.name,
                middlewares=self._middlewares,
                meta=meta,
            )
        return tdefs

    def _resolve_tool(self, name: str) -> Any:
        """The registered ``ToolDef`` a call to *name* runs (a listed name of a renamed tool too)."""
        if self._transforms:
            from ._transforms import resolve_transformed_name

            resolved = resolve_transformed_name(self._transforms, name)
            if resolved != name:
                tdef = self._tool_registry.get(resolved)
                if tdef is not None:
                    return tdef
        return self._tool_registry.get(name)

    # ------------------------------------------------------------------
    # Middleware
    # ------------------------------------------------------------------

    def _install_auth(self, auth: Any) -> None:
        """Set up ``MCPServer(auth=...)``: authenticate first, protect by default."""
        from ._auth import AuthMiddleware

        if isinstance(auth, AuthMiddleware):
            middleware = auth
        elif isinstance(auth, (bool, type)) or not callable(getattr(auth, "authenticate", None)):
            raise TypeError(
                "MCPServer(auth=...) takes an auth provider such as JWTAuth(...), "
                f"JwksAuth(...) or APIKeyAuth(...), or an AuthMiddleware, not {type(auth).__name__}"
            )
        else:
            middleware = AuthMiddleware(auth)
        self._claim_auth_middleware(middleware)
        # Fail closed in the middleware too: it authenticates every request
        # whose definition is not public, whatever its auth flag says.
        middleware._protect_all = True
        self._middlewares.insert(0, middleware)
        self._auth_middleware = middleware
        self._auth_provider = middleware._provider
        self._auth_default = True

    async def _verify_before_not_found(self, name: str, meta: Any) -> None:
        """Authenticate the caller before an unknown name is reported.

        On a server created with ``auth=``, a caller that has not been
        verified gets the same ``AUTHENTICATION_ERROR`` for a name that
        does not exist as for a protected one, so it cannot probe which
        tools, resources or prompts the server has.

        Raises:
            AuthenticationError: The caller presented no valid credential.
        """
        if not self._auth_default or self._auth_middleware is None:
            return
        ctx = RequestContext(server_name=self.name, tool_name=name, meta=dict(meta or {}))
        await self._auth_middleware.authenticate(ctx)

    def _claim_auth_middleware(self, middleware: Any) -> None:
        """An ``AuthMiddleware`` serves one server: its settings are per server."""
        owner = getattr(middleware, "_installed_on", None)
        if owner is not None and owner is not self:
            raise ValueError(
                "This AuthMiddleware is already installed on another server. Create a "
                "separate AuthMiddleware for each server (they can share one provider)."
            )
        middleware._installed_on = self

    def _server_auth(self, auth: bool, public: bool, kind: str) -> bool:
        """The ``auth`` flag a definition registered on this server gets."""
        if public:
            if self._require_auth:
                raise ValueError(
                    f"A {kind} cannot be public=True on a server with require_auth=True or "
                    f"require_tenant=True: every {kind} there needs a caller. Use "
                    "MCPServer(auth=...) without them to allow public ones."
                )
            if not self._auth_default:
                logger.warning(
                    "MCP server %r: public=True on a %s has no effect, because the server "
                    "was not created with MCPServer(auth=...). Without auth=, a %s is open "
                    "unless it says auth=True, roles= or has an identity guard.",
                    self.name,
                    kind,
                    kind,
                )
            return auth  # the builder refuses public=True with auth, roles or identity guards
        if auth is True and self._auth_default:
            warnings.warn(
                "auth=True is not needed on a server created with MCPServer(auth=...): "
                f"every {kind} there requires authentication"
                + ("." if self._require_auth else " unless it says public=True."),
                DeprecationWarning,
                stacklevel=3,
            )
        return auth or self._require_auth or self._auth_default

    def add_middleware(self, middleware: Any, *, before_auth: bool = False) -> None:
        """Add a middleware to the processing chain.

        The chain runs for tool calls, resource reads and prompt requests;
        ``ctx.request_type`` says which.

        Args:
            middleware: The middleware to add.
            before_auth: On a server created with ``auth=``, authentication
                runs before every other middleware, so they only see
                verified callers.  ``before_auth=True`` puts this
                middleware ahead of it, so it also sees requests that fail
                authentication: use it for audit logs, request logs and
                metrics that should record refused calls.  Such a
                middleware must only observe; it runs for anonymous
                requests, where ``ctx.client`` is not set.
        """
        if before_auth:
            self._add_before_auth(middleware)
            return
        # Auto-track auth provider for transport-level gating
        from ._auth import AuthMiddleware

        if isinstance(middleware, AuthMiddleware):
            if self._auth_default:
                raise ValueError(
                    "Authentication is configured twice: this server was created with "
                    "MCPServer(auth=...), which already installs an AuthMiddleware. "
                    "Pass a configured AuthMiddleware as auth= to customise it."
                )
            self._claim_auth_middleware(middleware)
            self._auth_provider = middleware._provider
        self._middlewares.append(middleware)

    def _add_before_auth(self, middleware: Any) -> None:
        from ._approval_gate import ApprovalGateMiddleware
        from ._auth import AuthMiddleware
        from ._cache import CacheMiddleware

        if not self._auth_default:
            raise ValueError(
                "before_auth=True needs a server created with MCPServer(auth=...). On other "
                "servers middleware runs in the order you add it: add this one before the "
                "AuthMiddleware."
            )
        if isinstance(middleware, (AuthMiddleware, CacheMiddleware)):
            raise ValueError(
                f"{type(middleware).__name__} cannot run before authentication: it could "
                "answer a caller that has not been verified."
            )
        if isinstance(middleware, ApprovalGateMiddleware):
            raise ValueError(
                "ApprovalGateMiddleware cannot run before authentication: a caller that "
                "has not been verified could queue approval requests."
            )
        self._middlewares.insert(self._middlewares.index(self._auth_middleware), middleware)

    @property
    def middleware(self) -> Callable[..., Any]:
        """Decorator to register a middleware function.

        Example::

            @server.middleware
            async def log_calls(ctx, call_next):
                result = await call_next(ctx)
                return result
        """

        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            self.add_middleware(func)
            return func

        return decorator

    # ------------------------------------------------------------------
    # Exception handlers
    # ------------------------------------------------------------------

    def exception_handler(
        self,
        exc_type: type[Exception],
    ) -> Callable[..., Any]:
        """Register a custom exception handler.

        The handler receives ``(ctx, exc)`` and should return an
        ``MCPError`` instance.

        Example::

            @server.exception_handler(DatabaseError)
            async def handle_db_error(ctx, exc):
                return ToolError("DB unavailable", code="DB_ERROR", retryable=True)
        """

        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            self._exception_handlers.register(exc_type, func)
            return func

        return decorator

    # ------------------------------------------------------------------
    # Router
    # ------------------------------------------------------------------

    def include_router(
        self,
        router: Any,
        *,
        prefix: str = "",
        tags: list[str] | None = None,
    ) -> None:
        """Merge a router's registrations into this server.

        Args:
            router: The ``MCPRouter`` to include.
            prefix: Additional prefix (combined with router's own prefix).
            tags: Additional tags (combined with router's own tags).
        """
        from ._router import _merge_router

        parts = [p for p in [prefix, router.config.prefix] if p]
        full_prefix = "_".join(parts)
        _merge_router(
            server=self,
            router=router,
            resolved_prefix=full_prefix,
            extra_tags=tags or [],
        )

    # ------------------------------------------------------------------
    # Promptise prompt bridge
    # ------------------------------------------------------------------

    def include_prompts(self, *sources: Any) -> None:
        """Register Promptise prompts as MCP prompt endpoints.

        Accepts any combination of:

        - :class:`~promptise.prompts.registry.PromptRegistry` — exposes
          the latest version of every registered prompt.
        - :class:`~promptise.prompts.core.Prompt` — exposes a single prompt.
        - :class:`~promptise.prompts.suite.PromptSuite` — exposes all
          prompts in the suite.

        Each prompt is converted to an MCP ``PromptDef`` with arguments
        extracted from the prompt's function signature.  Each argument is
        described by the YAML file's ``arguments``, an
        ``Annotated[..., Field(description=...)]`` hint, or else by the
        placeholder it fills, its type and its default.  The MCP handler
        converts the string-valued arguments to the parameters' types and
        calls ``render_async(**arguments)`` to produce fully rendered
        prompt text with context providers, strategy, perspective, and
        constraints applied.  Templates written as docstrings are dedented,
        so the code's indentation is not sent to the model.

        Args:
            *sources: Prompt registries, individual prompts, or suites.

        Example::

            from promptise.prompts.registry import registry
            server.include_prompts(registry)
        """
        from promptise.prompts.core import Prompt as PaCPrompt
        from promptise.prompts.registry import PromptRegistry as PaCRegistry
        from promptise.prompts.suite import PromptSuite

        for source in sources:
            if isinstance(source, PaCRegistry):
                for name in source.list():
                    p = source.get(name)
                    ver = source.latest_version(name)
                    pdef = _prompt_to_mcp_def(p, version=ver)
                    self._prompt_registry.register(pdef)
            elif isinstance(source, PromptSuite):
                for _name, p in source.prompts.items():
                    pdef = _prompt_to_mcp_def(p)
                    self._prompt_registry.register(pdef)
            elif isinstance(source, PaCPrompt):
                pdef = _prompt_to_mcp_def(source)
                self._prompt_registry.register(pdef)
            else:
                raise TypeError(
                    f"include_prompts() expects Prompt, PromptSuite, or "
                    f"PromptRegistry, got {type(source).__name__}"
                )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def on_startup(self, func: Callable[..., Any]) -> Callable[..., Any]:
        """Register a startup hook."""
        self._lifecycle.add_startup(func)
        return func

    def on_shutdown(self, func: Callable[..., Any]) -> Callable[..., Any]:
        """Register a shutdown hook."""
        self._lifecycle.add_shutdown(func)
        return func

    # ------------------------------------------------------------------
    # Token endpoint (built-in auth for dev/testing)
    # ------------------------------------------------------------------

    def enable_token_endpoint(
        self,
        jwt_auth: Any,
        clients: dict[str, dict[str, Any]],
        *,
        path: str = "/auth/token",
        default_expires_in: int = 86400,
    ) -> None:
        """Enable a built-in token endpoint for development and testing.

        This adds an ``/auth/token`` HTTP endpoint that issues JWT
        tokens using the OAuth2 client_credentials flow.  Clients send
        ``{"client_id": "...", "client_secret": "..."}`` and receive
        a signed JWT back.

        **For production**, use a proper Identity Provider (Auth0,
        Keycloak, Okta, etc.) instead.

        Args:
            jwt_auth: The ``JWTAuth`` instance used to sign tokens
                (same one passed to ``AuthMiddleware``).
            clients: Mapping of ``client_id`` → config dict.  Each
                config must include ``"secret"`` and may include
                ``"roles"`` (list), ``"expires_in"`` (int, seconds),
                and ``"claims"`` (dict of extra JWT claims).
            path: HTTP path for the endpoint (default ``/auth/token``).
            default_expires_in: Default token lifetime in seconds.

        Example::

            jwt_auth = JWTAuth(secret="my-secret")
            server.add_middleware(AuthMiddleware(jwt_auth))

            server.enable_token_endpoint(
                jwt_auth=jwt_auth,
                clients={
                    "agent-admin":  {"secret": "s3cret",  "roles": ["admin"]},
                    "agent-viewer": {"secret": "v1ewer",  "roles": ["viewer"]},
                },
            )
        """
        from ._token_endpoint import TokenEndpointConfig

        self._token_endpoint = TokenEndpointConfig(
            jwt_auth=jwt_auth,
            clients=clients,
            path=path,
            default_expires_in=default_expires_in,
        )

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def run(
        self,
        transport: str = "stdio",
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        dashboard: bool = False,
        cors: Any = None,
        allowed_hosts: list[str] | None = None,
        allowed_origins: list[str] | None = None,
    ) -> None:
        """Start the server (blocking).

        Over HTTP/SSE the server also answers ``GET /health`` (liveness)
        and ``GET /health/ready`` (readiness from a registered
        :class:`HealthCheck`, ``503`` when a required check fails) for
        container and Kubernetes probes.

        Args:
            transport: ``"stdio"``, ``"http"``, or ``"sse"``.
            host: Bind host for HTTP/SSE transports.  Defaults to
                ``"127.0.0.1"`` (reachable from this machine only, with
                Host/Origin validation on).  Pass ``"0.0.0.0"`` to listen on
                every interface — in a container, for example — and name
                the public host in ``allowed_hosts``; without it a
                non-loopback bind does not validate ``Host`` and logs a
                warning at startup.  A non-loopback bind without
                ``AuthMiddleware`` also logs a warning: every tool is then
                callable by anyone who can reach the address.
            port: Bind port for HTTP/SSE transports.
            dashboard: Enable live terminal monitoring dashboard.
            cors: Optional ``CORSConfig`` for HTTP/SSE transports.
            allowed_hosts: ``Host`` header values the HTTP/SSE transports
                accept (``"api.example.com"`` or ``"api.example.com:*"``).
                A loopback bind validates ``Host`` and ``Origin`` against
                the loopback names by default (DNS rebinding protection)
                and this list adds to them — name the public host a
                reverse proxy forwards.  A non-loopback bind validates
                only when this is given, and then exactly these values.
            allowed_origins: ``Origin`` header values to accept, for
                browser clients served from another origin.  Requests
                without an ``Origin`` header always pass this check.
                Requires ``allowed_hosts`` on a non-loopback bind.
        """
        asyncio.run(
            self.run_async(
                transport=transport,
                host=host,
                port=port,
                dashboard=dashboard,
                cors=cors,
                allowed_hosts=allowed_hosts,
                allowed_origins=allowed_origins,
            )
        )

    async def run_async(
        self,
        transport: str = "stdio",
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        dashboard: bool = False,
        cors: Any = None,
        allowed_hosts: list[str] | None = None,
        allowed_origins: list[str] | None = None,
    ) -> None:
        """Start the server (async).

        Args:
            transport: ``"stdio"``, ``"http"``, or ``"sse"``.
            host: Bind host for HTTP/SSE transports.
            port: Bind port for HTTP/SSE transports.
            dashboard: Enable live terminal monitoring dashboard.
            cors: Optional ``CORSConfig`` for HTTP/SSE transports.
            allowed_hosts: ``Host`` header values the HTTP/SSE transports
                accept; see :meth:`run`.
            allowed_origins: ``Origin`` header values to accept; see
                :meth:`run`.

        Raises:
            ValueError: ``allowed_origins`` without ``allowed_hosts`` on a
                non-loopback bind, or an empty ``allowed_hosts`` list.
        """
        transport_type = TransportType(transport)
        if transport_type == TransportType.STDIO and self._auth_default:
            logger.warning(
                "MCP server %r was created with auth= and is starting on stdio, which carries "
                "no credentials: every tool, resource and prompt that is not public=True "
                "will be refused. Run it with transport='http'.",
                self.name,
            )

        # ---- Host/Origin validation policy (decided before anything binds) ----
        security_settings = None
        if transport_type != TransportType.STDIO:
            from ._transport import build_transport_security

            security_settings = build_transport_security(
                host, allowed_hosts=allowed_hosts, allowed_origins=allowed_origins
            )

        # ---- Dashboard setup (before build to include in compiled chains) ----
        dashboard_state = None
        _dashboard_obj = None

        if dashboard:
            from ._dashboard import Dashboard, DashboardMiddleware, DashboardState

            dashboard_state = DashboardState(
                server_name=self.name,
                version=self.version,
                transport=transport,
                host=host,
                port=port,
            )
            # Insert as outermost middleware (guard against double-insert)
            if not any(isinstance(m, DashboardMiddleware) for m in self._middlewares):
                self._middlewares.insert(0, DashboardMiddleware(dashboard_state))

        # ---- Build lowlevel server (compiles middleware chains) ----
        ll_server = self._build_lowlevel_server()
        init_options = ll_server.create_initialization_options()

        # ---- Populate dashboard with final registration data ----
        if dashboard_state is not None:
            for tdef in self._tool_registry.list_all():
                dashboard_state.tools.append(
                    {
                        "name": tdef.name,
                        "auth": tdef.auth,
                        "roles": list(tdef.roles),
                        "tags": list(tdef.tags),
                    }
                )
            dashboard_state.resource_count = len(list(self._resource_registry.list_all()))
            dashboard_state.prompt_count = len(list(self._prompt_registry.list_all()))
            dashboard_state.middleware_count = len(self._middlewares)
            _dashboard_obj = Dashboard(dashboard_state)

        # ---- Print banner (dashboard off, and never on stdio) ----
        # stdio uses stdout for the JSON-RPC protocol stream — any banner
        # there corrupts it, so the banner is HTTP/SSE-only.
        if not dashboard and transport != "stdio":
            self._print_banner(transport=transport, host=host, port=port)

        # ---- Warn about an unauthenticated server reachable from the network ----
        if transport_type != TransportType.STDIO:
            self._warn_unauthenticated_bind(host, port)
            self._warn_ungated_auth_provider()

        # ---- Auth gate for transport-level rejection ----
        auth_gate = self._transport_auth_gate()

        # ---- Start ----
        try:
            if _dashboard_obj:
                _dashboard_obj.start()

            await run_transport(
                transport_type,
                ll_server,
                init_options,
                self._lifecycle,
                host=host,
                port=port,
                shutdown_timeout=self._shutdown_timeout,
                dashboard=dashboard_state is not None,
                auth_gate=auth_gate,
                token_endpoint=self._token_endpoint,
                cors=cors,
                security_settings=security_settings,
                health=self._health_check,
            )
        finally:
            if _dashboard_obj:
                _dashboard_obj.stop()

    def asgi_app(
        self,
        transport: str = "http",
        *,
        allowed_hosts: list[str] | None = None,
        allowed_origins: list[str] | None = None,
        cors: Any = None,
        stateless: bool = False,
    ) -> Any:
        """Return the server as an ASGI application, for uvicorn, gunicorn or hypercorn.

        Serves the same routes as :meth:`run` (``/mcp`` — or ``/sse`` and
        ``/messages/`` — plus ``/health`` and ``/health/ready``) with the
        same auth gate, token endpoint and CORS.  The app's lifespan runs
        the server's startup and shutdown hooks and the MCP session
        manager, so the ASGI server must run lifespan events (uvicorn's
        default ``--lifespan auto`` does).

        Example::

            # app.py
            app = server.asgi_app(allowed_hosts=["mcp.example.com"])

            # uvicorn app:app --host 0.0.0.0 --port 8080
            # gunicorn app:app -k uvicorn.workers.UvicornWorker -w 4

        The bind address belongs to the ASGI server, so ``Host``
        validation cannot follow it: the app always accepts the loopback
        names, plus every value in ``allowed_hosts``.  Name the public host
        your clients or proxy send, or every request through it is refused
        with ``421``.

        **Several workers or replicas.** Each process keeps its own MCP
        sessions.  A request whose ``mcp-session-id`` belongs to another
        process is answered ``404``; Promptise clients then open a new
        session, so routing that is not sticky turns into a new session on
        almost every call.  Route each ``mcp-session-id`` to one process
        (sticky sessions), or pass ``stateless=True``.

        Args:
            transport: ``"http"`` (Streamable HTTP) or ``"sse"``.
            allowed_hosts: ``Host`` header values to accept in addition to
                the loopback names, e.g. ``["mcp.example.com"]``.
            allowed_origins: ``Origin`` header values to accept for browser
                clients, in addition to the loopback origins.
            cors: Optional ``CORSConfig``.
            stateless: Streamable HTTP only.  Serve each request without a
                session, so any worker or replica can answer it.  Stateless
                servers cannot send requests back to the client: MCP
                elicitation and sampling (including elicitation approval
                gates) are unavailable to handshake clients, and a tool
                that takes a ``SessionState`` answers with a
                ``SESSION_REQUIRED`` error.

        Raises:
            ValueError: An unknown or stdio *transport*, ``stateless`` with
                SSE, or an empty ``allowed_hosts`` list.
        """
        from ._transport import build_http_app, build_sse_app, build_transport_security

        transport_type = TransportType(transport)
        if transport_type == TransportType.STDIO:
            raise ValueError("asgi_app() serves HTTP; use run(transport='stdio') for stdio")
        if stateless and transport_type != TransportType.HTTP:
            raise ValueError("stateless=True applies to the Streamable HTTP transport only")

        # The ASGI server owns the bind, so validate as a loopback bind does:
        # loopback names always, plus the hosts the operator names.
        security_settings = build_transport_security(
            "127.0.0.1", allowed_hosts=allowed_hosts, allowed_origins=allowed_origins
        )
        ll_server = self._build_lowlevel_server()
        self._warn_ungated_auth_provider()
        common: dict[str, Any] = {
            "shutdown_timeout": self._shutdown_timeout,
            "auth_gate": self._transport_auth_gate(),
            "token_endpoint": self._token_endpoint,
            "cors": cors,
            "security_settings": security_settings,
            "health": self._health_check,
        }
        if transport_type == TransportType.HTTP:
            # Read by call_tool: per-session state has no session to live in.
            cast(Any, ll_server).stateless = stateless
            return build_http_app(ll_server, self._lifecycle, stateless=stateless, **common)
        return build_sse_app(
            ll_server, ll_server.create_initialization_options(), self._lifecycle, **common
        )

    def _has_auth_middleware(self) -> bool:
        """True when an ``AuthMiddleware`` is on the server or on any router's tools."""
        from ._auth import AuthMiddleware

        if any(isinstance(m, AuthMiddleware) for m in self._middlewares):
            return True
        return any(
            isinstance(m, AuthMiddleware)
            for tdef in self._tool_registry.list_all()
            for m in tdef.router_middleware
        )

    def _warn_unauthenticated_bind(self, host: str, port: int) -> None:
        """Log a warning when a non-loopback HTTP/SSE bind has no ``AuthMiddleware``.

        Such a server answers every client that can reach the address:
        anyone on the network can list and call its tools.
        """
        from ._transport import is_loopback_host

        if is_loopback_host(host) or self._has_auth_middleware():
            return
        logger.warning(
            "MCP server %r is bound to %s:%d, which is reachable from other machines, and "
            "has no authentication: anyone who can reach that address can list and call "
            "every tool. Create it with MCPServer(auth=...) (JWTAuth, APIKeyAuth, ...), front the server "
            "with an authenticating gateway, or bind host='127.0.0.1' (the default).",
            self.name,
            host,
            port,
        )

    def _warn_ungated_auth_provider(self) -> None:
        """Log a warning when ``require_auth`` cannot arm the HTTP auth gate.

        The gate verifies a credential with the provider's ``averify_token``
        or ``verify_token``.  A custom provider with only ``authenticate()``
        still refuses every call in ``AuthMiddleware``, before the tool runs,
        but the transport accepts any connection, and a bad credential gets
        an ``AUTHENTICATION_ERROR`` result instead of ``401``.
        """
        provider = self._auth_provider
        if not self._gate_all_requests() or provider is None or self._transport_auth_gate():
            return
        logger.warning(
            "MCP server %r requires authentication, but its auth provider %s has no "
            "averify_token() or verify_token(), so the HTTP auth gate is off: any client "
            "can connect, and each call is refused by AuthMiddleware instead of with 401. "
            "Add 'async def averify_token(self, credential: str) -> bool' to the provider "
            "to refuse a bad credential at the transport.",
            self.name,
            type(provider).__name__,
        )

    def _gate_all_requests(self) -> bool:
        """Whether the HTTP transport refuses every request without a valid credential.

        Always with ``require_auth``.  With ``MCPServer(auth=...)``, only
        while nothing is ``public=True``: a public tool has to be reachable
        without a credential, so the server then authenticates per request.
        """
        if self._require_auth:
            return True
        return self._auth_default and not any(
            getattr(d, "public", False) for d in self._all_definitions()
        )

    def _transport_auth_gate(self) -> Callable[[str], Any] | None:
        """Verifier for the HTTP auth gate.

        Installed with ``require_auth`` and on every server created with
        ``auth=``.  While nothing is public it refuses a request without a
        valid credential; with a public definition it lets every request
        through and only binds sessions to the credential that opened them.

        Prefers the provider's async ``averify_token`` (it can consult an
        async key store or revocation hook), else its ``verify_token``.
        """
        if (self._gate_all_requests() or self._auth_default) and self._auth_provider is not None:
            verify = getattr(self._auth_provider, "averify_token", None) or getattr(
                self._auth_provider, "verify_token", None
            )
            if callable(verify):
                # The gate reads an API key from APIKeyAuth(header=...).
                from ._transport import AuthGateVerifier

                header = getattr(self._auth_provider, "header", None)
                key_header = header if isinstance(header, str) and header else "x-api-key"
                return AuthGateVerifier(
                    cast("Callable[[str], Any]", verify),
                    api_key_header=key_header,
                    # Asked per request, so a public definition registered on a
                    # running server is reachable at once.
                    required=self._gate_all_requests,
                )
        return None

    # ------------------------------------------------------------------
    # Internal: build the mcp.server.lowlevel.Server
    # ------------------------------------------------------------------

    def _warn_unwired_auth(self) -> None:
        """Log a warning when definitions need a caller but nothing authenticates.

        Such a tool refuses every call, also one with valid credentials.
        """
        from ._auth import AuthMiddleware

        if any(isinstance(m, AuthMiddleware) for m in self._middlewares):
            return
        unwired = [
            str(getattr(d, "name", None) or getattr(d, "uri", ""))
            for d in self._all_definitions()
            if d.auth and not any(isinstance(m, AuthMiddleware) for m in d.router_middleware)
        ]
        if unwired:
            logger.warning(
                "MCP server %r: %d tool(s), resource(s) or prompt(s) require authentication "
                "(%s%s) but the server has no auth provider, so every call to them is "
                "refused. Create the server with MCPServer(auth=JWTAuth(...)) or another "
                "provider.",
                self.name,
                len(unwired),
                ", ".join(unwired[:5]),
                ", ..." if len(unwired) > 5 else "",
            )

    def _build_lowlevel_server(self) -> LowLevelServer:
        """Wire our registries into an ``mcp.server.lowlevel.Server``."""
        # Register manifest (captures final state of all registrations)
        if self._auto_manifest:
            from ._manifest import register_manifest

            try:
                register_manifest(self)
            except ValueError:
                pass  # Already registered (e.g. run_async called twice)

        # Registered at build time, after the user's hooks, so it runs
        # first on shutdown: background tasks finish before resources close.
        if not self._background_drain_registered:
            self._lifecycle.add_shutdown(self._drain_background_tasks)
            self._background_drain_registered = True

        self._built = True
        ll = _LowLevelServer(self.name, version=self.version, instructions=self.instructions)
        self._install_request_state_boundary(ll)
        self._register_tool_handlers(ll)
        _sdk.skip_tool_cache(ll)
        self._register_resource_handlers(ll)
        self._register_prompt_handlers(ll)
        self._warn_unwired_auth()
        self._warn_unowned_queue_jobs()
        return ll

    def _install_request_state_boundary(self, ll: Any) -> None:
        """Seal and verify the ``request_state`` of 2026-07-28 input rounds (mcp 2.x).

        The SDK's ``RequestStateBoundary`` encrypts the state an
        ``InputRequiredResult`` carries and checks it when the client sends
        it back (expiry, tool, arguments, audience), so a client can only
        return state this server minted for that very call.
        """
        from .._compat import MCP_V2

        if not MCP_V2:
            return
        from mcp.server.request_state import RequestStateBoundary, RequestStateSecurity

        if self._request_state_security is None:
            # One key per server object, so rebuilding the app keeps it.
            self._request_state_security = RequestStateSecurity.ephemeral()
        ll.middleware.append(
            RequestStateBoundary(self._request_state_security, default_audience=self.name)
        )

    def _print_banner(self, *, transport: str, host: str, port: int) -> None:
        """Print the startup banner to stdout."""
        from ._banner import print_banner

        all_tools = list(self._tool_registry.list_all())
        auth_count = sum(1 for t in all_tools if t.auth)

        print_banner(
            server_name=self.name,
            version=self.version,
            transport=transport,
            host=host,
            port=port,
            tool_count=len(all_tools),
            auth_tool_count=auth_count,
            resource_count=len(list(self._resource_registry.list_all())),
            prompt_count=len(list(self._prompt_registry.list_all())),
            middleware_count=len(self._middlewares),
        )

    def _warn_unowned_queue_jobs(self) -> None:
        """Log a warning when a job queue cannot tell its callers apart.

        Jobs are owned by the authenticated caller.  On a server that
        authenticates with ``add_middleware(AuthMiddleware(...))``, the queue
        tools are only authenticated with ``MCPQueue(server, auth=True)``;
        without it every caller sees and cancels every job.
        """
        from ._auth import AuthMiddleware

        if self._auth_default or self._queue_warned:
            return
        if not any(isinstance(m, AuthMiddleware) for m in self._middlewares):
            return
        open_tools = sorted(
            t.name
            for t in self._tool_registry.list_all()
            if "queue" in (t.tags or []) and not t.auth
        )
        if open_tools:
            self._queue_warned = True
            logger.warning(
                "MCPServer '%s': the job queue tools %s are not authenticated, so jobs "
                "have no owner and every caller can list, read and cancel every job. "
                "Pass MCPQueue(server, auth=True), or create the server with "
                "MCPServer(auth=...).",
                self.name,
                open_tools,
            )

    def _warn_shared_rate_limit_buckets(self) -> None:
        """Warn (once per message) when per-client rate limits share one bucket.

        See :func:`~promptise.mcp.server._rate_limit.shared_bucket_warnings`.
        """
        from ._rate_limit import shared_bucket_warnings

        for message in shared_bucket_warnings(self._tool_registry.list_all(), self._middlewares):
            if message not in self._rate_limit_warned:
                self._rate_limit_warned.add(message)
                logger.warning("MCPServer '%s': %s", self.name, message)

    def _all_definitions(self) -> list[Any]:
        """Every registered tool, resource, resource template and prompt."""
        return [
            *self._tool_registry.list_all(),
            *self._resource_registry.list_all(),
            *self._resource_registry.list_templates(),
            *self._prompt_registry.list_all(),
        ]

    def _apply_require_tenant(self) -> None:
        """Enforce ``require_auth`` / ``require_tenant`` on every registration.

        ``require_auth`` forces ``auth=True``; ``require_tenant`` also
        appends a ``RequireTenant`` guard to each tool, resource and prompt
        that lacks one.  Covers every registration path (decorator, routers,
        mounts, OpenAPI import, ``include_prompts``, the manifest).
        Idempotent — called at build time, on registrations made while
        serving, and by ``TestClient``, so all execution paths enforce the
        invariant.  Guards fail closed: an unauthenticated call or a token
        without the tenant claim is denied.
        """
        if not self._require_auth and not self._auth_default:
            return
        from ._guards import RequireTenant, needs_identity

        for definition in self._all_definitions():
            if getattr(definition, "public", False):
                # Public is honoured only where it is unambiguous; anything
                # else (require_auth, an auth flag, an identity guard that a
                # router or mount added) is treated as protected.
                if (
                    not self._require_auth
                    and not definition.auth
                    and not needs_identity(definition.guards)
                ):
                    continue
                label = str(getattr(definition, "name", None) or getattr(definition, "uri", ""))
                if label not in self._public_warned:
                    self._public_warned.add(label)
                    logger.warning(
                        "MCPServer '%s': '%s' is registered public=True but %s, so it "
                        "requires authentication.",
                        self.name,
                        label,
                        "the server has require_auth"
                        if self._require_auth
                        else "it also requires a caller identity",
                    )
                object.__setattr__(definition, "public", False)
            # The definitions are frozen dataclasses; the registry holds the
            # same instance everywhere, so mutate in place via the escape hatch.
            object.__setattr__(definition, "auth", True)
            if self._require_tenant and not any(
                isinstance(g, RequireTenant) for g in definition.guards
            ):
                definition.guards.append(RequireTenant())

    # ------------------------------------------------------------------
    # list_changed notifications
    # ------------------------------------------------------------------

    async def notify_tools_changed(self) -> int:
        """Send ``notifications/tools/list_changed`` to every connected client.

        Registering a tool while the server is serving sends this
        automatically; call it yourself after changing what ``list_tools``
        returns some other way.

        Returns:
            How many sessions the notification reached.
        """
        return await self._broadcast("send_tool_list_changed")

    async def notify_resources_changed(self) -> int:
        """Send ``notifications/resources/list_changed`` to every connected client.

        Sent automatically when a resource or resource template is
        registered while the server is serving.

        Returns:
            How many sessions the notification reached.
        """
        return await self._broadcast("send_resource_list_changed")

    async def notify_prompts_changed(self) -> int:
        """Send ``notifications/prompts/list_changed`` to every connected client.

        Sent automatically when a prompt is registered while the server is
        serving.

        Returns:
            How many sessions the notification reached.
        """
        return await self._broadcast("send_prompt_list_changed")

    async def _broadcast(self, method: str) -> int:
        sent = 0
        for session in list(self._sessions):
            try:
                await getattr(session, method)()
                sent += 1
            except Exception:
                # Closed or stateless session — it will not come back.
                self._sessions.discard(session)
                logger.debug("Dropping MCP session after failed %s", method, exc_info=True)
        return sent

    def _note_session(self, ll: LowLevelServer) -> Any:
        """Remember the MCP session of the current request; return it (or None)."""
        try:
            session = _sdk.request_context(ll).session
        except LookupError:
            return None
        self._sessions.add(_sdk.connection_of(session))
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
        return session

    def _on_registry_change(self, kind: str) -> None:
        """Schedule a ``list_changed`` notification for a registration made while serving."""
        loop = self._loop
        if loop is None or loop.is_closed():
            # Not serving yet, but the app may already be built (asgi_app()):
            # the server-wide auth and tenant rules still reach this one.
            if getattr(self, "_built", False):
                self._apply_require_tenant()
            return  # clients will list after they connect
        # Re-apply server-wide auth/tenant invariants to the new registration.
        self._apply_require_tenant()
        if kind in self._pending_notifications:
            return  # coalesce a burst of registrations into one notification
        self._pending_notifications.add(kind)

        async def _send() -> None:
            self._pending_notifications.discard(kind)
            await {
                "tools": self.notify_tools_changed,
                "resources": self.notify_resources_changed,
                "prompts": self.notify_prompts_changed,
            }[kind]()

        def _schedule() -> None:
            task = loop.create_task(_send())
            self._notification_tasks.add(task)
            task.add_done_callback(self._notification_tasks.discard)

        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            _schedule()
        else:
            loop.call_soon_threadsafe(_schedule)

    def _register_tool_handlers(self, ll: LowLevelServer) -> None:
        tool_reg = self._tool_registry
        input_models = self._input_models
        server_name = self.name
        middlewares = self._middlewares
        exception_handlers = self._exception_handlers
        session_manager = self._session_manager

        # Tenant invariant: apply before chains are compiled
        self._apply_require_tenant()

        # Auto-insert per-tool concurrency limiter if any tool has
        # max_concurrent set (guard against double-insert), outside any
        # circuit breaker so capacity refusals never trip it
        has_per_tool_limits = any(getattr(t, "max_concurrent", None) for t in tool_reg.list_all())
        if has_per_tool_limits:
            from ._concurrency import PerToolConcurrencyLimiter, insert_per_tool_limiter

            insert_per_tool_limiter(middlewares, PerToolConcurrencyLimiter())

        # Auto-insert declared rate-limit enforcement if any tool has
        # rate_limit set (guard against double-insert). This makes
        # @server.tool(rate_limit="100/min") enforced with no manual wiring.
        has_declared_rate_limits = any(
            getattr(d, "rate_limit", None) for d in self._all_definitions()
        )
        if has_declared_rate_limits:
            from ._rate_limit import DeclaredRateLimitMiddleware

            if not any(isinstance(m, DeclaredRateLimitMiddleware) for m in middlewares):
                middlewares.append(DeclaredRateLimitMiddleware())

        self._warn_shared_rate_limit_buckets()

        # Approval invariant: a declared requires_approval MUST be gated.
        # Unlike rate limits, a gate cannot be auto-inserted (someone has to
        # decide WHO approves), so an ungated declaration is a configuration
        # error — refuse to build rather than silently not enforcing it.
        from ._approval_gate import ApprovalGateMiddleware

        server_has_gate = any(isinstance(m, ApprovalGateMiddleware) for m in middlewares)
        # A gated tool is covered when a gate sits in the server chain OR in
        # that tool's own router_middleware (router-level gate) — both are
        # compiled into the per-tool chain below, so either enforces.
        ungated_tools = [
            t.name
            for t in tool_reg.list_all()
            if getattr(t, "requires_approval", False)
            and not server_has_gate
            and not any(
                isinstance(m, ApprovalGateMiddleware) for m in getattr(t, "router_middleware", [])
            )
        ]
        if ungated_tools:
            raise RuntimeError(
                f"Tools {ungated_tools} declare requires_approval=True but no "
                "ApprovalGateMiddleware is installed (neither server- nor "
                "router-level). Add one, e.g.: server.add_middleware("
                "ApprovalGateMiddleware(handler=PendingApprover(server))). "
                "Refusing to start a server whose declared approval gates "
                "would not be enforced."
            )

        from ._auth import chain_with_router_auth

        # Pre-compile middleware chains per tool at build time so we
        # don't re-build closure chains on every request.
        _compiled_chains: dict[str, Any] = {}
        for _tdef in tool_reg.list_all():
            _compiled_chains[_tdef.name] = compile_middleware_chain(
                chain_with_router_auth(middlewares, _tdef.router_middleware or [])
            )

        def late_chain(tdef: Any) -> list[Any]:
            """The middleware for a tool registered after build."""
            if getattr(tdef, "max_concurrent", None):
                from ._concurrency import PerToolConcurrencyLimiter, insert_per_tool_limiter

                insert_per_tool_limiter(middlewares, PerToolConcurrencyLimiter())
            if getattr(tdef, "rate_limit", None):
                from ._rate_limit import DeclaredRateLimitMiddleware

                if not any(isinstance(m, DeclaredRateLimitMiddleware) for m in middlewares):
                    middlewares.append(DeclaredRateLimitMiddleware())
            return chain_with_router_auth(middlewares, tdef.router_middleware or [])

        note_session = self._note_session
        listed_tools = self._listed_tools
        resolve_tool = self._resolve_tool

        @_sdk.handler(ll, "list_tools")
        async def list_tools() -> list[Tool]:
            note_session(ll)
            tdefs = await listed_tools(_request_headers(ll))
            tools: list[Tool] = []
            for tdef in tdefs:
                # Build MCP ToolAnnotations from our ToolAnnotations
                mcp_annotations = None
                if tdef.annotations is not None:
                    mcp_annotations = MCPToolAnnotations(  # type: ignore[call-arg]
                        title=tdef.annotations.title,
                        readOnlyHint=tdef.annotations.read_only_hint,
                        destructiveHint=tdef.annotations.destructive_hint,
                        idempotentHint=tdef.annotations.idempotent_hint,
                        openWorldHint=tdef.annotations.open_world_hint,
                    )
                tools.append(
                    Tool(  # type: ignore[call-arg]
                        name=tdef.name,
                        description=tdef.description,
                        inputSchema=tdef.input_schema,
                        annotations=mcp_annotations,
                    )
                )
            return tools

        @_sdk.handler(ll, "call_tool", **_sdk.CALL_TOOL_OPTIONS)
        async def call_tool(name: str, arguments: dict[str, Any] | None) -> Any:
            note_session(ll)
            tdef = resolve_tool(name)
            if tdef is None:
                from ._context import bind_transport_request as _bind

                try:
                    _unknown_request = getattr(_sdk.request_context(ll), "request", None)
                except LookupError:
                    _unknown_request = None
                try:
                    await self._verify_before_not_found(name, _bind(_unknown_request)[0])
                except MCPError as exc:
                    raise _ToolErrorResult(exc.to_text()) from None
                except Exception:  # noqa: BLE001 - a provider's own error text stays inside
                    logger.exception("Auth provider failed while checking an unknown tool")
                    raise _ToolErrorResult(
                        json.dumps(
                            {
                                "error": {
                                    "code": "INTERNAL_ERROR",
                                    "message": "An internal error occurred.",
                                }
                            }
                        )
                    ) from None
                raise _ToolErrorResult(
                    json.dumps(
                        {
                            "error": {
                                "code": "TOOL_NOT_FOUND",
                                "message": f"Unknown tool: {name}",
                            }
                        }
                    )
                )
            # A listed name of a tool renamed by a transform runs as the
            # registered tool: its validation model, chain and audit name.
            name = tdef.name

            arguments = arguments or {}

            # Set up request context with tool_def for middleware access.
            # Populate meta from the HTTP request that carries THIS message
            # (the SDK attaches it to every Streamable HTTP / SSE POST), so
            # that credentials, tenant, roles and X-Request-ID are resolved
            # per request — never from the request that opened the session.
            # The transport contextvars remain the fallback for stdio and
            # for direct handler invocation.
            from ._context import bind_transport_request

            try:
                mcp_request = getattr(_sdk.request_context(ll), "request", None)
            except LookupError:
                mcp_request = None
            http_headers, _ = bind_transport_request(mcp_request)

            # Request tracing: honour incoming X-Request-ID header,
            # otherwise generate a random one.
            request_id = http_headers.get("x-request-id", "") or secrets.token_hex(6)

            ctx = RequestContext(
                server_name=server_name,
                tool_name=name,
                request_id=request_id,
                meta=dict(http_headers),
            )
            ctx.state["tool_def"] = tdef
            # Expose the MCP session to middleware (e.g. the approval gate's
            # elicitation approver). None when unavailable — consumers must
            # fail closed.
            try:
                ctx.state["_mcp_session"] = _sdk.request_context(ll).session
            except Exception:
                ctx.state["_mcp_session"] = None
            set_context(ctx)

            # 2026-07-28: no session and no server-to-client requests.  An
            # Elicitor's question ends the call with an InputRequiredResult
            # and the client calls again with the answer (see _elicitation).
            from ._elicitation import InputRequired, InputRound, current_round

            modern = _sdk.modern_call(ll)
            round_token = current_round.set(
                InputRound(modern.input_responses, modern.request_state, modern.client_capabilities)
                if modern is not None
                else None
            )

            di_resolver = DependencyResolver()
            try:
                # Validate input. A rejected call is not answered here: it
                # runs through the middleware chain like any other (auth,
                # rate limiting, audit), with a handler that raises the
                # bounded VALIDATION_ERROR. The SDK's own jsonschema check
                # is off (see _register_tool_handlers), so this is the only
                # input validation on every transport.
                handler = tdef.handler
                model = input_models.get(name)
                if model is not None:
                    try:
                        arguments = validate_arguments(model, arguments)
                    except ValidationError as invalid:
                        handler = defer_validation_error(ctx, invalid, arguments)
                        arguments = {}

                # Snapshot the validated user arguments for middleware that
                # needs them (approval gate) — before DI injects framework
                # objects (Elicitor, SessionState, ...) into the dict.
                ctx.state["_tool_arguments"] = dict(arguments)

                # Resolve Promptise's own request objects now; the user's
                # dependencies run inside the chain, after authentication
                # (defer_dependencies below).
                arguments = await di_resolver.resolve(handler, arguments, framework_only=True)

                # Inject RequestContext into a ``ctx: RequestContext`` param, so
                # the documented parameter pattern works on the live transports
                # exactly as it does under TestClient (previously only the test
                # client injected it — a test/prod divergence).
                from ._context import inject_context

                arguments = inject_context(handler, arguments, ctx)

                # Detect injectable types in resolved args and bind them
                session_refusal: Exception | None = None
                from ._background import BackgroundTasks as _BG
                from ._cancellation import CancellationToken
                from ._elicitation import Elicitor
                from ._logging import ServerLogger
                from ._progress import ProgressReporter
                from ._sampling import Sampler
                from ._session_state import SessionState

                for _val in arguments.values():
                    if isinstance(_val, _BG):
                        ctx.state["_background_tasks"] = _val
                    elif isinstance(_val, (ProgressReporter, ServerLogger)):
                        # Bind to MCP session for progress/log notifications
                        _mcp_session = None
                        _progress_token = None
                        _mcp_request_id = None
                        try:
                            mcp_ctx = _sdk.request_context(ll)
                            _mcp_session = mcp_ctx.session
                            _mcp_request_id = getattr(mcp_ctx, "request_id", None)
                            if hasattr(mcp_ctx, "meta") and mcp_ctx.meta:
                                _progress_token = _sdk.progress_token(mcp_ctx.meta)
                        except Exception:
                            logger.debug(
                                "Error extracting MCP request context for progress/logger binding",
                                exc_info=True,
                            )
                        if isinstance(_val, ProgressReporter):
                            _val._bind(_mcp_session, _progress_token, _mcp_request_id)
                            ctx.state["_progress_reporter"] = _val
                        else:
                            _val._bind(_mcp_session, _mcp_request_id)
                            ctx.state["_server_logger"] = _val
                    elif isinstance(_val, CancellationToken):
                        ctx.state["_cancellation_token"] = _val
                    elif isinstance(_val, (Elicitor, Sampler)):
                        # Bind to MCP session for elicitation/sampling
                        _mcp_session = None
                        _mcp_request_id = None
                        try:
                            mcp_ctx = _sdk.request_context(ll)
                            _mcp_session = mcp_ctx.session
                            _mcp_request_id = getattr(mcp_ctx, "request_id", None)
                        except Exception:
                            logger.debug(
                                "Error extracting MCP request context for elicitor/sampler binding",
                                exc_info=True,
                            )
                        _val._bind(_mcp_session, _mcp_request_id)
                    elif isinstance(_val, SessionState):
                        # State lives as long as the client's connection.
                        # Requests without one (2026-07-28, a stateless
                        # server) would get a fresh state on every call and
                        # silently lose what the tool stored: refuse them.
                        from ._session_state import session_unavailable_error

                        if modern is not None or getattr(ll, "stateless", False):
                            session_refusal = session_unavailable_error(
                                name,
                                modern.protocol_version if modern is not None else None,
                            )
                            continue
                        connection = None
                        try:
                            mcp_ctx = _sdk.request_context(ll)
                            connection = _sdk.connection_of(mcp_ctx.session)
                        except Exception:
                            logger.debug("No MCP session for session state", exc_info=True)
                        # Without a connection (a handler called directly)
                        # the state lasts for this call only; keying it by
                        # request id would keep it forever.
                        managed = (
                            session_manager.for_connection(connection)
                            if connection is not None
                            else SessionState()
                        )
                        _val._data = managed._data
                        ctx.state["_session_state"] = _val

                if session_refusal is not None:
                    # Answered through the whole middleware chain (auth,
                    # rate limits, audit) like a rejected input, and an
                    # approval gate does not ask anyone about it.
                    from ._validation import PENDING_VALIDATION_ERROR

                    ctx.state[PENDING_VALIDATION_ERROR] = session_refusal
                    refusal = session_refusal

                    async def _refuse_without_session(**_: Any) -> Any:
                        raise refusal

                    handler = _refuse_without_session

                from ._di import defer_dependencies

                handler = defer_dependencies(di_resolver, handler)

                # Wrap handler with guard checks (guards run after
                # middleware so auth middleware can populate roles first)
                effective_handler = handler
                if tdef.guards or tdef.auth:
                    from ._testing import check_access

                    _tdef = tdef
                    _ctx = ctx
                    _real = handler

                    async def _guarded(**kw: Any) -> Any:
                        await check_access(_tdef, _ctx)
                        r = _real(**kw)
                        if asyncio.iscoroutine(r):
                            r = await r
                        return r

                    effective_handler = _guarded

                if tdef.timeout:
                    effective_handler = with_tool_timeout(
                        effective_handler, tdef.timeout, name, tdef.annotations
                    )

                # Use pre-compiled middleware chain (avoids per-request
                # closure construction)
                chain_fn = _compiled_chains.get(name)
                if chain_fn is None:
                    # Registered while serving: compile its chain now, with its
                    # router's middleware and its declared limits, like the
                    # tools that were there at build.
                    chain_fn = _compiled_chains[name] = compile_middleware_chain(late_chain(tdef))
                cancel_token = ctx.state.get("_cancellation_token")
                if cancel_token is None:
                    result = await chain_fn(ctx, effective_handler, arguments)
                else:
                    result = await _run_cancellable(
                        chain_fn(ctx, effective_handler, arguments),
                        cancel_token,
                        grace_period=self._cancel_grace_period,
                    )

                # Serialise result
                serialised = _serialise_result(result)

                # Background tasks run after the response is sent — never
                # while the client waits (errors are logged, not returned).
                bg = ctx.state.get("_background_tasks")
                if bg is not None and bg.pending:
                    self._run_background(bg)

                return serialised

            except InputRequired as question:
                logger.info("Tool '%s' asked the client for input (2026-07-28 input round)", name)
                return question.to_result()
            except MCPError as exc:
                # A handler registered for this MCPError subclass may reshape it
                mapped = await exception_handlers.handle(ctx, exc)
                raise _ToolErrorResult((mapped or exc).to_text()) from None
            except Exception as exc:
                # Try custom exception handlers first
                mapped = await exception_handlers.handle(ctx, exc)
                if mapped is not None:
                    raise _ToolErrorResult(mapped.to_text()) from None

                logger.exception("Unhandled error in tool '%s'", name)
                # Return a generic message to clients — full details
                # are in the server log above. Never leak internal
                # exception strings (may contain DB URLs, file paths, etc.).
                err_text = json.dumps(
                    {
                        "error": {
                            "code": "INTERNAL_ERROR",
                            "message": "An internal error occurred.",
                            "retryable": False,
                        }
                    }
                )
                raise _ToolErrorResult(err_text) from None
            finally:
                current_round.reset(round_token)
                await di_resolver.cleanup()
                clear_context()

    def _run_background(self, bg: Any) -> None:
        """Run a request's ``BackgroundTasks`` in their own task.

        The task inherits the request's context (``get_context()`` still
        works in it) and starts once the handler has returned, so the
        response is not held back.
        """

        async def _after_response() -> None:
            await asyncio.sleep(0)  # let the response go out first
            await bg.execute()

        task = asyncio.create_task(_after_response(), name=f"{self.name}-background-tasks")
        self._background_runs.add(task)
        task.add_done_callback(self._background_runs.discard)

    async def _drain_background_tasks(self) -> None:
        """Shutdown hook: wait for background tasks still running."""
        if self._background_runs:
            logger.info("Waiting for %d background task run(s)", len(self._background_runs))
            await asyncio.gather(*self._background_runs, return_exceptions=True)

    async def _visible(self, ll: LowLevelServer, definitions: list[Any], kind: str) -> list[Any]:
        """*definitions* filtered for the caller (see :meth:`_listable`)."""
        if not self._hide_unauthorized_tools and not self._auth_default:
            return definitions
        return await self._listable(definitions, _request_headers(ll), kind)

    async def _listable(self, definitions: list[Any], meta: dict[str, Any], kind: str) -> list[Any]:
        """The *definitions* a list request with headers *meta* may see.

        ``hide_unauthorized_tools`` filters by each definition's guards.
        Without it, a server created with ``auth=`` still shows a caller
        that does not authenticate only the ``public=True`` definitions.
        """
        if self._hide_unauthorized_tools:
            from ._visibility import visible_tools

            self._apply_require_tenant()
            return await visible_tools(
                definitions,
                self._middlewares,
                server_name=self.name,
                meta=meta,
                request_type=kind,
            )
        if self._auth_default:
            from ._visibility import public_unless_authenticated

            return await public_unless_authenticated(
                definitions,
                self._auth_middleware,
                server_name=self.name,
                meta=meta,
                request_type=kind,
            )
        return definitions

    def _register_resource_handlers(self, ll: LowLevelServer) -> None:
        res_reg = self._resource_registry
        note_session = self._note_session
        visible = self._visible

        @_sdk.handler(ll, "list_resources")
        async def list_resources() -> list[Resource]:
            note_session(ll)
            resources: list[Resource] = []
            for rdef in await visible(ll, res_reg.list_all(), "resource"):
                resources.append(
                    Resource(  # type: ignore[call-arg]
                        uri=cast(Any, rdef.uri),  # AnyUrl with mcp 1.x, str with 2.x
                        name=rdef.name,
                        description=rdef.description,
                        mimeType=rdef.mime_type,
                    )
                )
            return resources

        @_sdk.handler(ll, "list_resource_templates")
        async def list_resource_templates() -> list[ResourceTemplate]:
            note_session(ll)
            templates: list[ResourceTemplate] = []
            for rdef in await visible(ll, res_reg.list_templates(), "resource"):
                templates.append(
                    ResourceTemplate(  # type: ignore[call-arg]
                        uriTemplate=rdef.uri,
                        name=rdef.name,
                        description=rdef.description,
                        mimeType=rdef.mime_type,
                    )
                )
            return templates

        @_sdk.handler(ll, "read_resource")
        async def read_resource(uri: AnyUrl) -> list[ReadResourceContents]:
            session = note_session(ll)
            headers = _request_headers(ll)
            try:
                return await _dispatch.read_resource(
                    self, str(uri), meta=headers, mcp_session=session
                )
            except MCPError as exc:
                raise _dispatch.to_protocol_error(exc) from exc
            except Exception as exc:
                logger.exception("Unhandled error reading resource '%s'", uri)
                raise _dispatch.internal_protocol_error() from exc

    def _register_prompt_handlers(self, ll: LowLevelServer) -> None:
        prompt_reg = self._prompt_registry
        note_session = self._note_session
        visible = self._visible

        @_sdk.handler(ll, "list_prompts")
        async def list_prompts() -> list[Any]:
            from mcp.types import Prompt as MCPPrompt

            note_session(ll)
            prompts: list[MCPPrompt] = []
            for pdef in await visible(ll, prompt_reg.list_all(), "prompt"):
                args = [
                    PromptArgument(
                        name=a["name"],
                        description=a.get("description"),
                        required=a.get("required", True),
                    )
                    for a in pdef.arguments
                ]
                prompts.append(
                    MCPPrompt(
                        name=pdef.name,
                        description=pdef.description,
                        arguments=args,
                    )
                )
            return prompts

        @_sdk.handler(ll, "get_prompt")
        async def get_prompt(name: str, arguments: dict[str, str] | None) -> GetPromptResult:
            session = note_session(ll)
            headers = _request_headers(ll)
            try:
                return await _dispatch.get_prompt(
                    self, name, arguments, meta=headers, mcp_session=session
                )
            except MCPError as exc:
                raise _dispatch.to_protocol_error(exc) from exc
            except Exception as exc:
                logger.exception("Unhandled error in prompt '%s'", name)
                raise _dispatch.internal_protocol_error() from exc


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _serialise_result(result: Any) -> list[TextContent | MCPImageContent | MCPEmbeddedResource]:
    """Convert a handler return value to MCP content list.

    Supports:
    - ``str`` → ``TextContent``
    - ``dict`` / ``list`` → JSON-serialised ``TextContent``
    - a Pydantic model → its JSON (``model_dump(mode="json")``); models
      inside a ``dict`` or ``list`` become JSON objects too, as in resources
    - ``ImageContent`` → ``MCPImageContent`` (base64-encoded)
    - ``MCPImageContent`` / ``MCPEmbeddedResource`` / ``TextContent`` → pass-through
    - ``list`` of the above → mixed content
    - ``None`` → ``TextContent("OK")``
    """
    from ._context import ToolResponse
    from ._streaming import StreamingResult
    from ._types import ImageContent

    # ToolResponse → unwrap content, store metadata on ctx for audit/middleware
    if isinstance(result, ToolResponse):
        ctx = _current_context.get() if _current_context else None
        if ctx is not None:
            ctx.state["response_metadata"] = result.metadata
        return _serialise_result(result.content)

    # StreamingResult → serialize as JSON dict
    if isinstance(result, StreamingResult):
        return [TextContent(type="text", text=json.dumps(result.to_dict(), default=str))]

    # Pass-through for native MCP content types
    if isinstance(result, (TextContent, MCPImageContent, MCPEmbeddedResource)):
        return [result]

    # Our ImageContent helper → MCP ImageContent
    if isinstance(result, ImageContent):
        return [result.to_mcp()]

    # Mixed content list (e.g. [TextContent(...), ImageContent(...)])
    if isinstance(result, list):
        # Check if it's a list of content items (not a plain data list)
        if result and _is_content_list(result):
            items: list[TextContent | MCPImageContent | MCPEmbeddedResource] = []
            for item in result:
                if isinstance(item, ImageContent):
                    items.append(item.to_mcp())
                elif isinstance(item, (TextContent, MCPImageContent, MCPEmbeddedResource)):
                    items.append(item)
                else:
                    items.append(TextContent(type="text", text=str(item)))
            return items
        # Plain data list → JSON
        return [TextContent(type="text", text=_dispatch.dumps_json(result))]

    if isinstance(result, (dict, BaseModel)):
        return [TextContent(type="text", text=_dispatch.dumps_json(result))]
    if result is None:
        return [TextContent(type="text", text="OK")]
    return [TextContent(type="text", text=str(result))]


def _request_headers(ll: LowLevelServer) -> dict[str, str]:
    """Headers of the HTTP request carrying the current MCP message (``{}`` on stdio).

    See :func:`~._context.bind_transport_request` — per request, never the
    request that opened the session.
    """
    from ._context import bind_transport_request

    try:
        mcp_request = getattr(_sdk.request_context(ll), "request", None)
    except LookupError:
        mcp_request = None
    headers, _ = bind_transport_request(mcp_request)
    return dict(headers)


def _is_content_list(items: list[Any]) -> bool:
    """Check whether a list contains MCP content items (not plain data)."""
    from ._types import ImageContent

    _content_types = (TextContent, MCPImageContent, MCPEmbeddedResource, ImageContent)
    return any(isinstance(item, _content_types) for item in items)


def _excluded_params_for(func: Callable[..., Any]) -> set[str]:
    """Identify params excluded from input schema."""
    from ._decorators import _excluded_params

    return _excluded_params(func)


def _prompt_to_mcp_def(p: Any, *, version: str | None = None) -> PromptDef:
    """Convert a Promptise :class:`Prompt` to an MCP :class:`PromptDef`.

    - **Description** — the prompt's ``description`` (``@prompt(description=...)``
      or a YAML file's ``description``), else the first line of its template,
      followed by its metadata (``[v1.0.0, model: ..., strategy: ...]``).
    - **Arguments** — one per template parameter.  Each description comes
      from the YAML file's ``arguments``, an ``Annotated[..., Field(description=...)]``
      hint, or else names the placeholder, type and default
      (``"Fills {max_words} (int, default 50)."``).
    - **Handler** — coerces the string-valued MCP arguments to the
      parameters' type hints, then renders with ``render_async(**kwargs)``
      (context providers, strategy, perspective and constraints applied).

    Args:
        p: A :class:`~promptise.prompts.core.Prompt` instance.
        version: Optional version string (from registry).

    Returns:
        A :class:`PromptDef` ready for MCP registration.
    """
    from typing import get_type_hints

    from ._types import PromptDef

    description = getattr(p, "description", None) or ""
    if not description:
        first_line = p.template.strip().split("\n")[0].strip() if p.template else ""
        description = first_line or p.name

    meta: list[str] = []
    if version:
        meta.append(f"v{version}")
    meta.append(f"model: {p.model}")
    if p._strategy:
        meta.append(f"strategy: {p._strategy!r}")
    if p._perspective:
        meta.append(f"perspective: {p._perspective!r}")
    if p._constraints:
        meta.append(f"constraints: {len(p._constraints)}")
    description = f"{description} [{', '.join(meta)}]"

    # A model over the prompt's own signature (a YAML file may replace it)
    # with the original function's type hints.
    try:
        hints = get_type_hints(p._fn, include_extras=True)
    except Exception:
        hints = {}
    params = {
        name: param
        for name, param in p._sig.parameters.items()
        if param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    }

    def _shape() -> None: ...

    _shape.__name__ = p.name
    _shape.__signature__ = inspect.Signature(list(params.values()))  # type: ignore[attr-defined]
    _shape.__annotations__ = {n: hints[n] for n in params if n in hints}
    input_model, schema = build_input_model(_shape)
    properties = schema.get("properties", {})

    stored_schemas: dict[str, Any] = getattr(p, "_argument_schemas", {}) or {}
    arguments: list[dict[str, Any]] = []
    for param_name, param in params.items():
        stored = stored_schemas.get(param_name)
        desc = (getattr(stored, "description", "") if stored is not None else "") or properties.get(
            param_name, {}
        ).get("description")
        if not desc:
            desc = f"Fills {{{param_name}}} in the prompt"
            hint = hints.get(param_name)
            details = []
            if hint is not None:
                details.append(
                    hint.__name__ if isinstance(hint, type) else str(hint).replace("typing.", "")
                )
            if param.default is not inspect.Parameter.empty and param.default != "":
                details.append(f"default {param.default!r}")
            if details:
                desc += f" ({', '.join(details)})"
            desc += "."
        arguments.append(
            {
                "name": param_name,
                "description": desc,
                "required": param.default is inspect.Parameter.empty,
            }
        )

    prompt_ref = p  # capture for closure

    async def handler(**kwargs: Any) -> str:
        return await prompt_ref.render_async(**kwargs)

    return PromptDef(
        name=p.name,
        description=description,
        handler=handler,
        arguments=arguments,
        input_model=input_model,
    )


async def _run_cancellable(work: Any, token: Any, *, grace_period: float) -> Any:
    """Await a tool call so that MCP cancellation reaches its ``CancellationToken``.

    When the client sends ``notifications/cancelled``, the MCP SDK cancels
    the request's task.  The call runs in a child task instead, so on that
    cancellation the token is set first and the handler gets
    *grace_period* seconds to stop on its own (``cancel.check()``,
    ``cancel.wait()``) before its task is cancelled too.  The cancellation
    is then re-raised: the SDK has already answered the client.
    """
    import anyio

    task = asyncio.ensure_future(work)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        token.cancel(reason="Request cancelled by the client")
        # Shielded: the request's cancel scope would otherwise interrupt
        # the grace period immediately.
        with anyio.CancelScope(shield=True):
            done, _ = await asyncio.wait({task}, timeout=grace_period)
            if not done:
                task.cancel()
                await asyncio.wait({task})
        if not task.cancelled() and task.exception() is not None:
            logger.debug("Cancelled tool call ended with %r", task.exception())
        raise
