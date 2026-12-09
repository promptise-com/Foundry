"""TestClient for in-process MCP server testing without transport.

Replicates the full server pipeline (validation → DI → guards → middleware
→ handler) so tests exercise real behaviour including auth, guards, middleware,
and error handling — no network required.

Example::

    from promptise.mcp.server import MCPServer
    from promptise.mcp.server.testing import TestClient

    server = MCPServer(name="test")

    @server.tool()
    async def add(a: int, b: int) -> int:
        return a + b

    async def test_add():
        client = TestClient(server)
        result = await client.call_tool("add", {"a": 1, "b": 2})
        assert result[0].text == "3"
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from mcp.types import (
    BlobResourceContents,
    GetPromptResult,
    PromptArgument,
    Resource,
    ResourceTemplate,
    TextContent,
    TextResourceContents,
    Tool,
)
from mcp.types import (
    ToolAnnotations as MCPToolAnnotations,
)

from ._context import RequestContext, clear_context, set_context
from ._di import DependencyResolver
from ._errors import AuthenticationError, MCPError, ValidationError
from ._guards import enforces_identity
from ._middleware import MiddlewareChain
from ._validation import defer_validation_error, validate_arguments

logger = logging.getLogger("promptise.server.testing")


async def check_access(definition: Any, ctx: RequestContext) -> None:
    """The last check before a handler runs: the guards, then ``auth=True``.

    ``auth=True`` is enforced here as well as in ``AuthMiddleware``. If no
    ``AuthMiddleware`` ran for this call (none installed, a mounted server
    whose middleware was not carried over, a router added while serving), the
    request has no client id and is refused instead of served.

    A definition whose guards can only pass for an identified caller (roles,
    scopes, client id, tenant) is covered by them: they pass only when a
    middleware put that identity on the request.  A combination that an
    anonymous request could satisfy, such as ``~HasRole("banned")`` or
    ``HasRole("admin") | MyGuard()``, is not, and is refused here.
    """
    if definition.guards:
        await check_guards(definition.guards, ctx)
    if (
        getattr(definition, "auth", False)
        and ctx.client_id is None
        and not enforces_identity(definition.guards)
    ):
        raise AuthenticationError(
            "Authentication required",
            suggestion=(
                "Nothing authenticated this call. Create the server with MCPServer(auth=...)."
            ),
        )


async def check_guards(guards: list[Any], ctx: RequestContext) -> None:
    """Run all guards, raising ``AuthenticationError`` if any deny.

    Guards are checked in order.  The first failure short-circuits.
    The error message includes the guard's ``describe_denial()`` output
    when available, so developers can see *why* access was denied (e.g.
    which roles were required vs. which the client has).
    """
    for guard in guards:
        allowed = await guard.check(ctx)
        if allowed is not True:
            guard_name = type(guard).__name__
            # Use descriptive denial message if the guard provides one
            if hasattr(guard, "describe_denial"):
                detail = guard.describe_denial(ctx)
            else:
                detail = f"Access denied by {guard_name}"
            raise AuthenticationError(
                detail,
                code="ACCESS_DENIED",
                details={"guard": guard_name, "tool": ctx.tool_name},
            )


class TestClient:
    __test__ = False  # Prevent pytest collection

    """In-process test client for :class:`MCPServer`.

    Exercises the **full** call pipeline — validation, dependency injection,
    guard checks, middleware chain, handler invocation, and error serialisation
    — without starting a transport.

    Args:
        server (Any): The ``MCPServer`` instance to test.
        meta (dict[str, Any] | None): Simulated MCP request metadata (e.g.
            ``{"authorization": "Bearer xxx"}``).  Copied into every
            ``RequestContext.meta`` the client creates.

    Example::

        client = TestClient(server, meta={"authorization": "Bearer tok"})
        result = await client.call_tool("search", {"query": "revenue"})
    """

    def __init__(self, server: Any, *, meta: dict[str, Any] | None = None) -> None:
        self._server = server
        self._meta = meta or {}
        # Parity with the live server, which auto-inserts declared per-tool
        # rate-limit enforcement at build time. One persistent instance per
        # TestClient so token buckets accumulate across calls like production.
        from ._concurrency import PerToolConcurrencyLimiter
        from ._rate_limit import DeclaredRateLimitMiddleware

        self._declared_rate_limiter = DeclaredRateLimitMiddleware()
        # Likewise for @server.tool(max_concurrent=...): one limiter shared by
        # every call through this client, so concurrent calls see one limit.
        self._per_tool_limiter = PerToolConcurrencyLimiter()

    # ------------------------------------------------------------------
    # Tool operations
    # ------------------------------------------------------------------

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        headers: dict[str, str] | None = None,
    ) -> list[Any]:
        """Call a tool through the full middleware pipeline.

        Returns the same content list as the real MCP server (may include
        ``TextContent``, ``ImageContent``, or ``EmbeddedResource``).
        ``MCPError`` sub-classes are serialised into structured error
        JSON — they are **not** raised.

        Args:
            name: Registered tool name.
            arguments: Tool arguments (validated against the input model).
            headers: Simulated HTTP headers (e.g. ``{"x-api-key": "..."}``).
                Merged with client-level meta (headers take precedence).
        """
        # Auth/tenant invariant parity with the live build path
        apply_invariants = getattr(self._server, "_apply_require_tenant", None)
        if apply_invariants is not None:
            apply_invariants()
        # Same build-time warning as the live server (logged once per message)
        warn_shared = getattr(self._server, "_warn_shared_rate_limit_buckets", None)
        if warn_shared is not None:
            warn_shared()

        resolve = getattr(self._server, "_resolve_tool", None)
        tdef = resolve(name) if resolve is not None else self._server._tool_registry.get(name)
        if tdef is not None:
            name = tdef.name  # a transform's listed name runs the registered tool

        # Approval invariant parity: an ungated requires_approval tool is a
        # configuration error — the live server refuses to build, so raise
        # here too (outside the error-serialising pipeline: this must crash
        # the test, not masquerade as a tool error response).
        if tdef is not None and getattr(tdef, "requires_approval", False):
            from ._approval_gate import ApprovalGateMiddleware

            # Covered by a server-level OR a router-level gate (both compile
            # into the per-tool chain) — parity with the live build invariant.
            covered = any(
                isinstance(m, ApprovalGateMiddleware) for m in self._server._middlewares
            ) or any(
                isinstance(m, ApprovalGateMiddleware)
                for m in getattr(tdef, "router_middleware", [])
            )
            if not covered:
                raise RuntimeError(
                    f"Tool {name!r} declares requires_approval=True but no "
                    "ApprovalGateMiddleware is installed on the server."
                )

        if tdef is None:
            from ._context import get_request_headers as _headers
            from ._errors import MCPError as _MCPError

            verify = getattr(self._server, "_verify_before_not_found", None)
            if verify is not None:
                try:
                    await verify(name, {**dict(_headers()), **dict(self._meta), **(headers or {})})
                except _MCPError as exc:
                    return [TextContent(type="text", text=exc.to_text())]
                except Exception:  # noqa: BLE001 - same generic answer as the live server
                    return [
                        TextContent(
                            type="text",
                            text=json.dumps(
                                {
                                    "error": {
                                        "code": "INTERNAL_ERROR",
                                        "message": "An internal error occurred.",
                                    }
                                }
                            ),
                        )
                    ]
            return [
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "error": {
                                "code": "TOOL_NOT_FOUND",
                                "message": f"Unknown tool: {name}",
                            }
                        }
                    ),
                )
            ]

        arguments = dict(arguments or {})

        # Merge HTTP request headers (from contextvar, as the transport
        # layer sets them) with explicit client meta.  Explicit meta takes
        # precedence, which is the expected behaviour: test code that
        # constructs ``TestClient(server, meta={...})`` wins over any
        # ambient contextvar.
        from ._context import get_request_headers

        http_headers = dict(get_request_headers())
        merged_meta = {**http_headers, **dict(self._meta), **(headers or {})}
        ctx = RequestContext(
            server_name=self._server.name,
            tool_name=name,
            meta=merged_meta,
        )
        ctx.state["tool_def"] = tdef
        set_context(ctx)

        di_resolver = DependencyResolver()
        try:
            # 1) Validate input. A rejected call still runs through the
            #    middleware chain (auth, rate limit, audit) with a handler
            #    that raises the VALIDATION_ERROR — same as the live server.
            handler = tdef.handler
            model = self._server._input_models.get(name)
            if model is not None:
                try:
                    arguments = validate_arguments(model, arguments)
                except ValidationError as invalid:
                    handler = defer_validation_error(ctx, invalid, arguments)
                    arguments = {}

            # Snapshot validated user args for middleware (approval gate),
            # before DI injects framework objects — parity with the live path
            ctx.state["_tool_arguments"] = dict(arguments)

            # 2) Resolve Promptise's own request objects; the user's
            #    dependencies run inside the chain (defer_dependencies below)
            arguments = await di_resolver.resolve(handler, arguments, framework_only=True)

            # 2b) Auto-inject RequestContext-typed params
            arguments = _inject_context(handler, arguments, ctx)

            # 2c) Detect BackgroundTasks in resolved args → store in ctx
            from ._background import BackgroundTasks

            for val in arguments.values():
                if isinstance(val, BackgroundTasks):
                    ctx.state["_background_tasks"] = val
                    break

            # 3) Build middleware chain: server-level + router-level
            all_mw = list(self._server._middlewares)
            # Enforce a declared @server.tool(max_concurrent=...) like the live
            # server: auto-inserted outside any circuit breaker
            if tdef.max_concurrent:
                from ._concurrency import insert_per_tool_limiter

                insert_per_tool_limiter(all_mw, self._per_tool_limiter)
            # Enforce a declared @server.tool(rate_limit=...) exactly like the
            # live server (auto-inserted, guard against a user-installed copy)
            if tdef.rate_limit:
                from ._rate_limit import DeclaredRateLimitMiddleware

                if not any(isinstance(m, DeclaredRateLimitMiddleware) for m in all_mw):
                    all_mw.append(self._declared_rate_limiter)
            if tdef.router_middleware:
                from ._auth import chain_with_router_auth

                all_mw = chain_with_router_auth(all_mw, tdef.router_middleware)

            # 4) Wrap handler with guard checks (guards run after
            #    middleware so auth middleware can populate roles first)
            from ._di import defer_dependencies

            handler = defer_dependencies(di_resolver, handler)
            effective_handler = handler
            if tdef.guards or tdef.auth:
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
                from ._middleware import with_tool_timeout

                effective_handler = with_tool_timeout(
                    effective_handler, tdef.timeout, name, tdef.annotations
                )

            if all_mw:
                chain = MiddlewareChain(all_mw)
                result = await chain.run(ctx, effective_handler, arguments)
            else:
                result = await _invoke_handler(effective_handler, arguments)

            # 5) Serialise result
            serialised = _serialise_result(result)

            # 6) Run background tasks
            bg = ctx.state.get("_background_tasks")
            if bg is not None:
                await bg.execute()

            return serialised

        except MCPError as exc:
            # A handler registered for this MCPError subclass may reshape it
            mapped = None
            if hasattr(self._server, "_exception_handlers"):
                mapped = await self._server._exception_handlers.handle(ctx, exc)
            return [TextContent(type="text", text=(mapped or exc).to_text())]
        except Exception as exc:
            # Try custom exception handlers first
            if hasattr(self._server, "_exception_handlers"):
                mapped = await self._server._exception_handlers.handle(ctx, exc)
                if mapped is not None:
                    return [TextContent(type="text", text=mapped.to_text())]

            # Same generic message as the live server — the exception text
            # (DB URLs, file paths, ...) goes to the log, never the client.
            logger.exception("Unhandled error in tool '%s'", name)
            err_text = json.dumps(
                {
                    "error": {
                        "code": "INTERNAL_ERROR",
                        "message": "An internal error occurred.",
                        "retryable": False,
                    }
                }
            )
            return [TextContent(type="text", text=err_text)]
        finally:
            await di_resolver.cleanup()
            clear_context()

    def _request_meta(self, headers: dict[str, str] | None = None) -> dict[str, Any]:
        """Transport headers, then client meta, then per-call headers."""
        from ._context import get_request_headers

        return {**dict(get_request_headers()), **dict(self._meta), **(headers or {})}

    async def list_tools(self, *, headers: dict[str, str] | None = None) -> list[Tool]:
        """List the registered tools (including annotations).

        With ``MCPServer(hide_unauthorized_tools=True)`` only the tools the
        client's credentials may call are listed, and transforms added with
        ``add_transform()`` are applied, as on the live server.

        Args:
            headers: Simulated HTTP headers, merged over the client meta.
        """
        apply_invariants = getattr(self._server, "_apply_require_tenant", None)
        if apply_invariants is not None:
            apply_invariants()
        listed = getattr(self._server, "_listed_tools", None)
        if listed is not None:
            tdefs = await listed(self._request_meta(headers))
        else:
            tdefs = self._server._tool_registry.list_all()
        tools: list[Tool] = []
        for tdef in tdefs:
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

    # ------------------------------------------------------------------
    # Resource operations
    # ------------------------------------------------------------------

    def _ensure_manifest(self) -> None:
        """Register the ``docs://manifest`` resource, as the live server does at build."""
        if getattr(self._server, "_auto_manifest", False):
            from ._manifest import register_manifest

            try:
                register_manifest(self._server)
            except ValueError:
                pass  # already registered

    async def _visible(
        self, definitions: list[Any], kind: str, headers: dict[str, str] | None
    ) -> list[Any]:
        """Parity with the live server's list filtering (``_listable``)."""
        listable = getattr(self._server, "_listable", None)
        if listable is None:
            return definitions
        return list(await listable(definitions, self._request_meta(headers), kind))

    def _declared_limits_for(self, definition: Any) -> list[Any]:
        """Parity with the live server's auto-inserted declared rate limits."""
        from ._rate_limit import DeclaredRateLimitMiddleware

        if getattr(definition, "rate_limit", None) and not any(
            isinstance(m, DeclaredRateLimitMiddleware) for m in self._server._middlewares
        ):
            return [self._declared_rate_limiter]
        return []

    async def read_resource_contents(
        self,
        uri: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> list[TextResourceContents | BlobResourceContents]:
        """Read a resource and return its MCP contents, as a client receives them.

        Runs the full pipeline (middleware, auth, guards, coercion of
        template parameters).  Each item carries ``mimeType``; text arrives
        as ``TextResourceContents.text``, bytes base64-encoded in
        ``BlobResourceContents.blob``.

        Args:
            uri: The resource URI (e.g. ``"config://app"``).
            headers: Simulated HTTP headers, merged with client-level meta.

        Raises:
            ValueError: If the resource is not found.
            MCPError: What the pipeline raised (``AuthenticationError`` for a
                missing credential or a denied guard, ``ValidationError``,
                ``RateLimitError``, a handler's ``ResourceError`` ...).
        """
        import base64

        from . import _dispatch

        self._server._apply_require_tenant()
        self._ensure_manifest()
        definition = self._server._resource_registry.get(uri)
        if definition is None:
            match = self._server._resource_registry.match_template(uri)
            definition = match[0] if match is not None else None
        try:
            contents = await _dispatch.read_resource(
                self._server,
                uri,
                meta=self._request_meta(headers),
                extra_middleware=self._declared_limits_for(definition),
            )
        except MCPError as exc:
            if exc.code == _dispatch.RESOURCE_NOT_FOUND:
                raise ValueError(str(exc)) from exc
            raise

        out: list[TextResourceContents | BlobResourceContents] = []
        for item in contents:
            if isinstance(item.content, bytes):
                out.append(
                    BlobResourceContents(  # type: ignore[call-arg]
                        uri=uri,  # type: ignore[arg-type]
                        blob=base64.b64encode(item.content).decode(),
                        mimeType=item.mime_type or "application/octet-stream",
                    )
                )
            else:
                out.append(
                    TextResourceContents(  # type: ignore[call-arg]
                        uri=uri,  # type: ignore[arg-type]
                        text=item.content,
                        mimeType=item.mime_type or "text/plain",
                    )
                )
        return out

    async def read_resource(
        self,
        uri: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> str | bytes:
        """Read a resource by URI.

        Supports both static resources and URI templates, and runs the full
        pipeline (see :meth:`read_resource_contents`).

        Args:
            uri: The resource URI (e.g. ``"config://app"``).
            headers: Simulated HTTP headers, merged with client-level meta.

        Returns:
            The first content item: its text (a dict / list result arrives
            as JSON text), or the raw ``bytes`` for a binary resource.

        Raises:
            ValueError: If the resource is not found.
            MCPError: What the pipeline raised (see
                :meth:`read_resource_contents`).
        """
        import base64

        contents = await self.read_resource_contents(uri, headers=headers)
        if not contents:
            return ""
        first = contents[0]
        if isinstance(first, BlobResourceContents):
            return base64.b64decode(first.blob)
        return first.text

    async def list_resources(self, *, headers: dict[str, str] | None = None) -> list[Resource]:
        """List the registered static resources (including ``docs://manifest``).

        With ``MCPServer(hide_unauthorized_tools=True)`` only the resources
        the client's credentials may read are listed, as on the live server.
        """
        self._ensure_manifest()
        rdefs = await self._visible(self._server._resource_registry.list_all(), "resource", headers)
        return [
            Resource(  # type: ignore[call-arg]
                uri=rdef.uri,  # type: ignore[arg-type]
                name=rdef.name,
                description=rdef.description,
                mimeType=rdef.mime_type,
            )
            for rdef in rdefs
        ]

    async def list_resource_templates(
        self, *, headers: dict[str, str] | None = None
    ) -> list[ResourceTemplate]:
        """List the registered resource templates (filtered like :meth:`list_resources`)."""
        rdefs = await self._visible(
            self._server._resource_registry.list_templates(), "resource", headers
        )
        return [
            ResourceTemplate(  # type: ignore[call-arg]
                uriTemplate=rdef.uri,
                name=rdef.name,
                description=rdef.description,
                mimeType=rdef.mime_type,
            )
            for rdef in rdefs
        ]

    # ------------------------------------------------------------------
    # Prompt operations
    # ------------------------------------------------------------------

    async def get_prompt(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        headers: dict[str, str] | None = None,
    ) -> GetPromptResult:
        """Get a prompt result through the full pipeline.

        Args:
            name: Registered prompt name.
            arguments: Prompt arguments.  MCP clients send strings; they are
                coerced to the handler's type hints, as on the live server.
            headers: Simulated HTTP headers, merged with client-level meta.

        Raises:
            ValueError: If the prompt is not found.
            MCPError: What the pipeline raised (``ValidationError`` for a
                missing or malformed argument, ``AuthenticationError`` ...).
        """
        from . import _dispatch

        self._server._apply_require_tenant()
        definition = self._server._prompt_registry.get(name)
        try:
            return await _dispatch.get_prompt(
                self._server,
                name,
                arguments,
                meta=self._request_meta(headers),
                extra_middleware=self._declared_limits_for(definition),
            )
        except MCPError as exc:
            if exc.code == _dispatch.PROMPT_NOT_FOUND:
                raise ValueError(str(exc)) from exc
            raise

    async def list_prompts(self, *, headers: dict[str, str] | None = None) -> list[Any]:
        """List the registered prompts (filtered like :meth:`list_resources`)."""
        from mcp.types import Prompt as MCPPrompt

        pdefs = await self._visible(self._server._prompt_registry.list_all(), "prompt", headers)
        return [
            MCPPrompt(
                name=pdef.name,
                description=pdef.description,
                arguments=[
                    PromptArgument(
                        name=a["name"],
                        description=a.get("description"),
                        required=a.get("required", True),
                    )
                    for a in pdef.arguments
                ],
            )
            for pdef in pdefs
        ]


# ------------------------------------------------------------------
# Internal helpers (same logic as _app.py to maintain parity)
# ------------------------------------------------------------------


# Shared with the live transports (_app.py) so injection is identical on
# every path — no test/prod divergence.
from ._context import inject_context as _inject_context


async def _invoke_handler(handler: Any, arguments: dict[str, Any]) -> Any:
    """Call the handler, supporting both sync and async functions."""
    result = handler(**arguments)
    if asyncio.iscoroutine(result):
        result = await result
    return result


def _serialise_result(result: Any) -> list[Any]:
    """Convert a handler return value to MCP content list.

    Delegates to ``_app._serialise_result`` so TestClient and the real
    server always produce identical output.
    """
    from ._app import _serialise_result as _app_serialise

    return _app_serialise(result)
