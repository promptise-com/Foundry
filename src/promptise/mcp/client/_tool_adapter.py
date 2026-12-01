"""Convert MCP tools to LangChain BaseTool instances.

Uses the recursive :func:`~promptise.tools._jsonschema_to_pydantic` to
build fully-typed Pydantic models from MCP JSON Schemas — including
nested objects, arrays-of-objects, ``$ref``/``$defs``, and unions.

Uses the Promptise MCP Client for tool discovery and invocation.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import logging
from collections.abc import Callable, Collection
from typing import Any

from langchain_core.tools import BaseTool, ToolException
from langchain_core.tools.base import ArgsSchema
from mcp.types import CallToolResult, ToolAnnotations
from pydantic import BaseModel, PrivateAttr

from ...tools import (
    ToolArgumentError,
    ToolInfo,
    _jsonschema_to_pydantic,
    parse_tool_arguments,
    plain_arguments,
)
from .._compat import field as mcp_field
from ._client import MCPClientError
from ._multi import MCPMultiClient

logger = logging.getLogger("promptise.mcp.client")

# Callback types
OnBefore = Callable[[str, dict[str, Any]], None]
OnAfter = Callable[[str, Any], None]
OnError = Callable[[str, Exception], None]
# (tool_name, progress, total, message); may return an awaitable
OnProgress = Callable[[str, float, "float | None", "str | None"], Any]


def _extract_text(result: CallToolResult) -> str:
    """Extract text content from a ``CallToolResult``.

    The MCP SDK returns ``CallToolResult`` with a ``.content`` list of
    ``TextContent`` / ``ImageContent`` / ``EmbeddedResource`` objects.
    LangChain's ``BaseTool`` expects a plain string return value.

    Concatenates all text parts with newlines, returning a single string.
    For an error result this is the error text, which
    :class:`_PromptiseMCPTool` raises as an :class:`MCPToolError`.
    """
    if not hasattr(result, "content") or not result.content:
        return ""
    parts: list[str] = []
    for item in result.content:
        if hasattr(item, "text"):
            parts.append(item.text)
    return "\n".join(parts)


class MCPToolError(ToolException):
    """An MCP tool ran and reported a failure.

    Raised by MCP tools built by :class:`MCPToolAdapter` when the server
    answers a call with an error result: ``isError=True``, or the
    ``{"error": {"code": ..., "message": ...}}`` envelope Promptise MCP
    servers return for a ``ToolError``, ``ValidationError`` or other
    ``MCPError`` raised by a handler.  The agent loop shows the message to
    the model (so it can correct the call), and callbacks receive
    ``on_tool_error``, so the call counts as failed in observability, events
    and adaptive strategy.  A failure to reach the server at all raises
    :class:`MCPClientError` instead.

    Attributes:
        tool_name: The tool that failed.
        code: Machine-readable error code from the envelope (e.g.
            ``"TOOL_ERROR"``, ``"VALIDATION_ERROR"``), or ``None``.
        message: The error message.
        retryable: The envelope's ``retryable`` flag, or ``None``.
        text: The raw text content of the result.
    """

    def __init__(
        self,
        tool_name: str,
        message: str,
        *,
        code: str | None = None,
        retryable: bool | None = None,
        text: str | None = None,
    ) -> None:
        self.tool_name = tool_name
        self.code = code
        self.message = message
        self.retryable = retryable
        self.text = message if text is None else text
        super().__init__(f"{code}: {message}" if code else message)


def _error_envelope(text: str) -> tuple[str, str, bool | None] | None:
    """Parse a Promptise MCP error envelope into ``(code, message, retryable)``.

    The envelope is a JSON object whose only key is ``"error"``, holding
    string ``code`` and ``message`` fields.
    """
    stripped = text.strip()
    if not stripped.startswith("{"):
        return None
    try:
        payload = json.loads(stripped)
    except ValueError:
        return None
    if not isinstance(payload, dict) or set(payload) != {"error"}:
        return None
    error = payload["error"]
    if not isinstance(error, dict):
        return None
    code, message = error.get("code"), error.get("message")
    if not isinstance(code, str) or not isinstance(message, str):
        return None
    retryable = error.get("retryable")
    return code, message, retryable if isinstance(retryable, bool) else None


def _tool_error(tool_name: str, result: CallToolResult) -> MCPToolError | None:
    """The :class:`MCPToolError` for an error result, or ``None`` on success."""
    text = _extract_text(result)
    envelope = _error_envelope(text)
    if envelope is not None:
        code, message, retryable = envelope
        return MCPToolError(tool_name, message, code=code, retryable=retryable, text=text)
    if mcp_field(result, "is_error", False):
        return MCPToolError(tool_name, text or f"Tool '{tool_name}' failed", text=text)
    return None


def _annotation_metadata(tool: Any) -> dict[str, Any] | None:
    """The tool's MCP annotations as flat ``metadata`` keys.

    Same shape as ``langchain-mcp-adapters`` (``{"readOnlyHint": True,
    ...}``), so the approval classifier reads them from either.
    """
    annotations = getattr(tool, "annotations", None)
    if not isinstance(annotations, ToolAnnotations):
        return None
    # by_alias: the camelCase names (mcp 2.x fields are snake_case)
    data = annotations.model_dump(exclude_none=True, by_alias=True)
    return data or None


class _PromptiseMCPTool(BaseTool):
    """LangChain ``BaseTool`` that invokes an MCP tool via the Promptise client.

    Uses a persistent ``MCPMultiClient`` that stays connected for the
    agent's lifetime.  When ``forward_caller_token`` is set and the current
    invocation carries a ``CallerContext`` with a ``bearer_token``, the call
    is made with that token (see :meth:`MCPMultiClient.call_tool`).
    """

    name: str
    description: str
    args_schema: type[BaseModel]

    _tool_name: str = PrivateAttr()
    _multi: MCPMultiClient = PrivateAttr()
    _on_before: OnBefore | None = PrivateAttr(default=None)
    _on_after: OnAfter | None = PrivateAttr(default=None)
    _on_error: OnError | None = PrivateAttr(default=None)
    _forward_caller_token: bool = PrivateAttr(default=False)
    _forward_servers: frozenset[str] | None = PrivateAttr(default=None)
    _on_progress: OnProgress | None = PrivateAttr(default=None)

    def __init__(
        self,
        *,
        name: str,
        description: str,
        args_schema: type[BaseModel],
        tool_name: str,
        multi: MCPMultiClient,
        on_before: OnBefore | None = None,
        on_after: OnAfter | None = None,
        on_error: OnError | None = None,
        forward_caller_token: bool = False,
        forward_servers: frozenset[str] | None = None,
        on_progress: OnProgress | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            name=name, description=description, args_schema=args_schema, metadata=metadata
        )
        self._tool_name = tool_name
        self._multi = multi
        self._on_before = on_before
        self._on_after = on_after
        self._on_error = on_error
        self._forward_caller_token = forward_caller_token
        self._forward_servers = forward_servers
        self._on_progress = on_progress

    def _caller_token(self) -> str | None:
        """The current caller's bearer token, when this tool forwards it."""
        if not self._forward_caller_token:
            return None
        # Decided again for the server this call goes to: routing can change
        # after discovery, and a token must never follow a tool name to a
        # server that is not one of the forwarding servers.
        if self._forward_servers is not None:
            owner = self._multi.tool_to_server.get(self._tool_name)
            if owner not in self._forward_servers:
                return None
        from ...agent import get_current_caller

        caller = get_current_caller()
        return caller.bearer_token if caller is not None and caller.bearer_token else None

    async def _report_progress(
        self, progress: float, total: float | None, message: str | None
    ) -> None:
        """Forward one progress notification to ``on_progress`` (errors logged)."""
        if self._on_progress is None:
            return
        try:
            result = self._on_progress(self.name, progress, total, message)
            if inspect.isawaitable(result):
                await result
        except Exception:
            logger.warning("on_progress callback failed for tool '%s'", self.name, exc_info=True)

    @property
    def tool_call_schema(self) -> ArgsSchema:
        """The schema the model is offered: the args schema itself.

        LangChain's default rebuilds the model from its fields and drops
        field settings (the constraints shown in ``json_schema_extra``) and
        the model config (a free-form schema's ``additionalProperties``).
        An MCP tool has no injected arguments to hide from the model.
        """
        schema = self.args_schema
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            return schema
        return super().tool_call_schema

    def _to_args_and_kwargs(
        self, tool_input: str | dict[str, Any], tool_call_id: str | None
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Validate a call and keep only the arguments the model gave, as plain JSON.

        LangChain's own parsing fills in every optional parameter the model
        left out (``None`` unless the schema has a default) and turns nested
        objects into model instances; a server that validates its input
        rejects those ``null`` arguments.  An explicit ``null`` for an
        optional parameter that cannot be null counts as not given.  Invalid
        arguments raise :class:`ToolArgumentError` (the model sees it and can
        correct the call) and are reported to the trace callbacks.
        """
        if not isinstance(tool_input, dict):
            return super()._to_args_and_kwargs(tool_input, tool_call_id)
        try:
            return (), parse_tool_arguments(self.name, self.args_schema, tool_input)
        except ToolArgumentError as exc:
            if self._on_before:
                with contextlib.suppress(Exception):
                    self._on_before(self.name, plain_arguments(tool_input))
            if self._on_error:
                with contextlib.suppress(Exception):
                    self._on_error(self.name, exc)
            raise

    async def _arun(self, **kwargs: Any) -> Any:
        """Execute the MCP tool via the persistent multi-client."""
        # Normally plain already (see _to_args_and_kwargs); a wrapper that
        # calls _arun directly may pass validated model instances.
        arguments: dict[str, Any] = plain_arguments(kwargs)
        if self._on_before:
            with contextlib.suppress(Exception):
                self._on_before(self.name, arguments)

        try:
            result = await self._multi.call_tool(
                self._tool_name,
                arguments,
                bearer_token=self._caller_token(),
                progress_callback=(
                    self._report_progress if self._on_progress is not None else None
                ),
            )
        except Exception as exc:
            if self._on_error:
                with contextlib.suppress(Exception):
                    self._on_error(self.name, exc)
            raise MCPClientError(f"Failed to call MCP tool '{self._tool_name}': {exc}") from exc

        # The server ran the tool and reported a failure: raise it so the call
        # is a failed call downstream (callbacks get on_tool_error).  The
        # agent loop still shows the model the server's message.
        error = _tool_error(self._tool_name, result)
        if error is not None:
            if self._on_error:
                with contextlib.suppress(Exception):
                    self._on_error(self.name, error)
            raise error

        if self._on_after:
            with contextlib.suppress(Exception):
                self._on_after(self.name, result)

        # Extract text from CallToolResult for LangChain compatibility.
        # The MCP SDK returns a CallToolResult with a .content list of
        # TextContent / ImageContent / EmbeddedResource objects.
        # LangChain expects a plain string or serializable object.
        return _extract_text(result)

    def _run(self, **kwargs: Any) -> Any:  # pragma: no cover
        import anyio

        return anyio.run(lambda: self._arun(**kwargs))


class MCPToolAdapter:
    """Discover MCP tools and convert them to LangChain ``BaseTool`` instances.

    Backed by the Promptise MCP Client.

    Args:
        multi: Connected ``MCPMultiClient``.
        on_before: Callback fired before each tool invocation.
        on_after: Callback fired after each tool invocation.
        on_error: Callback fired on tool errors.
        optimize: Tool optimization config (schema minification etc.).
        forward_caller_token: Which servers' tools send the invoking
            ``CallerContext.bearer_token`` instead of the client's own
            credentials: ``True`` for every server, ``False`` for none
            (default), or a collection of server names.  stdio servers
            cannot receive it (see :meth:`MCPMultiClient.call_tool`).
        on_progress: Callback fired for each progress notification a
            server sends during a tool call, as ``(tool_name, progress,
            total, message)``.  May be sync or async.  When ``None``, no
            progress is requested from servers.

    Example::

        multi = MCPMultiClient({"hr": MCPClient(...)})
        async with multi:
            adapter = MCPToolAdapter(multi)
            tools = await adapter.as_langchain_tools()
            # Pass `tools` to build_agent(extra_tools=tools)
    """

    def __init__(
        self,
        multi: MCPMultiClient,
        *,
        on_before: OnBefore | None = None,
        on_after: OnAfter | None = None,
        on_error: OnError | None = None,
        optimize: Any | None = None,
        forward_caller_token: bool | Collection[str] = False,
        on_progress: OnProgress | None = None,
    ) -> None:
        self._multi = multi
        self._forward_caller_token = forward_caller_token
        self._on_before = on_before
        self._on_after = on_after
        self._on_error = on_error
        self._on_progress = on_progress
        self._optimize = optimize

    async def as_langchain_tools(self) -> list[BaseTool]:
        """Discover tools and return them as LangChain ``BaseTool`` instances.

        Each tool's ``args_schema`` is a recursively-built Pydantic model
        that preserves nested object structure, descriptions, defaults,
        and constraints from the MCP server's JSON Schema.

        When ``optimize`` is set, static optimizations (schema
        minification, description truncation) are applied to reduce
        token cost.

        Returns:
            List of ``BaseTool`` instances ready for LangGraph.
        """
        # Resolve optimization config if provided
        resolved = None
        strip_desc = False
        preserve: frozenset[str] = frozenset()
        if self._optimize is not None:
            from ...tool_optimization import _resolve_config

            resolved = _resolve_config(self._optimize)
            strip_desc = resolved.minify_schema
            preserve = resolved.preserve_tools

        mcp_tools = await self._multi.list_tools()
        tool_to_server = self._multi.tool_to_server
        forward_to = self._forward_caller_token
        forward_servers: set[str] | None
        if isinstance(forward_to, bool):
            forward_servers = None
        elif isinstance(forward_to, str):  # one server name, not its characters
            forward_servers = {forward_to}
        else:
            forward_servers = set(forward_to)

        out: list[BaseTool] = []
        for t in mcp_tools:
            name = t.name
            if forward_servers is None:
                forward = bool(forward_to)
            else:
                forward = tool_to_server.get(name) in forward_servers
            desc = t.description or ""
            schema = mcp_field(t, "input_schema") or {}
            model = _jsonschema_to_pydantic(
                schema,
                model_name=f"Args_{name}",
                # preserve_tools keep their parameter descriptions.
                strip_descriptions=strip_desc and name not in preserve,
            )
            out.append(
                _PromptiseMCPTool(
                    name=name,
                    description=desc,
                    args_schema=model,
                    tool_name=name,
                    multi=self._multi,
                    on_before=self._on_before,
                    on_after=self._on_after,
                    on_error=self._on_error,
                    forward_caller_token=forward,
                    forward_servers=(
                        None if forward_servers is None else frozenset(forward_servers)
                    ),
                    on_progress=self._on_progress,
                    metadata=_annotation_metadata(t),
                )
            )

        # Apply static optimizations (truncation, further minification)
        if resolved is not None:
            from ...tool_optimization import apply_static_optimizations

            out = apply_static_optimizations(out, resolved)

        return out

    async def list_tool_info(self) -> list[ToolInfo]:
        """Return human-readable tool metadata for introspection."""
        tools = await self._multi.list_tools()
        return [
            ToolInfo(
                server_guess=self._multi.tool_to_server.get(t.name, ""),
                name=t.name,
                description=t.description or "",
                input_schema=mcp_field(t, "input_schema") or {},
            )
            for t in tools
        ]
