"""Agent builders — Promptise MCP Client for tool discovery and invocation."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import json
import logging
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeAlias, cast

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import PrivateAttr, ValidationError

from promptise.engine import PromptGraph, PromptGraphEngine

from . import _harness
from .config import HTTPServerSpec, ServerSpec
from .cross_agent import DEFAULT_MAX_DELEGATION_DEPTH, CrossAgent, make_cross_agent_tools
from .identity import AgentIdentity, IdentityError
from .models import Model
from .prompt import DEFAULT_SYSTEM_PROMPT
from .prompts.flows import FlowSessions


@dataclass
class CallerContext:
    """Identity and metadata for the caller of an agent invocation.

    Pass this to ``ainvoke()`` or ``chat()`` to carry per-request
    identity through the entire invocation — guardrails, conversation
    ownership, observability, and the MCP servers the agent calls.

    Attributes:
        user_id: Unique user identifier.  Used for conversation session
            ownership and observability correlation.
        tenant_id: Organisation / tenant the caller belongs to.  When set,
            it becomes part of :attr:`isolation_key`, so every per-user
            isolation surface (semantic cache, memory search, conversation
            ownership) is scoped per tenant — two tenants with the same
            ``user_id`` can never see each other's data.
        bearer_token: JWT or OAuth token for the caller.  Sent as
            ``Authorization: Bearer <token>`` on every tool call to an
            HTTP/SSE MCP server during this invocation, over a session
            opened for this token — never shared with another caller —
            so the server authenticates the user, not the credential the
            agent was built with.  A server opts out with
            ``HTTPServerSpec(forward_caller_token=False)``; a server with
            an API key keeps it unless it sets
            ``forward_caller_token=True``.  stdio servers
            have no request headers and never receive it.  Tool
            discovery at build time still uses the server spec's
            credentials.
        roles: Caller's roles (e.g. ``{"admin", "analyst"}``).
            Available for custom guardrail rules and logging.
        scopes: OAuth scopes (e.g. ``{"read", "write"}``).
        metadata: Arbitrary key-value metadata (IP, user-agent, etc.).

    Example::

        caller = CallerContext(
            user_id="user-42",
            tenant_id="acme",
            bearer_token="eyJhbGciOiJIUzI1NiIs...",
            roles={"analyst"},
        )
        result = await agent.ainvoke(input, caller=caller)
        reply = await agent.chat("Hello", session_id=sid, caller=caller)
    """

    user_id: str | None = None
    tenant_id: str | None = None
    bearer_token: str | None = field(default=None, repr=False)
    roles: set[str] = field(default_factory=set)
    scopes: set[str] = field(default_factory=set)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def isolation_key(self) -> str | None:
        """The identity key used for every per-user isolation surface.

        ``"{tenant_id}::{user_id}"`` when a tenant is set, otherwise the
        plain ``user_id``.  This single derivation is what the semantic
        cache, memory scoping, and conversation ownership all key on, so
        tenant isolation is a structural invariant rather than a
        convention.  ``None`` when ``user_id`` is unset.
        """
        if self.user_id is None:
            return None
        if self.tenant_id:
            return f"{self.tenant_id}::{self.user_id}"
        return self.user_id

    def __post_init__(self) -> None:
        # ``isolation_key`` joins tenant and user as ``f"{tenant}::{user}"``.
        # Rejecting only the ``"::"`` *substring* in each component is NOT
        # enough — the join can still *synthesize* a ``::`` at the boundary
        # when the tenant ends with ``:`` and the user starts with ``:``
        # (``"a" + "::" + ":b"`` == ``"a:" + "::" + "b"`` == ``"a:::b"``), so
        # two distinct pairs would collide. To make the map injective we
        # require the tenant to be **colon-free** (the first ``:`` then
        # unambiguously starts the separator) and forbid ``"::"`` in the user
        # (so the tenanted keyspace — always containing ``::`` — stays
        # disjoint from the untenanted one, a raw user_id). This is what makes
        # cross-tenant isolation structural rather than advisory. Single
        # colons in ``user_id`` (SSO ids like ``google:12345``) remain fine.
        if self.tenant_id is not None:
            if not self.tenant_id.strip():
                raise ValueError("tenant_id must be non-empty when provided")
            if ":" in self.tenant_id:
                raise ValueError(
                    f"tenant_id must not contain ':' (got {self.tenant_id!r}): "
                    "it delimits the tenant isolation key"
                )
        if self.user_id is not None and "::" in self.user_id:
            raise ValueError(
                f"user_id must not contain '::' (got {self.user_id!r}): "
                "it is the tenant isolation-key separator"
            )


# Thread/async-safe per-request caller context.
# Each concurrent ainvoke() gets its own copy via contextvars.
_caller_ctx_var: contextvars.ContextVar[CallerContext | None] = contextvars.ContextVar(
    "promptise_caller", default=None
)

# Owner of the session that chat() is serving, when it was named with
# ``user_id=`` rather than a CallerContext. Scopes per-session flow state.
_session_owner_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "promptise_session_owner", default=None
)


def get_current_caller() -> CallerContext | None:
    """Return the :class:`CallerContext` for the current invocation.

    Safe to call from guardrails, context providers, observability
    handlers, or any code running inside an ``ainvoke()`` / ``chat()``
    call.  Returns ``None`` outside of an invocation.
    """
    return _caller_ctx_var.get()


@dataclass(frozen=True)
class _Invocation:
    """The running ``ainvoke()`` / ``astream()`` call, for approval gates.

    Attributes:
        invocation_id: Random id, unique per invocation.
        messages: The input messages the invocation started from.
    """

    invocation_id: str
    messages: tuple[Any, ...]


_invocation_ctx_var: contextvars.ContextVar[_Invocation | None] = contextvars.ContextVar(
    "promptise_invocation", default=None
)
# The ``chat()`` session id, while that session's invocation runs.
_session_ctx_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "promptise_session", default=None
)


def _begin_invocation(input: Any) -> contextvars.Token[_Invocation | None]:
    """Record the invocation that is starting; reset the returned token after."""
    import secrets

    messages = input.get("messages") if isinstance(input, Mapping) else None
    return _invocation_ctx_var.set(
        _Invocation(
            invocation_id=secrets.token_hex(8),
            messages=tuple(messages) if isinstance(messages, (list, tuple)) else (),
        )
    )


class _StreamDeadline:
    """``max_invocation_time`` for a streamed run (:meth:`PromptiseAgent.astream`,
    :meth:`PromptiseAgent.astream_with_tools`).

    The deadline covers the whole stream, the time the consumer spends
    between events included.  Each step (``__anext__``) runs in the
    consumer's task, as it would without a deadline, and is cancelled when
    the deadline passes (``asyncio.wait_for`` would run it in a new task on
    Python 3.10, outside the stream's context variables).  Only that
    cancellation is the deadline: a ``TimeoutError`` raised inside the
    stream propagates as itself.
    """

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.when = asyncio.get_running_loop().time() + seconds
        self.expired = False

    def error(self) -> TimeoutError:
        return TimeoutError(f"Agent invocation exceeded {self.seconds}s timeout")

    async def next(self, stream: AsyncGenerator[Any, None]) -> Any:
        """The stream's next item, before the deadline.

        Raises ``StopAsyncIteration`` at the end of the stream, and
        ``_DecisionTimeout`` once the deadline has passed: the stream was
        cancelled (its ``finally`` blocks have run).
        """
        from .approval import _DecisionTimeout

        loop = asyncio.get_running_loop()
        task = asyncio.current_task()
        if task is None:  # pragma: no cover - always awaited from a task
            return await stream.__anext__()
        if loop.time() >= self.when:
            # Passed while the consumer had the last item: cancel the
            # stream where it waits, at its yield.
            self.expired = True
            with contextlib.suppress(asyncio.CancelledError, StopAsyncIteration):
                await stream.athrow(asyncio.CancelledError())
            raise _DecisionTimeout

        def expire() -> None:
            self.expired = True
            task.cancel()

        handle = loop.call_at(self.when, expire)
        try:
            item = await stream.__anext__()
        except asyncio.CancelledError:
            if not self.expired:
                raise  # the consumer's task was cancelled
            _uncancel(task)
            raise _DecisionTimeout from None
        finally:
            handle.cancel()
        if self.expired:  # the stream swallowed the cancellation
            _uncancel(task)
            raise _DecisionTimeout
        return item


def _uncancel(task: asyncio.Task[Any]) -> None:
    """Withdraw a cancellation that was handled (Python 3.11+ counts them)."""
    uncancel = getattr(task, "uncancel", None)
    if uncancel is not None:
        uncancel()


def _reset_context_var(var: contextvars.ContextVar[Any], token: contextvars.Token[Any]) -> None:
    """``var.reset(token)`` for a stream's cleanup.

    A consumer that breaks out of a stream without closing it leaves the
    generator to the event loop, which closes it in a new task with a copy
    of the context.  The token belongs to another context there, and the
    copy is thrown away after the task, so there is nothing to reset.
    """
    try:
        var.reset(token)
    except ValueError:
        pass


#: The deadline of the streamed run in progress, so the stream can record
#: the invocation timeout (not a cancellation) as the run's error.
_stream_deadline_var: contextvars.ContextVar[_StreamDeadline | None] = contextvars.ContextVar(
    "promptise_stream_deadline", default=None
)


def _stream_run_error(exc: BaseException) -> BaseException:
    """*exc*, or the invocation timeout when the stream's deadline cancelled it."""
    deadline = _stream_deadline_var.get()
    if isinstance(exc, asyncio.CancelledError) and deadline is not None and deadline.expired:
        return deadline.error()
    return exc


def get_current_session_id() -> str | None:
    """Return the session id of the current ``chat()`` call, or ``None``."""
    return _session_ctx_var.get()


from .tools import MCPClientError, ToolArgumentError, WrappingTool, plain_arguments

# Model can be a provider string (handled by LangChain), a chat model instance, or a Runnable.
ModelLike: TypeAlias = str | Model | BaseChatModel | Runnable[Any, Any]
"""Type alias for model parameter: string, BaseChatModel, Runnable, or FallbackChain."""

logger = logging.getLogger("promptise.agent")

#: Seconds :meth:`PromptiseAgent.shutdown` waits for memory auto-store writes
#: that outlived ``memory_timeout`` (or ``memory_timeout``, if longer).
_SHUTDOWN_STORE_GRACE = 30.0


# ---------------------------------------------------------------------------
# PromptiseAgent — the unified agent with opt-in capabilities
# ---------------------------------------------------------------------------


class PromptiseAgent:
    """The unified Promptise agent.

    Always returned by :func:`build_agent`.  Observability and memory
    are opt-in capabilities activated by constructor parameters — disabled
    features no-op or return sensible defaults, so callers never need to
    check what type they got back.

    .. code-block:: python

        # Simple — no observe, no memory
        agent = await build_agent(servers=..., model="openai:gpt-6.1-terra")
        result = await agent.ainvoke({"messages": [...]})
        await agent.shutdown()

        # With observability
        agent = await build_agent(..., observe=True)
        result = await agent.ainvoke({"messages": [...]})
        stats = agent.get_stats()
        agent.generate_report("report.html")
        await agent.shutdown()

        # With memory
        agent = await build_agent(..., memory=InMemoryProvider())
        result = await agent.ainvoke({"messages": [...]})  # auto-injects context
        await agent.shutdown()

    Attributes:
        collector: The :class:`ObservabilityCollector` holding recorded events,
            or ``None`` when observability is not enabled.
        provider: The :class:`~promptise.memory.MemoryProvider` instance,
            or ``None`` when memory is not enabled.
    """

    def __init__(
        self,
        inner: Runnable[Any, Any],
        *,
        # Observability (all optional — None = disabled)
        handler: Any | None = None,
        collector: Any | None = None,
        observe_config: Any | None = None,
        transporters: list[Any] | None = None,
        # Memory (all optional — None = disabled)
        memory_provider: Any | None = None,
        memory_max: int = 5,
        memory_min_score: float = 0.0,
        memory_timeout: float = 5.0,
        memory_auto_store: bool = False,
        # MCP lifecycle
        mcp_multi: Any | None = None,
        # Model identity (for prompt context)
        model_name: str | None = None,
        # Prompt framework integration
        prompt_config: Any | None = None,
        # Conversation persistence (optional)
        conversation_store: Any | None = None,
        conversation_max_messages: int = 0,
        # Tool optimization (semantic selection)
        tool_index: Any | None = None,
        tool_optimization: Any | None = None,
        tools: list[BaseTool] | None = None,
        # Security guardrails
        guardrails: Any | None = None,
        # Semantic cache
        cache: Any | None = None,
        # Human-in-the-loop approval
        approval: Any | None = None,
        # Event notifications
        event_notifier: Any | None = None,
    ) -> None:
        self._inner = inner

        # Observability
        self._handler = handler
        self.collector = collector
        self._observe_config = observe_config
        self._transporters: list[Any] = transporters or []

        # Memory
        self.provider = memory_provider
        self._memory_max = memory_max
        self._memory_min_score = memory_min_score
        self._memory_timeout = memory_timeout
        self._memory_auto_store = memory_auto_store
        # Auto-store writes that outlived memory_timeout and are still running.
        self._pending_memory_writes: set[asyncio.Task[Any]] = set()
        from .memory import _SharedScopeMonitor

        self._shared_memory_scope = _SharedScopeMonitor()

        # MCP lifecycle
        self._mcp_multi = mcp_multi

        # Model identity — stored explicitly so prompt context can
        # resolve the model name without digging into the LangGraph graph.
        self.model_name: str | None = model_name

        # Prompt framework — Prompt or PromptSuite for dynamic context
        self._prompt_config = prompt_config

        # Conversation persistence
        self._conversation_store = conversation_store
        self._conversation_max_messages = conversation_max_messages

        # Conversation flow (Layer 2): one flow per session or caller
        self._flows: FlowSessions | None = None

        # Tool optimization — semantic selection. The graph carries every tool;
        # each run installs a selector that narrows them per model call.
        self._tool_index = tool_index
        self._tool_selector: Any | None = None
        if tool_index is not None and tool_optimization is not None:
            from .tool_optimization import _ToolSelector

            self._tool_selector = _ToolSelector(tool_index, tool_optimization)
        # Every tool the agent can call: MCP-discovered, extra_tools, sandbox,
        # cross-agent and meta tools alike.
        self._tools: list[BaseTool] = list(tools or [])

        # Security guardrails (PromptiseSecurityScanner or Guard protocol)
        self._guardrails = guardrails

        # Semantic cache
        self._cache = cache
        # The FallbackChain behind the agent, if any (set by build_agent()):
        # the cache keys answers by the chain member that is serving.
        self._fallback_chain: Any | None = None

        # Human-in-the-loop approval
        self._approval = approval

        # Event notifications. The agent stops the notifier on shutdown()
        # unless something else (an AgentProcess, the runtime) owns it.
        self._event_notifier = event_notifier
        self._owns_event_notifier = True
        self._tool_event_handler: Any | None = None
        if event_notifier is not None:
            from .events import _ToolEventCallback

            self._tool_event_handler = _ToolEventCallback(event_notifier)

        # Invocation timeout (0 = no limit)
        self._max_invocation_time: float = 0

        # Adaptive strategy (learning from failure)
        self._strategy_manager: Any | None = None

        # Context Engine (opt-in unified assembly)
        self._context_engine: Any | None = None

        # Optional state attached post-construction by build_agent().
        self._raw_instructions: str = ""
        self._sandbox_session: Any | None = None
        self._sandbox_manager: Any | None = None

        # Federated workload identity (optional; set by build_agent()).
        # Exposed publicly so MCP tools and downstream calls can mint
        # authenticated headers via ``agent.identity.get_auth_header()``.
        self.identity: AgentIdentity | None = None

        # Resolved attribution id (the agent's identifier, computed once by
        # build_agent). Used to attribute event notifications to the agent.
        self._actor_id: str | None = None

        # The `promptise run` harness that instrumented this agent (set by
        # build_agent; told about shutdown).  Set here so __getattr__ does
        # not forward the lookup to the inner graph.
        self._run_harness: Any | None = None

        # Peer agents built for this agent (a .superagent team); shut down
        # with it.
        self._owned_agents: list[PromptiseAgent] = []

    def _with_tool_selection(self, config: dict[str, Any] | None) -> dict[str, Any] | None:
        """Install the semantic tool selector in this run's *config*.

        The engine calls it before every model call, so the offered tools
        follow the conversation step by step (see ``_ToolSelector``).
        """
        if self._tool_selector is None:
            return config
        from .engine.nodes import TOOL_SELECTOR_KEY

        config = dict(config) if config else {}
        config[TOOL_SELECTOR_KEY] = self._tool_selector
        return config

    def _actor(self) -> str | None:
        """Return the id to attribute the agent's events to.

        This is ``observer_agent_id`` when set, else the identity's
        resolved identifier (``agent_id`` or the IdP subject); an agent
        run by an ``AgentProcess`` uses the process name.  Without any of
        these it is the model name, as before.
        """
        return self._actor_id or self.model_name

    def _push_event_scope(self, session_id: str | None = None) -> contextvars.Token[Any] | None:
        """Attribute events emitted during this invocation to this agent.

        Call after :func:`_begin_invocation`: the events carry that
        invocation's id, the one approval gates see too.
        """
        if self._event_notifier is None:
            return None
        import secrets

        from .events import _push_scope

        invocation = _invocation_ctx_var.get()
        return _push_scope(
            agent_id=self._actor(),
            session_id=session_id or _session_ctx_var.get(),
            metadata={
                "model": self.model_name,
                "invocation_id": (
                    invocation.invocation_id if invocation is not None else secrets.token_hex(8)
                ),
            },
        )

    @staticmethod
    def _pop_event_scope(token: contextvars.Token[Any] | None) -> None:
        if token is not None:
            from .events import _scope_var

            _reset_context_var(_scope_var, token)

    def _with_callbacks(self, config: dict[str, Any] | None) -> dict[str, Any] | None:
        """Add the observability and tool-event callback handlers to *config*."""
        handlers = [h for h in (self._handler, self._tool_event_handler) if h is not None]
        return self._add_callback_handlers(config, handlers)

    @staticmethod
    def _add_callback_handlers(
        config: dict[str, Any] | None, handlers: list[Any]
    ) -> dict[str, Any] | None:
        """Return a copy of *config* whose ``callbacks`` also run *handlers*.

        ``callbacks`` may be a list or a ``CallbackManager`` (which is copied,
        never mutated).
        """
        if not handlers:
            return config
        config = dict(config) if config else {}
        callbacks = config.get("callbacks")
        if callbacks is not None and not isinstance(callbacks, list):
            # A CallbackManager: add ours to it (on a copy).
            manager = callbacks.copy()
            for handler in handlers:
                manager.add_handler(handler, inherit=True)
            config["callbacks"] = manager
        else:
            config["callbacks"] = [*(callbacks or []), *handlers]
        return config

    def _cache_model_id(self) -> str:
        """Model id the cache keys this request's answer under.

        For a :class:`FallbackChain` this is the member currently serving
        (the first one whose circuit is not open), so an answer from a
        fallback model is never served as the primary's.
        """
        if self._fallback_chain is not None:
            return str(self._fallback_chain.active_model)
        return self.model_name or ""

    def _add_cache_watcher(
        self, config: dict[str, Any] | None
    ) -> tuple[dict[str, Any] | None, Any]:
        """Add a :class:`~promptise.cache.ToolCallWatcher` to the run's callbacks.

        The watcher evicts the caller's cached answers as soon as a write
        tool runs.  Returns ``(config, watcher)``; ``watcher`` is ``None``
        without a cache, or for a custom cache that only implements
        ``check()`` / ``store()``.
        """
        if self._cache is None or not hasattr(self._cache, "is_write_tool"):
            return config, None  # no cache, or a custom one without the policy
        from .approval import _ApprovalToolWrapper
        from .cache import ToolCallWatcher, tool_annotations

        tools = self._tools
        annotations = {t.name: tool_annotations(t) for t in tools}
        gated = {t.name for t in tools if isinstance(t, _ApprovalToolWrapper)}
        watcher = ToolCallWatcher(self._cache, get_current_caller(), annotations, gated)
        return self._add_callback_handlers(config, [watcher]), watcher

    # -----------------------------------------------------------------
    # Core invocation methods
    # -----------------------------------------------------------------

    async def ainvoke(
        self,
        input: Any,
        config: dict[str, Any] | None = None,
        *,
        caller: CallerContext | None = None,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Invoke the agent asynchronously.

        Args:
            input: LangGraph-style input dict with ``messages``.
            config: LangGraph config dict (callbacks, etc.).
            session_id: Optional conversation ID.  With a conversation
                ``flow``, each session (per caller) keeps its own flow
                state.  :meth:`chat` passes its ``session_id`` here.
            caller: Optional :class:`CallerContext` with per-request
                identity.  When provided, ``user_id`` is used for
                conversation ownership and the full context is
                available to guardrails and observability.  When omitted,
                the ambient ``CallerContext`` (if one is already active in
                this task) is inherited, so cross-agent delegation keeps
                the original human principal: a peer invoked inside
                another agent's request scopes its cache, memory,
                guardrails, and conversations to the original user.

        When memory is enabled, relevant context is searched and injected
        as a ``SystemMessage`` before the inner graph runs.  When
        observability is enabled, a callback handler is attached to
        capture every LLM turn, tool call, and token count.

        The final answer's ``content`` is always a string.  When the model
        API returned content blocks (OpenAI's Responses API, Anthropic with
        extended thinking), their text is joined and the original blocks are
        kept under ``response_metadata["content_blocks"]`` of that message.
        """
        # Store caller in async-safe contextvar (not on instance — avoids
        # race conditions when multiple concurrent ainvoke() share one agent).
        # Inherit the ambient CallerContext when no explicit caller is given:
        # without this, a peer agent invoked mid-delegation would overwrite
        # the active context with None and the original user's identity would
        # be dropped at every cross-agent hop.
        if caller is None:
            caller = _caller_ctx_var.get()
        _ctx_token = _caller_ctx_var.set(caller)
        _inv_token = _begin_invocation(input)
        _scope_token = self._push_event_scope(session_id)
        # Observability: agent.input now, agent.output / agent.error when the
        # invocation ends.  Every event recorded in between is linked to it.
        _run = self._begin_run(input)
        try:
            output = await self._ainvoke_with_limits(input, config, session_id=session_id, **kwargs)
            # The answer's content is a string whichever API served it.
            output = _final_answer_as_text(output)
        except BaseException as exc:
            self._end_run(_run, error=exc)
            raise
        else:
            self._end_run(_run, output=output)
            return output
        finally:
            self._pop_event_scope(_scope_token)
            _invocation_ctx_var.reset(_inv_token)
            _caller_ctx_var.reset(_ctx_token)

    async def _ainvoke_with_limits(
        self,
        input: Any,
        config: dict[str, Any] | None = None,
        *,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Run :meth:`_ainvoke_inner` under ``max_invocation_time``, emitting error events."""
        try:
            # Enforce max_invocation_time if configured
            timeout = getattr(self, "_max_invocation_time", 0)
            if timeout and timeout > 0:
                from .approval import _DecisionTimeout, _wait_for_decision

                # Only the invocation deadline is reported as the timeout: a
                # TimeoutError raised inside the run (a tool, the model
                # client) propagates as that error.
                try:
                    return await _wait_for_decision(
                        self._ainvoke_inner(input, config, session_id=session_id, **kwargs),
                        timeout,
                    )
                except _DecisionTimeout:
                    self._emit_invocation_timeout(timeout)
                    raise TimeoutError(f"Agent invocation exceeded {timeout}s timeout") from None
            else:
                return await self._ainvoke_inner(input, config, session_id=session_id, **kwargs)
        except Exception as exc:
            # Emit invocation.error event on any unhandled exception
            if self._event_notifier is not None:
                from .events import emit_event

                emit_event(
                    self._event_notifier,
                    "invocation.error",
                    "error",
                    {"error": str(exc)[:200], "error_type": type(exc).__name__},
                    agent_id=self._actor(),
                )
            raise

    def _emit_invocation_timeout(self, timeout: float, *, streaming: bool = False) -> None:
        """Emit ``invocation.timeout`` for a run that passed ``max_invocation_time``."""
        if self._event_notifier is None:
            return
        from .events import emit_event

        data: dict[str, Any] = {"timeout_seconds": timeout}
        if streaming:
            data["streaming"] = True
        emit_event(
            self._event_notifier, "invocation.timeout", "error", data, agent_id=self._actor()
        )

    async def _bounded_stream(self, stream: AsyncGenerator[Any, None]) -> AsyncGenerator[Any, None]:
        """Iterate *stream* under ``max_invocation_time``, as :meth:`ainvoke` runs.

        When the deadline passes, the stream is cancelled (its ``finally``
        blocks run), ``invocation.timeout`` (and ``invocation.error``) is
        emitted and ``TimeoutError("Agent invocation exceeded Ns timeout")``
        is raised to the consumer.  A consumer that stops early closes
        *stream*; that is not a timeout.
        """
        timeout = getattr(self, "_max_invocation_time", 0)
        if not timeout or timeout <= 0:
            async with contextlib.aclosing(stream):
                async for item in stream:
                    yield item
            return

        from .approval import _DecisionTimeout

        deadline = _StreamDeadline(timeout)
        token = _stream_deadline_var.set(deadline)
        try:
            while True:
                try:
                    item = await deadline.next(stream)
                except StopAsyncIteration:
                    return
                except _DecisionTimeout:
                    error = deadline.error()
                    self._emit_invocation_timeout(timeout, streaming=True)
                    if self._event_notifier is not None:
                        from .events import emit_event

                        emit_event(
                            self._event_notifier,
                            "invocation.error",
                            "error",
                            {"error": str(error), "error_type": "TimeoutError", "streaming": True},
                            agent_id=self._actor(),
                        )
                    raise error from None
                yield item
        finally:
            await stream.aclose()
            _reset_context_var(_stream_deadline_var, token)

    async def _assemble_with_engine(
        self,
        engine: Any,
        input: dict[str, Any],
        config: dict[str, Any] | None,
        user_text: str,
        memory_results: list[Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Build this call's input with the :class:`ContextEngine`.

        The engine's layers (your ``add_layer`` content, memory, strategies,
        conversation history) go in as system messages, budgeted.  The
        input's own system messages and the current question pass through
        unchanged.  The instructions and tool definitions count toward the
        budget but are not sent twice (the graph sends them).  The budget
        left over becomes the token budget for compacting the tool loop,
        so the engine keeps bounding the context on every model call.
        Registered layers are never modified.
        """
        from langchain_core.messages import AIMessage as _AI
        from langchain_core.messages import HumanMessage as _HM
        from langchain_core.messages import SystemMessage as _SM

        from .context_engine import conversation_line
        from .engine.compaction import ContextCompaction, normalize_messages, split_input

        messages = normalize_messages(input.get("messages", []))
        question, head = split_input(messages)
        history_lines: list[str] = []
        for msg in head:
            text = msg.content if isinstance(msg.content, str) else str(msg.content or "")
            if msg is question or not text:
                continue
            # conversation_line keeps each message one message: a line of user
            # or tool text that starts with "System:" must not become one.
            if isinstance(msg, _HM):
                history_lines.append(conversation_line("User", text))
            elif isinstance(msg, _AI):
                history_lines.append(conversation_line("Assistant", text))

        # Layers this agent fills are overridden for this call only, so
        # nothing carries over between calls and add_layer content persists.
        turn: dict[str, str] = {
            "identity": self._raw_instructions or "",
            "tools": _tool_definitions_text(self._tools),
            "user_message": user_text,
            "conversation": "\n".join(history_lines),
        }
        if memory_results:
            from .memory import _format_memory_context

            turn["memory"] = _format_memory_context(memory_results)
        if self._strategy_manager is not None and user_text:
            try:
                strategies = await self._strategy_manager.get_relevant_strategies(user_text)
                if strategies:
                    turn["strategies"] = self._strategy_manager.format_strategy_block(strategies)
            except Exception:
                logger.debug("Strategy lookup failed, continuing", exc_info=True)

        # An engine built with auto_register_builtins=False may lack some of
        # these layers: skip them rather than fail the call.
        registered = {info["name"] for info in engine.get_layer_info()}
        turn = {name: text for name, text in turn.items() if name in registered}
        assembled = engine.assemble(turn, budget_only=("identity", "tools", "user_message"))

        # [input system messages] [engine layers] [budgeted history]
        # [current question, as given] [anything the input had after it]
        rebuilt: list[Any] = [m for m in head if isinstance(m, _SM)]
        rebuilt.extend(normalize_messages(assembled))
        if "conversation" not in registered:
            # No layer to budget the history in: pass it through unchanged.
            rebuilt.extend(m for m in head if m is not question and not isinstance(m, _SM))
        if question is not None:
            rebuilt.append(question)
            rebuilt.extend(messages[len(head) :])
        elif user_text:
            rebuilt.append(_HM(content=user_text))

        # Budget the tool loop: what the window has left after the parts
        # the graph sends itself (instructions, tool definitions).
        report = engine.last_report
        fixed = sum(
            layer["tokens"]
            for layer in (report.layers if report is not None else [])
            if layer["name"] in ("identity", "tools")
        )
        base = getattr(self._inner, "compaction", None) or ContextCompaction()
        config = dict(config) if config else {}
        config["_engine_compaction"] = base.with_budget(
            max(1, engine.budget - fixed), engine.count_tokens
        )
        return {**input, "messages": rebuilt}, config

    async def _ainvoke_inner(
        self,
        input: Any,
        config: dict[str, Any] | None = None,
        *,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Inner implementation — runs with CallerContext in contextvar."""
        # Defensive copy — prevents mutation of caller's input dict
        # when multiple concurrent ainvoke() calls share the same input
        if isinstance(input, dict):
            input = {**input}
            if "messages" in input:
                input["messages"] = list(input["messages"])

        _cache_query: str = ""
        _ctx_fp: str = ""
        _inst_hash: str = ""
        _cache_model: str = ""
        _cache_input = list(input.get("messages", [])) if isinstance(input, dict) else []
        _start_time = time.perf_counter()

        # Emit invocation.start event
        if self._event_notifier is not None:
            from .events import emit_event

            emit_event(
                self._event_notifier,
                "invocation.start",
                "info",
                {"model": self.model_name},
                agent_id=self._actor(),
            )

        # Step 0: Guardrails — scan input BEFORE anything else.  The guard
        # may rewrite the user's message (redact_input); everything below
        # sees the rewritten input.
        _input_sink: list[str] | None = kwargs.pop("_promptise_input_sink", None)
        if self._guardrails is not None:
            try:
                input = await self._guard_input(input)
            except Exception as guard_exc:
                if self._event_notifier is not None:
                    from .events import emit_event

                    emit_event(
                        self._event_notifier,
                        "guardrail.blocked",
                        "warning",
                        _guardrail_block_data("input", guard_exc),
                    )
                raise  # Re-raise — don't swallow the violation
            if _input_sink is not None:
                from .memory import _extract_user_text as _ext

                _input_sink.append(_ext(input))

        # ── Context Engine path (opt-in) ──
        # When a ContextEngine is configured, it replaces the ad-hoc
        # injection steps (memory, strategy, prompt blocks, flow).
        # The engine populates layers, assembles with token budgeting,
        # and the result replaces the input messages.
        _engine_active = self._context_engine is not None

        # Extract user text (always — needed for cache, strategies, tool optimization)
        from .memory import _extract_user_text

        user_text = _extract_user_text(input) if input else ""

        # Step 0.5: Guards of a Prompt used as instructions check the user message
        if self._prompt_config is not None and user_text:
            checked_text = await self._check_prompt_input(user_text)
            if checked_text != user_text:
                input = _replace_last_user_text(input, checked_text)
                user_text = checked_text

        # Step 1: Memory — search (always, for cache fingerprint) and inject (legacy only)
        _memory_results: list[Any] = []
        if self.provider is not None:
            from .memory import _format_memory_context, _inject_memory_into_messages

            _memory_results = await self._search_memory(user_text)
            if _memory_results and not _engine_active:
                context = _format_memory_context(_memory_results)
                input = _inject_memory_into_messages(input, context)

        # Step 1.1: Adaptive strategy — inject learned strategies (legacy path only)
        if not _engine_active:
            input = await self._inject_strategies(input, user_text)

        # ── Context Engine assembly (when active, replaces ad-hoc injection) ──
        if _engine_active and isinstance(input, dict):
            assert self._context_engine is not None  # narrowed by _engine_active
            input, config = await self._assemble_with_engine(
                self._context_engine, input, config, user_text, _memory_results
            )

        # Step 1.4: Conversation flow — evolve system prompt (legacy path only).
        # Before the cache check, so a cache hit still advances the flow and a
        # reply cached under another phase's prompt is not served.
        _flow_text = ""
        if self._flows is not None and not _engine_active:
            input, _flow_text = await self._inject_flow_context(input, session_id)

        # Step 1.5: Cache check — AFTER memory so fingerprint includes memory content.
        # Requests with earlier turns are only cached with cache_multi_turn=True.
        _allows = getattr(self._cache, "allows_conversation", None)
        if self._cache is not None and (_allows is None or _allows(_cache_input)):
            try:
                from .cache import compute_context_fingerprint, compute_instruction_hash

                if not _cache_query:
                    from .memory import _extract_user_text as _ext_cache

                    _cache_query = _ext_cache(input)

                if _cache_query:
                    _messages = input.get("messages", []) if isinstance(input, dict) else []
                    _instructions = getattr(self, "_raw_instructions", None)
                    if _flow_text:
                        _instructions = f"{_flow_text}\n\n{_instructions or ''}"
                    _inst_hash = compute_instruction_hash(_instructions)
                    _ctx_fp = compute_context_fingerprint(
                        memory_results=_memory_results,
                        conversation_length=len(_messages),
                        instruction_hash=_inst_hash,
                        history=_messages[:-1],
                    )
                    _cache_model = self._cache_model_id()
                    cached = await self._cache.check(
                        _cache_query,
                        context_fingerprint=_ctx_fp,
                        caller=get_current_caller(),
                        model_id=_cache_model,
                        instruction_hash=_inst_hash,
                    )
                    if cached is not None:
                        # Record cache hit in observability
                        if self.collector is not None and self._observing():
                            from .observability import TimelineEventType, get_current_run

                            _hit_run = get_current_run()
                            if _hit_run is not None:
                                _hit_run.cache_hit = True
                            self.collector.record(
                                TimelineEventType.CACHE_HIT,
                                agent_id=self._observed_agent_id(),
                                details="Cache hit (semantically similar request)",
                                metadata={
                                    "scope": cached.scope_key,
                                    "ttl": cached.ttl,
                                    "similarity": round(cached.similarity or 0.0, 4),
                                    "age_seconds": round(cached.age, 1),
                                },
                            )
                        # This request's messages plus the cached answer -- not
                        # the messages of the request that stored it.
                        from .cache import replay_output

                        output = replay_output(
                            input.get("messages", []) if isinstance(input, dict) else [],
                            cached.output,
                        )
                        # Output guardrails ALWAYS run on cached responses
                        if self._guardrails is not None:
                            response_text = _extract_response_text(output)
                            if response_text:
                                checked = await self._guardrails.check_output(response_text)
                                if isinstance(checked, str) and checked != response_text:
                                    output = self._replace_response_text(output, checked)
                        if self._prompt_config is not None:
                            output = await self._check_prompt_output(output)
                        return output
                    else:
                        # Record cache miss
                        if self.collector is not None and self._observing():
                            from .observability import TimelineEventType

                            self.collector.record(
                                TimelineEventType.CACHE_MISS,
                                agent_id=self._observed_agent_id(),
                                details="Cache miss",
                            )
            except Exception:
                # Cache errors never crash the agent — graceful degradation
                logger.warning("Cache check failed, continuing without cache", exc_info=True)

        # Step 1.5: A Prompt as instructions — render it for this request
        # (context providers included).  The graph has no copy of it.
        if self._prompt_config is not None:
            input = await self._inject_prompt_context(input, user_text)

        # Step 1.8: Semantic tool selection — offer each model call only the
        # tools relevant to the recent conversation (re-evaluated every step).
        config = self._with_tool_selection(config)

        # Step 2: Observability and tool events — inject callback handlers
        config = self._with_callbacks(config)
        config, _cache_watcher = self._add_cache_watcher(config)

        # Step 2.5: Adaptive strategy — collect this invocation's failed tool
        # calls (independent of observability, never shared across calls)
        config, _failure_recorder = self._attach_failure_recorder(config)

        # Step 3: Delegate to inner graph
        try:
            output = await self._inner.ainvoke(
                input, config=cast("RunnableConfig | None", config), **kwargs
            )
        except Exception:
            await self._record_tool_failures(_failure_recorder)
            raise

        # Step 3.5: Guardrails — scan output BEFORE returning
        if self._guardrails is not None:
            response_text = _extract_response_text(output)
            if response_text:
                checked = await self._guardrails.check_output(response_text)
                # If check_output returns redacted text, update the output
                if isinstance(checked, str) and checked != response_text:
                    output = self._replace_response_text(output, checked)
                    # Emit guardrail.redacted event
                    if self._event_notifier is not None:
                        from .events import emit_event

                        emit_event(
                            self._event_notifier,
                            "guardrail.redacted",
                            "info",
                            {"direction": "output"},
                        )

        # Step 3.6: Guards of a Prompt used as instructions check the reply
        if self._prompt_config is not None:
            output = await self._check_prompt_output(output)

        # Step 3.75: Store in cache AFTER guardrails (store post-redacted output).
        # Turns that called a write tool are never stored (replaying them would
        # skip the write); other tool turns only with cache_tool_turns=True.
        if self._cache is not None:
            try:
                from .cache import answer_messages, served_model, turn_tool_calls

                _tools_used = turn_tool_calls(output)
                if _cache_watcher is not None:
                    _storable = await _cache_watcher.settle(_tools_used)
                else:
                    # A custom cache without SemanticCache's policy: never
                    # store a turn that called a tool.
                    _storable = not _tools_used
                _store_kwargs: dict[str, Any] = {}
                if _cache_watcher is not None:
                    _store_kwargs["write_generation"] = _cache_watcher.write_generation
                _answer = answer_messages(output)
                _resp = _extract_response_text(output) if _cache_query and _storable else ""
                if _resp and _answer:
                    await self._cache.store(
                        _cache_query,
                        _resp,
                        # Only the answer: the asker's messages, injected
                        # context and tool results stay with this request.
                        {"messages": _answer},
                        context_fingerprint=_ctx_fp,
                        caller=get_current_caller(),
                        # The model that actually answered (a FallbackChain may
                        # have fallen back), not the one configured at build.
                        model_id=served_model(output) or _cache_model,
                        instruction_hash=_inst_hash,
                        tools_used=_tools_used,
                        **_store_kwargs,
                    )
                    if self.collector is not None and self._observing():
                        from .observability import TimelineEventType

                        self.collector.record(
                            TimelineEventType.CACHE_STORE,
                            agent_id=self._observed_agent_id(),
                            details="Cached response",
                        )
            except Exception:
                logger.warning("Cache store failed", exc_info=True)

        # Step 4: Memory — auto-store exchange
        if self.provider is not None and user_text:
            await self._maybe_store(user_text, output)

        # Step 4.5: Adaptive strategy — record failures from this invocation
        await self._record_tool_failures(_failure_recorder)

        # Emit invocation.complete event
        if self._event_notifier is not None:
            from .events import emit_event

            emit_event(
                self._event_notifier,
                "invocation.complete",
                "info",
                {"duration_ms": round((time.perf_counter() - _start_time) * 1000, 1)},
                agent_id=self._actor(),
            )

        return output

    def invoke(
        self,
        input: Any,
        config: dict[str, Any] | None = None,
        *,
        caller: CallerContext | None = None,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Invoke the agent synchronously.

        Memory injection requires async I/O.  When a running event loop
        is detected (e.g. inside Jupyter), memory injection is skipped
        for the sync path — use :meth:`ainvoke` instead.
        """
        # Always run through ainvoke to ensure guardrails, cache, memory,
        # and all other features are applied — even from sync callers.
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # Already inside an async event loop (Jupyter, FastAPI, etc.).
            # Run ainvoke in a separate thread to avoid blocking the loop.
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(
                    asyncio.run,
                    self.ainvoke(
                        input, config=config, caller=caller, session_id=session_id, **kwargs
                    ),
                )
                return future.result()
        else:
            return asyncio.run(
                self.ainvoke(input, config=config, caller=caller, session_id=session_id, **kwargs)
            )

    async def astream(
        self,
        input: Any,
        config: dict[str, Any] | None = None,
        *,
        caller: CallerContext | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        """Stream the agent's run, one chunk per step of its graph.

        Each chunk is ``{"messages": [...]}``: the conversation once a node
        of the agent's graph has finished (LangGraph's
        ``stream_mode="values"``).  The last chunk is what :meth:`ainvoke`
        returns.  Input guardrails run first (a violation raises), an answer
        is checked by the output guardrails before its chunk is yielded,
        and memory and observability work as in :meth:`ainvoke`.  The
        semantic cache is not consulted.

        ``max_invocation_time`` covers the whole stream, as in
        :meth:`ainvoke`: when it passes, the stream stops and
        ``TimeoutError`` is raised.

        For token-by-token output and tool activity, use
        :meth:`astream_with_tools`.

        Args:
            input: Agent input (same format as ``ainvoke``).
            config: LangChain config dict (callbacks, etc.).
            caller: Optional :class:`CallerContext` for per-request identity.
                When omitted, the ambient caller is inherited, as in
                :meth:`ainvoke`.
        """
        if caller is None:
            caller = _caller_ctx_var.get()
        _ctx_token = _caller_ctx_var.set(caller)
        _inv_token = _begin_invocation(input)
        _scope_token = self._push_event_scope()
        _run = self._begin_run(input)
        _run_error: BaseException | None = None
        try:
            # max_invocation_time covers the whole stream, as in ainvoke().
            chunks = self._bounded_stream(self._astream_inner(input, config, **kwargs))
            async with contextlib.aclosing(chunks):
                async for chunk in chunks:
                    yield chunk
        except BaseException as exc:
            # A consumer that stops iterating early is not an agent error.
            if not isinstance(exc, GeneratorExit):
                _run_error = exc
            raise
        finally:
            # astream() yields raw graph chunks; the final text is not known here.
            self._end_run(_run, output=None, error=_run_error)
            self._pop_event_scope(_scope_token)
            _reset_context_var(_invocation_ctx_var, _inv_token)
            _reset_context_var(_caller_ctx_var, _ctx_token)

    async def _astream_inner(
        self,
        input: Any,
        config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[Any, None]:
        """Inner stream — runs with CallerContext in contextvar."""
        from .memory import _extract_user_text

        # Defensive copy — never mutate the caller's input dict
        if isinstance(input, dict):
            input = {**input}
            if "messages" in input:
                input["messages"] = list(input["messages"])

        # Step 0: Input guardrails — scan (and maybe rewrite) the user's
        # message before anything else; a violation raises.
        if self._guardrails is not None:
            try:
                input = await self._guard_input(input)
            except Exception as guard_exc:
                if self._event_notifier is not None:
                    from .events import emit_event

                    emit_event(
                        self._event_notifier,
                        "guardrail.blocked",
                        "warning",
                        _guardrail_block_data("input", guard_exc),
                    )
                raise

        user_text = _extract_user_text(input) if input else ""

        # Step 0.5: Guards of a Prompt used as instructions check the user
        # message, as in ainvoke and astream_with_tools.
        if self._prompt_config is not None and user_text:
            checked_text = await self._check_prompt_input(user_text)
            if checked_text != user_text:
                input = _replace_last_user_text(input, checked_text)
                user_text = checked_text

        # Step 1: Memory — search and inject context
        if self.provider is not None:
            from .memory import _format_memory_context, _inject_memory_into_messages

            results = await self._search_memory(user_text)
            if results:
                context = _format_memory_context(results)
                input = _inject_memory_into_messages(input, context)

        # Step 1.1: Adaptive strategy — inject learned strategies
        input = await self._inject_strategies(input, user_text)

        # Step 1.5: A Prompt as instructions — render it for this request
        if self._prompt_config is not None:
            input = await self._inject_prompt_context(input, user_text)

        config = self._with_tool_selection(config)

        # Step 2: Observability and tool events — inject callback handlers
        config = self._with_callbacks(config)
        config, _ = self._add_cache_watcher(config)

        # Step 2.5: Adaptive strategy — collect this run's failed tool calls
        config, _failure_recorder = self._attach_failure_recorder(config)

        # Step 3: Delegate to inner graph
        last_chunk: Any = None
        try:
            async for chunk in self._inner.astream(
                input, config=cast("RunnableConfig | None", config), **kwargs
            ):
                if self._guardrails is not None:
                    chunk = await self._guard_answer_chunk(chunk)
                if self._prompt_config is not None:
                    chunk = await self._prompt_guard_answer_chunk(chunk)
                last_chunk = chunk
                yield chunk
        finally:
            # Step 3.5: Adaptive strategy — record failures, also when the
            # run failed or the consumer stopped reading.
            await self._record_tool_failures(_failure_recorder)

        # Step 4: Memory — auto-store the exchange
        if self.provider is not None and user_text and last_chunk is not None:
            await self._maybe_store(user_text, last_chunk)

    async def _prompt_guard_answer_chunk(self, chunk: Any) -> Any:
        """Run the instruction Prompt's output guards on a chunk that ends in an answer.

        Like :meth:`_guard_answer_chunk`: a guard that raises stops the
        stream before the answer is yielded, and a rewrite replaces the
        message in the yielded chunk only.
        """
        guards = self._prompt_guards("output")
        messages = chunk.get("messages") if isinstance(chunk, dict) else None
        if not guards or not messages or not isinstance(messages, list):
            return chunk
        last = messages[-1]
        if getattr(last, "type", None) != "ai" or getattr(last, "tool_calls", None):
            return chunk
        text = _extract_response_text({"messages": [last]})
        if not text:
            return chunk
        checked: Any = text
        for guard in guards:
            checked = await guard.check_output(checked)
        if not isinstance(checked, str) or checked == text or not hasattr(last, "model_copy"):
            return chunk
        return {**chunk, "messages": [*messages[:-1], last.model_copy(update={"content": checked})]}

    async def _guard_answer_chunk(self, chunk: Any) -> Any:
        """Run the output guardrails on a stream chunk that ends in an answer.

        A chunk ends in an answer when its last message is an AI message
        without tool calls -- the text :meth:`ainvoke` would check.  A
        redaction replaces that message in the yielded chunk only (the
        graph's own messages are not mutated); a violation raises.
        """
        assert self._guardrails is not None
        messages = chunk.get("messages") if isinstance(chunk, dict) else None
        if not messages or not isinstance(messages, list):
            return chunk
        last = messages[-1]
        if getattr(last, "type", None) != "ai" or getattr(last, "tool_calls", None):
            return chunk
        text = _extract_response_text({"messages": [last]})
        if not text:
            return chunk
        checked = await self._guardrails.check_output(text)
        if not isinstance(checked, str) or checked == text:
            return chunk
        if self._event_notifier is not None:
            from .events import emit_event

            emit_event(
                self._event_notifier,
                "guardrail.redacted",
                "info",
                {"direction": "output", "streaming": True},
            )
        return {**chunk, "messages": [*messages[:-1], last.model_copy(update={"content": checked})]}

    async def astream_with_tools(
        self,
        input: Any,
        config: dict[str, Any] | None = None,
        *,
        caller: CallerContext | None = None,
        include_arguments: bool = True,
        tool_display_names: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        """Stream agent execution with tool visibility.

        Yields structured :class:`StreamEvent` objects that show the
        complete agent reasoning process: tool calls, their results,
        LLM tokens, and the final response.

        Args:
            input: Agent input (same format as ``ainvoke``).
            config: LangChain config dict.
            caller: Per-request identity for multi-user.  When omitted, the
                ambient caller is inherited, as in :meth:`ainvoke`.
            include_arguments: Include tool arguments in events.
            tool_display_names: Custom display names for tools.

        ``max_invocation_time`` covers the whole stream, as in
        :meth:`ainvoke`: when it passes, the stream stops and
        ``TimeoutError`` is raised.

        Yields:
            :class:`ToolStartEvent`, :class:`ToolEndEvent`,
            :class:`TokenEvent`, :class:`DoneEvent`, or
            :class:`ErrorEvent`.

        Example::

            async for event in agent.astream_with_tools(input, caller=caller):
                if event.type == "tool_start":
                    print(f"🔧 {event.tool_display_name}...")
                elif event.type == "token":
                    print(event.text, end="", flush=True)
        """
        # max_invocation_time covers the whole stream, as in ainvoke().
        events = self._bounded_stream(
            self._astream_with_tools_run(
                input,
                config,
                caller=caller,
                include_arguments=include_arguments,
                tool_display_names=tool_display_names,
                **kwargs,
            )
        )
        async with contextlib.aclosing(events):
            async for event in events:
                yield event

    async def _astream_with_tools_run(
        self,
        input: Any,
        config: dict[str, Any] | None = None,
        *,
        caller: CallerContext | None = None,
        include_arguments: bool = True,
        tool_display_names: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[Any, None]:
        """The run behind :meth:`astream_with_tools`."""
        from .streaming import (
            DoneEvent,
            ErrorEvent,
            TokenEvent,
            ToolEndEvent,
            ToolStartEvent,
        )
        from .streaming import (
            content_text as _content_text,
        )
        from .streaming import (
            redact_tool_args as _redact_args,
        )
        from .streaming import (
            tool_display_name as _display_name,
        )
        from .streaming import (
            tool_error_summary as _error_summary,
        )
        from .streaming import (
            tool_summary as _summary,
        )

        # Inherit the ambient CallerContext when none is given, as ainvoke() does.
        if caller is None:
            caller = _caller_ctx_var.get()
        _ctx_token = _caller_ctx_var.set(caller)
        _inv_token = _begin_invocation(input)
        _scope_token = self._push_event_scope()
        _start = time.perf_counter()
        _cumulative = ""
        # The final answer: the text of the last model call (its run_id).
        _answer = ""
        _answer_run: Any = None
        _tool_counter = 0
        _tool_starts: dict[str, tuple[float, int]] = {}
        _all_tool_calls: list[dict[str, Any]] = []
        _run = self._begin_run(input)
        _run_error: BaseException | None = None
        _run_output = ""

        try:
            # Emit invocation.start event notification
            if self._event_notifier is not None:
                from .events import emit_event

                emit_event(
                    self._event_notifier,
                    "invocation.start",
                    "info",
                    {"model": self.model_name, "streaming": True},
                    agent_id=self._actor(),
                )

            # Step 0: Input guardrails (may rewrite the user's message)
            if self._guardrails is not None:
                try:
                    input = await self._guard_input(input)
                except Exception as guard_in_exc:
                    _run_error = guard_in_exc
                    if self._event_notifier is not None:
                        from .events import emit_event

                        emit_event(
                            self._event_notifier,
                            "guardrail.blocked",
                            "warning",
                            _guardrail_block_data("input", guard_in_exc, streaming=True),
                        )
                    yield ErrorEvent(
                        message="Input blocked by safety policy.",
                        recoverable=False,
                    )
                    return

            # Step 0.5: Guards of a Prompt used as instructions
            if self._prompt_config is not None:
                from .memory import _extract_user_text as _ext_prompt

                prompt_text = _ext_prompt(input)
                if prompt_text:
                    try:
                        checked_text = await self._check_prompt_input(prompt_text)
                    except Exception as prompt_guard_exc:
                        _run_error = prompt_guard_exc
                        yield ErrorEvent(
                            message="Input blocked by prompt guard.",
                            recoverable=False,
                        )
                        return
                    if checked_text != prompt_text:
                        input = _replace_last_user_text(input, checked_text)

            # Step 1: Memory injection
            from .memory import _extract_user_text as _ext_stream

            _stream_user_text = _ext_stream(input) if input else ""
            if self.provider is not None:
                from .memory import (
                    _format_memory_context,
                    _inject_memory_into_messages,
                )

                user_text = _stream_user_text
                results = await self._search_memory(user_text)
                if results:
                    context = _format_memory_context(results)
                    input = _inject_memory_into_messages(input, context)

            # Step 1.1: Adaptive strategy — inject learned strategies
            if self._strategy_manager is not None:
                from .memory import _extract_user_text as _ext_strategy

                input = await self._inject_strategies(input, _ext_strategy(input))

            # Step 1.5: A Prompt as instructions — render it for this request
            if self._prompt_config is not None:
                input = await self._inject_prompt_context(input, _ext_stream(input))

            config = self._with_tool_selection(config)

            # Step 2: Inject callback handlers (observability, tool events)
            config = self._with_callbacks(config)
            config, _ = self._add_cache_watcher(config)

            # Step 2.5: Adaptive strategy — collect this run's failed tool calls
            config, _failure_recorder = self._attach_failure_recorder(config)

            # Step 3: Stream the engine's events
            try:
                async for event in self._inner.astream_events(
                    input, config=cast("RunnableConfig | None", config), version="v2", **kwargs
                ):
                    etype = event.get("event", "")

                    if etype == "on_tool_start":
                        tool_name = event.get("name", "unknown")
                        run_id = event.get("run_id", "")
                        args: dict[str, Any] = event.get("data", {}).get("input", {})
                        if isinstance(args, str):
                            args = {"input": args}
                        if include_arguments and self._guardrails is not None:
                            args = await _redact_args(args, self._guardrails)
                        elif not include_arguments:
                            args = {}
                        # The engine keeps a tool call's run_id on its start and
                        # end events, so the end finds its start time and index
                        # even when parallel calls finish out of order.
                        _tool_starts[run_id] = (time.perf_counter(), _tool_counter)
                        # Text before a tool call is not the answer.
                        _answer, _answer_run = "", None
                        yield ToolStartEvent(
                            tool_name=tool_name,
                            tool_display_name=_display_name(tool_name, tool_display_names),
                            arguments=args if include_arguments else {},
                            tool_index=_tool_counter,
                        )
                        _tool_counter += 1

                    elif etype in ("on_tool_end", "on_tool_error"):
                        tool_name = event.get("name", "unknown")
                        run_id = event.get("run_id", "")
                        data = event.get("data", {})
                        start_t, idx = _tool_starts.pop(run_id, (time.perf_counter(), -1))
                        if idx < 0:  # an end without a start: give it its own index
                            idx = _tool_counter
                            _tool_counter += 1
                        duration_ms = data.get("duration_ms")
                        if not isinstance(duration_ms, (int, float)):
                            duration_ms = (time.perf_counter() - start_t) * 1000
                        output = data.get("output", "")
                        result_str = output if isinstance(output, str) else _content_text(output)
                        if etype == "on_tool_error":
                            # The tool raised; its exception text is not exposed.
                            success, summary = False, "Tool call failed"
                        elif data.get("status") == "error":
                            # The tool reported an error (an MCP ToolError).
                            success, summary = False, _error_summary(result_str)
                        else:
                            success, summary = True, _summary(result_str)
                        yield ToolEndEvent(
                            tool_name=tool_name,
                            tool_summary=summary,
                            duration_ms=round(duration_ms, 1),
                            success=success,
                            tool_index=idx,
                            reused=bool(data.get("reused")),
                        )
                        _all_tool_calls.append(
                            {"name": tool_name, "summary": summary, "success": success}
                        )

                    elif etype == "on_chat_model_stream":
                        data = event.get("data", {})
                        chunk = data.get("chunk")
                        text = _content_text(getattr(chunk, "content", None))
                        if text:
                            # The answer is the last model call's text: a new
                            # call (new run_id) starts it over.
                            llm_run = data.get("run_id") or event.get("run_id")
                            if llm_run != _answer_run:
                                _answer_run, _answer = llm_run, ""
                            _answer += text
                            _cumulative += text
                            yield TokenEvent(
                                text=text,
                                cumulative_text=_cumulative,
                            )

            except Exception as exc:
                _run_error = exc
                # The consumer only gets a generic ErrorEvent, so this log
                # line is where the cause of the failure is reported.
                self._log_stream_failure(exc)
                yield ErrorEvent(
                    message="An error occurred during processing.",
                    recoverable=False,
                )
                if self._event_notifier is not None:
                    from .events import emit_event

                    emit_event(
                        self._event_notifier,
                        "invocation.error",
                        "error",
                        {"error": type(exc).__name__, "streaming": True},
                        agent_id=self._actor(),
                    )
                return
            finally:
                # Adaptive strategy: record failures, also when the run
                # failed or the consumer stopped reading.
                await self._record_tool_failures(_failure_recorder)

            # Step 4: Output guardrails on the final answer
            final_response = _answer
            if self._guardrails is not None and final_response:
                try:
                    checked = await self._guardrails.check_output(final_response)
                    if isinstance(checked, str) and checked != final_response:
                        final_response = checked
                        if self._event_notifier is not None:
                            from .events import emit_event

                            emit_event(
                                self._event_notifier,
                                "guardrail.redacted",
                                "info",
                                {"direction": "output", "streaming": True},
                            )
                except Exception as guard_exc:
                    # A violation, or a guard that failed: either way don't
                    # serve an unchecked response.  Same as ainvoke(), where
                    # the exception propagates.
                    _run_error = guard_exc
                    if "Violation" not in type(guard_exc).__name__:
                        logger.error("Output guardrail error in stream: %s", guard_exc)
                    if self._event_notifier is not None:
                        from .events import emit_event

                        emit_event(
                            self._event_notifier,
                            "guardrail.blocked",
                            "warning",
                            _guardrail_block_data("output", guard_exc, streaming=True),
                        )
                    yield ErrorEvent(
                        message="Output blocked by safety policy.",
                        recoverable=False,
                    )
                    return

            if self._prompt_config is not None and final_response:
                checked_output: Any = final_response
                try:
                    for g in self._prompt_guards("output"):
                        checked_output = await g.check_output(checked_output)
                except Exception as prompt_guard_exc:
                    _run_error = prompt_guard_exc
                    yield ErrorEvent(
                        message="Output blocked by prompt guard.",
                        recoverable=False,
                    )
                    return
                if isinstance(checked_output, str):
                    final_response = checked_output

            # Step 5: Memory auto-store (same rules as ainvoke: only when
            # memory_auto_store is on, scoped to the caller, and the
            # post-guardrail text, never the unredacted stream)
            if self.provider is not None and final_response and _stream_user_text:
                await self._maybe_store(_stream_user_text, final_response)

            # Step 6: Yield done event
            _run_output = final_response
            duration = round((time.perf_counter() - _start) * 1000, 1)
            yield DoneEvent(
                full_response=final_response,
                tool_calls=_all_tool_calls,
                duration_ms=duration,
                cache_hit=False,
            )

            # Emit invocation.complete
            if self._event_notifier is not None:
                from .events import emit_event

                emit_event(
                    self._event_notifier,
                    "invocation.complete",
                    "info",
                    {"duration_ms": duration, "streaming": True},
                    agent_id=self._actor(),
                )

        except BaseException as exc:
            # A consumer that stops iterating early is not an agent error.
            if not isinstance(exc, GeneratorExit):
                _run_error = _stream_run_error(exc)
            raise
        finally:
            self._end_run(_run, output=_run_output, error=_run_error)
            self._pop_event_scope(_scope_token)
            _reset_context_var(_invocation_ctx_var, _inv_token)
            _reset_context_var(_caller_ctx_var, _ctx_token)

    def _log_stream_failure(self, exc: BaseException) -> None:
        """Log a streamed run's failure as one ERROR line.

        :meth:`astream_with_tools` turns a failure into a generic
        :class:`~promptise.streaming.ErrorEvent`, so the cause is logged
        here, at the level the engine logs a failed run.  The message is
        scrubbed with the observability redaction (API keys, tokens, URL
        credentials, card numbers, emails) and truncated; a guardrail
        violation is summarised, never quoted.
        """
        try:
            from .guardrails import GuardrailViolation
            from .observability import redact_sensitive

            if isinstance(exc, GuardrailViolation):
                message = (
                    f"Guardrail violation ({exc.direction}): "
                    f"{len(exc.report.blocked)} blocked finding(s)"
                )
            else:
                message = redact_sensitive({"error": str(exc)[:500]})["error"]
            invocation = _invocation_ctx_var.get()
            logger.error(
                "Streamed run failed: %s: %s (agent=%s, session=%s, invocation=%s)",
                type(exc).__name__,
                message,
                self._actor(),
                _session_ctx_var.get(),
                invocation.invocation_id if invocation is not None else None,
            )
        except Exception:
            # Logging must never break the stream's error handling.
            logger.debug("Could not log a streamed run's failure", exc_info=True)

    # -----------------------------------------------------------------
    # Lifecycle
    # -----------------------------------------------------------------

    async def shutdown(self) -> None:
        """Flush transporters, close MCP connections, and release resources.

        Always safe to call — no-ops for features that are not enabled.
        Call this when the agent is no longer needed.
        """
        # Close persistent MCP connections.
        # Catch BaseException (not just Exception) because the MCP SDK's
        # Streamable HTTP transport can raise asyncio.CancelledError
        # (a BaseException) via anyio cancel scopes during cleanup.
        if self._mcp_multi is not None:
            try:
                await self._mcp_multi.__aexit__(None, None, None)
            except BaseException:
                logger.debug("MCP cleanup error during shutdown", exc_info=True)
            self._mcp_multi = None

        # Let background adaptive-strategy work (approval-denial learning) land
        if self._strategy_manager is not None:
            try:
                await self._strategy_manager.drain()
            except Exception:
                logger.debug("Adaptive strategy drain error during shutdown", exc_info=True)

        # Flush observability transporters, then release them (close the
        # NDJSON stream and log file handles, end and export open spans).
        for t in self._transporters:
            try:
                if hasattr(t, "flush"):
                    result = t.flush()
                    if hasattr(result, "__await__"):
                        await result
            except Exception:
                logger.debug("Transporter flush error during shutdown", exc_info=True)
            try:
                if hasattr(t, "close"):
                    result = t.close()
                    if hasattr(result, "__await__"):
                        await result
            except Exception:
                logger.debug("Transporter close error during shutdown", exc_info=True)

        # Stop event notifier (drain remaining events) — unless an owner
        # such as an AgentProcess stops it after its own final events.
        if (
            self._event_notifier is not None
            and self._owns_event_notifier
            and hasattr(self._event_notifier, "stop")
        ):
            try:
                await self._event_notifier.stop()
            except Exception:
                logger.debug("Event notifier stop error during shutdown", exc_info=True)

        # Close semantic cache (Redis connections, etc.)
        if self._cache is not None and hasattr(self._cache, "close"):
            try:
                await self._cache.close()
            except Exception:
                logger.debug("Cache close error during shutdown", exc_info=True)

        # Close conversation store
        if self._conversation_store is not None and hasattr(self._conversation_store, "close"):
            try:
                result = self._conversation_store.close()
                if hasattr(result, "__await__"):
                    await result
            except Exception:
                logger.debug("Conversation store close error during shutdown", exc_info=True)

        # Let auto-store writes that outlived memory_timeout finish before the
        # provider is closed underneath them.
        if self._pending_memory_writes:
            from .memory import _wait_for_pending_stores

            await _wait_for_pending_stores(
                self._pending_memory_writes, max(self._memory_timeout, _SHUTDOWN_STORE_GRACE)
            )

        # Close memory provider if it has a close method
        if self.provider is not None and hasattr(self.provider, "close"):
            try:
                result = self.provider.close()
                if hasattr(result, "__await__"):
                    await result
            except Exception:
                logger.debug("Memory provider close error during shutdown", exc_info=True)

        # Clean up sandbox session and manager
        sandbox_session = getattr(self, "_sandbox_session", None)
        if sandbox_session is not None:
            try:
                await sandbox_session.cleanup()
            except Exception:
                logger.debug("Sandbox session cleanup error during shutdown", exc_info=True)
            self._sandbox_session = None

        sandbox_manager = getattr(self, "_sandbox_manager", None)
        if sandbox_manager is not None:
            try:
                await sandbox_manager.cleanup_all()
            except Exception:
                logger.debug("Sandbox manager cleanup error during shutdown", exc_info=True)
            self._sandbox_manager = None

        # Shut down the peers built for this agent, after this agent, so no
        # delegation call can reach a peer that is already closed.
        owned, self._owned_agents = self._owned_agents, []
        for peer in owned:
            try:
                await peer.shutdown()
            except Exception:
                logger.debug("Peer agent shutdown error", exc_info=True)

        if self._run_harness is not None:
            harness, self._run_harness = self._run_harness, None
            try:
                harness.agent_closed(self)
            except Exception:
                logger.debug("promptise run harness error during shutdown", exc_info=True)

    # -----------------------------------------------------------------
    # Observability accessors
    # -----------------------------------------------------------------

    def _observed_agent_id(self) -> str | None:
        """Agent id stamped on the events this agent records itself."""
        if self._handler is not None:
            return cast("str | None", getattr(self._handler, "agent_id", None))
        return None

    def _records_content(self) -> bool:
        """Whether prompt / input / output text may be recorded."""
        return bool(self._handler is not None and getattr(self._handler, "record_prompts", False))

    def _observing(self) -> bool:
        """Whether this agent records events (observability on, level not OFF)."""
        if self.collector is None:
            return False
        from .observability_config import ObserveLevel

        return getattr(self._handler, "level", None) != ObserveLevel.OFF

    def _begin_run(self, input: Any) -> tuple[Any, Any] | None:
        """Record ``agent.input`` and make the new run current.

        Returns the run and its context token for :meth:`_end_run`, or
        ``None`` when observability is off.
        """
        if self.collector is None or not self._observing():
            return None
        try:
            from .memory import _extract_user_text
            from .observability import (
                AgentRun,
                TimelineEventType,
                _run_ctx_var,
                _truncate_for_metadata,
            )

            text = _extract_user_text(input) if input else ""
            metadata: dict[str, Any] = {"input_length": len(text)}
            if self.model_name:
                metadata["model"] = self.model_name
            if self._records_content():
                metadata["input_preview"] = _truncate_for_metadata(text)
            entry = self.collector.record(
                TimelineEventType.AGENT_INPUT,
                agent_id=self._observed_agent_id(),
                details="Agent invocation started",
                metadata=metadata,
            )
            run = AgentRun(
                entry_id=entry.entry_id,
                started=entry.timestamp,
                collector=self.collector,
                agent_id=self._observed_agent_id(),
                record_tool_io=bool(getattr(self._handler, "record_tool_io", True)),
            )
            return run, _run_ctx_var.set(run)
        except Exception:
            logger.debug("Could not record agent.input", exc_info=True)
            return None

    def _end_run(
        self,
        started: tuple[Any, Any] | None,
        *,
        output: Any = None,
        error: BaseException | None = None,
    ) -> None:
        """Record ``agent.output`` (or ``agent.error``) and end the run.

        ``output=None`` means the final text is unknown (``astream()``), so
        no output length or preview is recorded.
        """
        if started is None or self.collector is None:
            return
        run, token = started
        try:
            from .observability import TimelineEventType, _truncate_for_metadata

            duration = max(0.0, time.time() - run.started)
            metadata: dict[str, Any] = {
                "duration_ms": round(duration * 1000, 1),
                "prompt_tokens": run.prompt_tokens,
                "completion_tokens": run.completion_tokens,
                "total_tokens": run.total_tokens,
                "llm_call_count": run.llm_calls,
                "tool_call_count": run.tool_calls,
                "error_count": run.errors,
                "cache_hit": run.cache_hit,
            }
            if error is not None:
                from .guardrails import GuardrailViolation

                metadata["error_type"] = type(error).__name__
                if isinstance(error, GuardrailViolation):
                    # Its message quotes the findings, and a finding quotes
                    # what it matched (an NER finding reads "person detected:
                    # '<name>'"): record what was blocked, not the content.
                    blocked = error.report.blocked
                    metadata["error"] = (
                        f"Guardrail violation ({error.direction}): "
                        f"{len(blocked)} blocked finding(s)"
                    )
                    metadata["guardrail_categories"] = sorted({f.category for f in blocked})
                else:
                    metadata["error"] = str(error)[:500]
                self.collector.record(
                    TimelineEventType.AGENT_ERROR,
                    agent_id=self._observed_agent_id(),
                    details=f"Agent error: {type(error).__name__}",
                    duration=duration,
                    parent_id=run.entry_id,
                    metadata=metadata,
                )
            else:
                if output is not None:
                    text = output if isinstance(output, str) else _extract_response_text(output)
                    metadata["output_length"] = len(text or "")
                    if self._records_content():
                        metadata["output_preview"] = _truncate_for_metadata(text or "")
                self.collector.record(
                    TimelineEventType.AGENT_OUTPUT,
                    agent_id=self._observed_agent_id(),
                    details=f"Agent completed ({run.total_tokens} tokens)",
                    duration=duration,
                    parent_id=run.entry_id,
                    metadata=metadata,
                )
        except Exception:
            logger.debug("Could not record the end of an agent run", exc_info=True)
        finally:
            from .observability import _run_ctx_var

            try:
                _run_ctx_var.reset(token)
            except ValueError:
                # A streaming generator finalised in another context; the
                # run variable dies with that context anyway.
                pass

    def get_stats(self) -> dict[str, Any]:
        """Return aggregate observability statistics.

        Returns an empty dict when observability is not enabled.
        """
        if self.collector is None:
            return {}
        return self.collector.get_stats()

    def generate_report(
        self,
        path: str | Path,
        title: str = "Agent Observability Report",
    ) -> str:
        """Write an interactive HTML report of the recorded events to *path*.

        The report is written to exactly *path* (missing parent directories
        are created; an existing file is overwritten).

        Args:
            path: File to write, e.g. ``"report.html"``.
            title: Page title and heading of the report.

        Returns:
            The path the report was written to, as a string.

        Raises:
            RuntimeError: When observability is not enabled.
            OSError: When the file cannot be written.
        """
        if self.collector is None:
            raise RuntimeError(
                "Cannot generate report: observability is not enabled. "
                "Pass observe=True to build_agent()."
            )
        from .observability_transporters import HTMLReportTransporter

        transporter = HTMLReportTransporter(
            output_dir=str(Path(path).parent),
            session_name=self.collector.session_name,
            title=title,
        )
        transporter._collector = self.collector
        return str(transporter.write(path))

    async def _inject_strategies(self, input: Any, user_text: str) -> Any:
        """Insert the adaptive strategy's relevant lessons as a system message.

        The block goes after the input's leading system messages.  Returns a
        copy of *input* (never mutated), or *input* itself when there is
        nothing to inject.
        """
        if self._strategy_manager is None or not user_text:
            return input
        try:
            strategies = await self._strategy_manager.get_relevant_strategies(user_text)
            if not strategies:
                return input
            block = self._strategy_manager.format_strategy_block(strategies)
            if not block or not isinstance(input, dict) or "messages" not in input:
                return input
            from langchain_core.messages import SystemMessage as _SM

            messages = list(input["messages"])
            # Insert after all leading system messages (same algorithm as memory)
            insert_idx = 0
            for i, msg in enumerate(messages):
                is_sys = isinstance(msg, _SM) or (
                    isinstance(msg, dict) and msg.get("role") == "system"
                )
                if is_sys:
                    insert_idx = i + 1
                else:
                    break
            messages.insert(insert_idx, _SM(content=block))
            return {**input, "messages": messages}
        except Exception:
            logger.debug("Strategy injection failed, continuing", exc_info=True)
            return input

    def _attach_failure_recorder(
        self, config: dict[str, Any] | None
    ) -> tuple[dict[str, Any] | None, Any | None]:
        """Add a per-invocation tool failure recorder for adaptive strategy.

        Independent of observability and never shared across calls.  Returns
        ``(config, recorder)``; the recorder is ``None`` without adaptive
        strategy.
        """
        if self._strategy_manager is None:
            return config, None
        from .strategy import _ToolFailureRecorder

        recorder = _ToolFailureRecorder()
        return self._add_callback_handlers(config, [recorder]), recorder

    async def _record_tool_failures(self, recorder: Any | None) -> None:
        """Hand an invocation's failed tool calls to adaptive strategy."""
        if recorder is None or self._strategy_manager is None:
            return
        failures, recorder.failures = recorder.failures, []
        for failure in failures:
            try:
                await self._strategy_manager.record_failure(failure)
            except Exception:
                logger.debug("Adaptive strategy failed to record a failure", exc_info=True)

    # -----------------------------------------------------------------
    # Memory helpers (internal)
    # -----------------------------------------------------------------

    async def _search_memory(self, query: str) -> list[Any]:
        """Search memory with timeout and graceful degradation.

        Callers must guard with ``self.provider is not None`` before invoking.
        """
        if not query.strip():
            return []
        assert self.provider is not None  # guarded by caller
        caller = get_current_caller()
        # Memory scoping keys on the isolation key (tenant::user) so tenants
        # with identical user ids never share memories.
        user_id = caller.isolation_key if caller is not None else None
        self._shared_memory_scope.note(self.provider, user_id, auto_store=self._memory_auto_store)
        from .approval import _DecisionTimeout, _wait_for_decision
        from .memory import is_adaptive_entry

        # Adaptive strategy keeps failure logs and lessons in the same
        # provider; they are not memories, so fetch extra and drop them.
        fetch = self._memory_max * 2 if self._strategy_manager is not None else self._memory_max
        try:
            results = await _wait_for_decision(
                self.provider.search(query, limit=fetch, user_id=user_id),
                self._memory_timeout,
            )
            results = [r for r in results if not is_adaptive_entry(getattr(r, "metadata", None))][
                : self._memory_max
            ]
            if self._memory_min_score > 0.0:
                results = [r for r in results if r.score >= self._memory_min_score]
            return results
        except _DecisionTimeout:
            logger.warning(
                "Memory search timed out after %.1fs; continuing without memory context",
                self._memory_timeout,
            )
            return []
        except Exception:
            logger.warning("Memory search failed", exc_info=True)
            return []

    async def _maybe_store(self, user_text: str, output: Any) -> None:
        """Optionally store the exchange in memory after invocation.

        Callers must guard with ``self.provider is not None`` before invoking.
        """
        if not self._memory_auto_store:
            return
        assert self.provider is not None  # guarded by caller
        from .memory import _extract_user_text, _store_exchange

        caller = get_current_caller()
        # Memory scoping keys on the isolation key (tenant::user) so tenants
        # with identical user ids never share memories.
        user_id = caller.isolation_key if caller is not None else None
        output_text = _extract_user_text(output)
        content = f"User: {user_text}\nAssistant: {output_text}"
        # Never cancels the write on timeout: a provider write running in a
        # worker thread would land anyway, so the log reports what happened.
        await _store_exchange(
            self.provider,
            content,
            user_id=user_id,
            timeout=self._memory_timeout,
            pending=self._pending_memory_writes,
        )

    # -----------------------------------------------------------------
    # High-level chat API with session persistence
    # -----------------------------------------------------------------

    async def chat(
        self,
        message: str,
        *,
        session_id: str,
        user_id: str | None = None,
        caller: CallerContext | None = None,
        metadata: dict[str, Any] | None = None,
        system_prompt: str | None = None,
    ) -> str:
        """Send a message and get a response, with automatic session persistence.

        This is the high-level API for building chat applications.  The
        conversation store (if configured) handles loading history,
        persisting new messages, and session lifecycle automatically.

        If no conversation store is configured, this still works — it
        just has no history beyond the current call.

        **Ownership enforcement**: When ``user_id`` (or ``caller.user_id``)
        is provided and the session already exists, the store checks that
        the session belongs to that user.  If it belongs to a different
        user, :class:`~promptise.conversations.SessionAccessDenied` is raised.

        Args:
            message: The user's message text.
            session_id: Unique identifier for this conversation session.
                Use :func:`~promptise.conversations.generate_session_id`
                to create cryptographically secure, non-enumerable IDs.
            user_id: Optional user identifier.  Shorthand for
                ``caller=CallerContext(user_id=...)``: it scopes session
                ownership *and* the rest of the invocation (per-user
                memory, cache, guardrails, observability).  If both
                ``user_id`` and ``caller`` are provided, ``caller.user_id``
                takes precedence; a ``caller`` without a ``user_id`` gets
                this one.
            caller: Optional :class:`CallerContext` with per-request
                identity.  Carries user_id, bearer_token, roles, scopes,
                and metadata through the entire invocation.
            metadata: Optional metadata to attach to the user message
                (e.g. source, IP, device).
            system_prompt: Optional per-call system prompt override.

        Returns:
            The assistant's response text.

        Raises:
            SessionAccessDenied: If ``user_id`` is provided and the
                session belongs to a different user.
            RuntimeError: If the conversation store fails while the
                session's ownership is being checked.  ``chat()`` fails
                closed here: it will not answer in a session whose owner
                it could not verify.  Failures to *load* or *save* the
                history are logged and the call still answers.

        Example::

            from promptise.conversations import generate_session_id

            agent = await build_agent(..., conversation_store=store)
            sid = generate_session_id()
            reply = await agent.chat("Hello!", session_id=sid, user_id="user-42")
            reply = await agent.chat("What did I say?", session_id=sid, user_id="user-42")
        """
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        from .conversations import Message

        # ``user_id=`` is shorthand for ``caller=CallerContext(user_id=...)``:
        # build (or complete) the caller so every per-user surface of the
        # invocation — memory, cache, guardrails, observability — sees the
        # same identity that session ownership is checked against.
        # ``caller.user_id`` takes precedence when both are given.
        if caller is None:
            if user_id is not None:
                caller = CallerContext(user_id=user_id)
        elif caller.user_id is None and user_id is not None:
            caller = dataclasses.replace(caller, user_id=user_id)
        # Ownership keys on the isolation key (tenant::user when a tenant is
        # set) so sessions can never cross tenants even for identical user ids.
        user_id = caller.isolation_key if caller is not None else None

        # Step 1: Ownership check — before loading messages
        is_new_session = True
        if self._conversation_store is not None and hasattr(
            self._conversation_store, "get_session"
        ):
            try:
                existing = await self._conversation_store.get_session(session_id)
                if existing is not None:
                    is_new_session = False
                    self._enforce_ownership(existing, user_id)
            except PermissionError:
                raise  # Re-raise SessionAccessDenied
            except (ConnectionError, OSError) as exc:
                # Connection errors are security-relevant — if we can't verify
                # ownership, we must not proceed. Fail closed.
                raise RuntimeError(
                    f"Cannot verify session ownership (store unreachable): {exc}"
                ) from exc
            except Exception as exc:
                raise RuntimeError(
                    f"Cannot verify session ownership (unexpected error): {exc}"
                ) from exc

        # Step 2: Load history from store
        history_messages: list[Message] = []
        if self._conversation_store is not None:
            try:
                history_messages = await self._conversation_store.load_messages(session_id)
            except Exception:
                logger.warning(
                    "Failed to load conversation history for session %s", session_id, exc_info=True
                )

        # Step 3: Build LangChain message list
        lc_messages: list[Any] = []
        if system_prompt:
            lc_messages.append(SystemMessage(content=system_prompt))

        for msg in history_messages:
            if msg.role == "user":
                lc_messages.append(HumanMessage(content=msg.content))
            elif msg.role == "assistant":
                lc_messages.append(AIMessage(content=msg.content))
            elif msg.role == "system":
                lc_messages.append(SystemMessage(content=msg.content))

        lc_messages.append(HumanMessage(content=message))

        # Step 4: Invoke the agent.  The session id scopes approval-gate state
        # and the conversation flow; the owner scopes flow sessions per user.
        # The sink receives the user's message as the input guardrail left it
        # (redacted with redact_input), which is what gets persisted: history
        # is replayed to the model unscanned.
        input_sink: list[str] = []
        _session_token = _session_ctx_var.set(session_id)
        _owner_token = _session_owner_var.set(user_id)
        try:
            output = await self.ainvoke(
                {"messages": lc_messages},
                caller=caller,
                session_id=session_id,
                _promptise_input_sink=input_sink,
            )
        finally:
            _session_owner_var.reset(_owner_token)
            _session_ctx_var.reset(_session_token)

        # Step 5: Extract assistant response text
        response_text = _extract_response_text(output)

        # Step 6: Persist updated history
        if self._conversation_store is not None:
            user_msg = Message(
                role="user",
                content=input_sink[0] if input_sink else message,
                metadata=metadata or {},
            )
            assistant_msg = Message(
                role="assistant",
                content=response_text,
            )
            updated = history_messages + [user_msg, assistant_msg]

            # Enforce rolling window
            if self._conversation_max_messages > 0:
                updated = updated[-self._conversation_max_messages :]

            try:
                await self._conversation_store.save_messages(session_id, updated)
            except Exception:
                logger.warning(
                    "Failed to save conversation history for session %s", session_id, exc_info=True
                )

            # Assign ownership on new sessions
            if is_new_session and user_id is not None:
                try:
                    if hasattr(self._conversation_store, "update_session"):
                        await self._conversation_store.update_session(
                            session_id, user_id=user_id, title=str(user_msg.content)[:100]
                        )
                except Exception:
                    # Not raised (the reply is already generated and saved),
                    # but not hidden either: an unowned session is readable by
                    # any user until an owner is assigned.
                    logger.warning(
                        "Failed to assign session %s to its user; the session has "
                        "no owner, so ownership is not enforced for it",
                        session_id,
                        exc_info=True,
                    )

        return response_text

    async def list_sessions(
        self,
        *,
        user_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Any]:
        """List conversation sessions from the configured store.

        Args:
            user_id: Filter by user.  ``None`` returns all sessions.
            limit: Maximum sessions to return.
            offset: Pagination offset.

        Returns:
            List of :class:`~promptise.conversations.SessionInfo` objects.

        Raises:
            RuntimeError: If no conversation store is configured.
        """
        if self._conversation_store is None:
            raise RuntimeError(
                "No conversation store configured. Pass conversation_store= to build_agent()."
            )
        return await self._conversation_store.list_sessions(
            user_id=user_id,
            limit=limit,
            offset=offset,
        )

    async def delete_session(
        self,
        session_id: str,
        *,
        user_id: str | None = None,
    ) -> bool:
        """Delete a conversation session and all its messages.

        Args:
            session_id: The session to delete.
            user_id: When provided, verifies the session belongs to this
                user before deleting.

        Returns:
            ``True`` if the session existed and was deleted.

        Raises:
            RuntimeError: If no conversation store is configured.
            SessionAccessDenied: If ``user_id`` is provided and the
                session belongs to a different user.
        """
        if self._conversation_store is None:
            raise RuntimeError(
                "No conversation store configured. Pass conversation_store= to build_agent()."
            )
        # Ownership check
        if user_id is not None and hasattr(self._conversation_store, "get_session"):
            existing = await self._conversation_store.get_session(session_id)
            if existing is not None:
                self._enforce_ownership(existing, user_id)
        if self._flows is not None:
            self._flows.discard(
                lambda key: isinstance(key, tuple) and key[0] == "session" and key[2] == session_id
            )
        return await self._conversation_store.delete_session(session_id)

    async def update_session(
        self,
        session_id: str,
        *,
        calling_user_id: str | None = None,
        user_id: str | None = ...,  # type: ignore[assignment]
        title: str | None = ...,  # type: ignore[assignment]
        metadata: dict[str, Any] | None = ...,  # type: ignore[assignment]
    ) -> bool:
        """Update session metadata (title, user_id, custom metadata).

        Only provided fields are updated — omitted fields are left unchanged.

        Args:
            session_id: The session to update.
            calling_user_id: The user making this request.  When provided,
                verifies ownership before applying changes.
            user_id: New user_id to assign (for ownership transfer).
            title: New title.
            metadata: New metadata dict.

        Raises:
            RuntimeError: If no conversation store is configured or the
                store does not support ``update_session``.
            SessionAccessDenied: If ``calling_user_id`` is provided and
                the session belongs to a different user.
        """
        if self._conversation_store is None:
            raise RuntimeError(
                "No conversation store configured. Pass conversation_store= to build_agent()."
            )
        if not hasattr(self._conversation_store, "update_session"):
            raise RuntimeError(
                f"{type(self._conversation_store).__name__} does not support update_session."
            )
        # Ownership check
        if calling_user_id is not None and hasattr(self._conversation_store, "get_session"):
            existing = await self._conversation_store.get_session(session_id)
            if existing is not None:
                self._enforce_ownership(existing, calling_user_id)

        kwargs: dict[str, Any] = {}
        if user_id is not ...:
            kwargs["user_id"] = user_id
        if title is not ...:
            kwargs["title"] = title
        if metadata is not ...:
            kwargs["metadata"] = metadata
        return await self._conversation_store.update_session(session_id, **kwargs)

    async def get_session(self, session_id: str, *, user_id: str | None = None) -> Any:
        """Get session metadata.

        Args:
            session_id: The session to retrieve.
            user_id: When provided, verifies the session belongs to this user.

        Returns:
            :class:`~promptise.conversations.SessionInfo` or ``None``.

        Raises:
            RuntimeError: If no conversation store is configured.
            SessionAccessDenied: If ``user_id`` is provided and the
                session belongs to a different user.
        """
        if self._conversation_store is None:
            raise RuntimeError(
                "No conversation store configured. Pass conversation_store= to build_agent()."
            )
        if not hasattr(self._conversation_store, "get_session"):
            raise RuntimeError(
                f"{type(self._conversation_store).__name__} does not support get_session."
            )
        info = await self._conversation_store.get_session(session_id)
        if info is not None and user_id is not None:
            self._enforce_ownership(info, user_id)
        return info

    @staticmethod
    def _enforce_ownership(session_info: Any, user_id: str | None) -> None:
        """Check that user_id matches the session owner.

        Does nothing if:
        - ``user_id`` is ``None`` (no enforcement requested)
        - The session has no ``user_id`` set (unowned session)

        Raises:
            SessionAccessDenied: If the session belongs to a different user.
        """
        if user_id is None:
            return
        session_owner = session_info.user_id
        if session_owner is None:
            # Unowned session — anyone can access
            return
        if session_owner != user_id:
            from .conversations import SessionAccessDenied

            raise SessionAccessDenied(
                session_id=session_info.session_id,
                attempted_user_id=user_id,
                owner_user_id=session_owner,
            )

    async def _guard_input(self, input: Any) -> Any:
        """Run the input guardrail on the user's messages.

        Every user message in the input is checked, not only the last one:
        a caller can pass earlier turns too, and a secret or an injection in
        one of them reaches the model just the same.  Raises whatever the
        guard raises (``GuardrailViolation`` on a block).  When the guard
        returns different text (a redaction), the message is replaced with
        it in a copy of *input*, which is returned; the caller's input is
        never mutated.
        """
        from .memory import _extract_user_text

        guard = self._guardrails
        if guard is None:
            return input
        if isinstance(input, dict) and isinstance(input.get("messages"), (list, tuple)):
            messages = list(input["messages"])
            if messages:
                changed = False
                for index, msg in enumerate(messages):
                    if not _is_user_message(msg):
                        continue
                    new_msg = await self._guard_user_message(msg)
                    if new_msg is not msg:
                        messages[index] = new_msg
                        changed = True
                if not _is_user_message(messages[-1]):
                    # Not recognisably a user message: check it as before.
                    raw_last = _extract_user_text({"messages": [messages[-1]]})
                    if raw_last:
                        await self._checked_input_text(raw_last)
                return {**input, "messages": messages} if changed else input

        raw_text = _extract_user_text(input)
        if not raw_text:
            return input
        checked = await self._checked_input_text(raw_text)
        if checked == raw_text:
            return input
        replaced = _replace_user_text(input, checked)
        if replaced is None:
            logger.warning(
                "Input guardrail rewrote the message, but its content is not plain "
                "text; sending it unchanged"
            )
            return input
        return replaced

    async def _checked_input_text(self, text: str) -> str:
        """*text* after the input guardrail (the same text, or its redaction).

        Results are remembered for this agent, so the earlier turns of a
        conversation are not scanned again on every call.
        """
        import hashlib

        cache: dict[str, str | None] = self.__dict__.setdefault("_input_check_cache", {})
        key = hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()
        if key in cache:
            cached = cache[key]
            return text if cached is None else cached
        checked = await self._guardrails.check_input(text)  # type: ignore[union-attr]
        result = checked if isinstance(checked, str) else text
        if len(cache) >= 2048:
            cache.pop(next(iter(cache)))
        cache[key] = None if result == text else result
        return result

    async def _guard_user_message(self, msg: Any) -> Any:
        """*msg* with its text passed through the input guardrail (a copy if it changed)."""
        content = msg[1] if isinstance(msg, (tuple, list)) else _message_content(msg)
        if isinstance(content, str):
            if not content:
                return msg
            checked = await self._checked_input_text(content)
            return msg if checked == content else _with_content(msg, checked)
        if isinstance(content, list):
            # Multimodal content: check each text part.
            parts = list(content)
            changed = False
            for index, part in enumerate(parts):
                if isinstance(part, str) and part:
                    checked = await self._checked_input_text(part)
                    if checked != part:
                        parts[index], changed = checked, True
                elif (
                    isinstance(part, dict)
                    and part.get("type") == "text"
                    and isinstance(part.get("text"), str)
                    and part["text"]
                ):
                    checked = await self._checked_input_text(part["text"])
                    if checked != part["text"]:
                        parts[index], changed = {**part, "text": checked}, True
            return _with_content(msg, parts) if changed else msg
        return msg

    @staticmethod
    def _replace_response_text(output: Any, new_text: str) -> Any:
        """Replace the last AI message content with redacted text."""
        if isinstance(output, dict):
            messages = output.get("messages")
            if messages and isinstance(messages, list):
                for msg in reversed(messages):
                    if hasattr(msg, "type") and msg.type == "ai" and hasattr(msg, "content"):
                        msg.content = new_text
                        break
        return output

    def _prompt_guards(self, direction: str) -> list[Any]:
        """Guards of the Prompt or PromptSuite used as instructions."""
        from .prompts.core import Prompt
        from .prompts.suite import PromptSuite

        cfg = self._prompt_config
        if isinstance(cfg, Prompt):
            prompts = [cfg]
        elif isinstance(cfg, PromptSuite):
            prompts = list(cfg.prompts.values())
        else:
            return []
        guards: list[Any] = []
        seen: set[int] = set()
        for p in prompts:
            for g in p._input_guards if direction == "input" else p._output_guards:
                if id(g) not in seen:
                    seen.add(id(g))
                    guards.append(g)
        return guards

    async def _check_prompt_input(self, user_text: str) -> str:
        """Run the instruction Prompt's input guards on the user message.

        A guard may transform the text or raise
        :class:`~promptise.prompts.guards.GuardError` to reject it.
        """
        for g in self._prompt_guards("input"):
            user_text = await g.check_input(user_text)
        return user_text

    async def _check_prompt_output(self, output: Any) -> Any:
        """Run the instruction Prompt's output guards on the agent's reply."""
        guards = self._prompt_guards("output")
        if not guards:
            return output
        response_text = _extract_response_text(output)
        if not response_text:
            return output
        checked: Any = response_text
        for g in guards:
            checked = await g.check_output(checked)
        if isinstance(checked, str) and checked != response_text:
            output = self._replace_response_text(output, checked)
        return output

    async def _inject_prompt_context(self, input: Any, user_text: str) -> Any:
        """Render the instruction Prompt for this request and put it first.

        The render runs the prompt's context providers.  It goes in as the
        leading system message tagged
        :data:`~promptise.engine.nodes.AGENT_PROMPT_MESSAGE_ID` (after a
        conversation flow's prompt, when one is there); the model node folds
        its tool list into that message.  The graph carries no copy of the
        instructions, so the model sees the prompt once per call.  When the
        render fails or is empty, the build-time render is sent instead.
        """
        text = ""
        try:
            from .prompts.context import PromptContext

            prompt_obj = self._prompt_config
            ctx = PromptContext(
                prompt_name=getattr(prompt_obj, "name", "agent"),
                model=self.model_name or "",
                rendered_text=user_text,
                agent=self,
            )
            render_async = getattr(prompt_obj, "render_async", None)
            if render_async is not None:
                text = await render_async(ctx)
        except Exception:
            logger.warning(
                "Rendering the instruction prompt failed; using its build-time render",
                exc_info=True,
            )
        if not text:
            text = self._raw_instructions or ""
        if not text or not isinstance(input, dict) or "messages" not in input:
            return input

        from langchain_core.messages import SystemMessage

        from .engine.nodes import AGENT_PROMPT_MESSAGE_ID, _is_agent_prompt

        messages = list(input["messages"])
        if messages and _is_agent_prompt(messages[0]):
            # A conversation flow's prompt is already first: the
            # instructions follow it in the same system message.
            text = f"{messages[0].content}\n\n{text}"
            messages[0] = SystemMessage(content=text, id=AGENT_PROMPT_MESSAGE_ID)
        else:
            messages.insert(0, SystemMessage(content=text, id=AGENT_PROMPT_MESSAGE_ID))
        return {**input, "messages": messages}

    def _flow_key(self, session_id: str | None) -> tuple[str, ...] | None:
        """Identify the conversation whose flow state this call advances.

        Flow state is kept per session (scoped to its owner) when a
        ``session_id`` is given, otherwise per caller.  Calls with neither
        get a throwaway flow, so state never leaks between conversations.
        """
        caller = _caller_ctx_var.get()
        owner = caller.isolation_key if caller is not None else None
        if owner is None:
            owner = _session_owner_var.get()
        if session_id is not None:
            return ("session", owner or "", session_id)
        if owner is not None:
            return ("caller", owner)
        return None

    def get_flow(
        self,
        session_id: str | None = None,
        *,
        caller: CallerContext | None = None,
        user_id: str | None = None,
    ) -> Any | None:
        """Return the conversation flow kept for a session or caller.

        Use it to inspect a conversation's phase and prompt, e.g.
        ``agent.get_flow("sess-1").get_prompt().included``.

        Args:
            session_id: The session passed to :meth:`chat` or :meth:`ainvoke`.
            caller: The caller the session or calls were made with.
            user_id: The ``user_id`` passed to :meth:`chat` (when no
                ``caller`` was used).

        Returns:
            The :class:`~promptise.prompts.flows.ConversationFlow`, or
            ``None`` if the agent has no flow or has not seen that
            conversation.
        """
        if self._flows is None:
            return None
        owner = caller.isolation_key if caller is not None else None
        if owner is None:
            owner = user_id
        if session_id is not None:
            return self._flows.get(("session", owner or "", session_id))
        if owner is not None:
            return self._flows.get(("caller", owner))
        return None

    async def _inject_flow_context(self, input: Any, session_id: str | None) -> tuple[Any, str]:
        """Advance this conversation's flow and put its prompt first.

        Returns the new input and the flow's prompt text (``""`` if none).

        The prompt goes in as a leading system message tagged
        :data:`~promptise.engine.nodes.AGENT_PROMPT_MESSAGE_ID`; the
        model node folds its own instructions and tool list into that
        message, so the model gets one system prompt.

        Callers must guard with ``self._flows is not None`` before invoking.
        """
        try:
            from langchain_core.messages import SystemMessage

            from .engine.nodes import AGENT_PROMPT_MESSAGE_ID

            assert self._flows is not None  # guarded by caller
            _, assembled = await self._flows.advance(
                self._flow_key(session_id), _user_messages(input)
            )

            if not assembled.text:
                return input, ""

            if isinstance(input, dict) and "messages" in input:
                messages = list(input["messages"])
                # Flow goes at index 0 — it defines the agent's current
                # behavioral phase (e.g., "opening", "analysis", "conclusion")
                # and has the highest effective priority in the context stack.
                messages.insert(
                    0, SystemMessage(content=assembled.text, id=AGENT_PROMPT_MESSAGE_ID)
                )
                return {**input, "messages": messages}, assembled.text

            return input, ""
        except Exception:
            logger.warning("Flow context injection failed", exc_info=True)
            return input, ""

    # -----------------------------------------------------------------
    # Passthrough for inner graph attributes
    # -----------------------------------------------------------------

    @property
    def tools(self) -> list[BaseTool]:
        """Every tool this agent can call, as LangChain tools.

        MCP-discovered tools, ``extra_tools``, sandbox tools, cross-agent and
        meta tools all appear here — the list the model was bound to.
        """
        return list(self._tools)

    @property
    def tool_names(self) -> list[str]:
        """The names of :attr:`tools`, in binding order."""
        return [t.name for t in self._tools]

    @property
    def adaptive_strategy(self) -> Any | None:
        """The :class:`~promptise.strategy.AdaptiveStrategyManager`, or ``None``.

        Use it to record human corrections, review pending lessons
        (``review_lessons=True``), or list, forget and reset lessons.
        Outside an invocation pass ``caller=`` explicitly.
        """
        return self._strategy_manager

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _guardrail_block_data(direction: str, exc: BaseException, **extra: Any) -> dict[str, Any]:
    """Payload for ``guardrail.blocked``: why it blocked, without the matched text."""
    data: dict[str, Any] = {"direction": direction, "error": type(exc).__name__}
    report = getattr(exc, "report", None)
    blocked = list(getattr(report, "blocked", None) or [])
    if blocked:
        data["reason"] = "; ".join(str(getattr(f, "description", "")) for f in blocked[:3])[:300]
        data["findings"] = [
            {
                "detector": getattr(f, "detector", None),
                "category": getattr(f, "category", None),
                "severity": str(getattr(getattr(f, "severity", None), "value", None) or ""),
                "description": getattr(f, "description", None),
            }
            for f in blocked[:10]
        ]
    else:
        data["reason"] = str(exc)[:300]
    data.update(extra)
    return data


def _static_prompt_text(prompt: Any) -> str:
    """The build-time render of a Prompt or PromptSuite (no context providers)."""
    render = getattr(prompt, "render", None) or getattr(prompt, "system_prompt", None)
    return str(render()) if callable(render) else str(prompt)


def _is_user_message(msg: Any) -> bool:
    """Whether *msg* is a user message: a dict, a LangChain message or a ``(role, text)`` pair."""
    if isinstance(msg, dict):
        return msg.get("role") in ("user", "human") or msg.get("type") == "human"
    if isinstance(msg, (tuple, list)):
        return len(msg) == 2 and msg[0] in ("user", "human")
    return getattr(msg, "type", None) == "human"


def _message_content(msg: Any) -> Any:
    return msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)


def _with_content(msg: Any, content: Any) -> Any:
    """A copy of *msg* with its content replaced."""
    if isinstance(msg, dict):
        return {**msg, "content": content}
    if isinstance(msg, (tuple, list)):
        return (msg[0], content)
    if hasattr(msg, "model_copy"):
        return msg.model_copy(update={"content": content})
    return msg


CONTENT_BLOCKS_KEY = "content_blocks"
"""``response_metadata`` key holding a final answer's original content blocks."""


def _final_answer_as_text(output: Any) -> Any:
    """Return *output* with the final answer's ``content`` as a plain string.

    Some model APIs return an answer as a list of content blocks instead of a
    string: OpenAI's Responses API (which the GPT-6 models need for tool
    calls) and Anthropic with extended thinking.  ``result["messages"][-1]
    .content`` is then a list, and code that prints it or calls a ``str``
    method on it breaks, depending on which model served the request.

    Only the last message is changed, and only when it is an AI message that
    answers (no tool calls) and has text in its blocks.  The original blocks
    (reasoning items, annotations) are kept under
    ``response_metadata["content_blocks"]``.  Earlier messages are untouched:
    a tool-calling turn must be replayed to the provider as it was sent.
    """
    if not isinstance(output, dict):
        return output
    messages = output.get("messages")
    if not isinstance(messages, list) or not messages:
        return output
    last = messages[-1]
    if getattr(last, "type", None) != "ai" or not hasattr(last, "model_copy"):
        return output
    content = getattr(last, "content", None)
    if not isinstance(content, list) or getattr(last, "tool_calls", None):
        return output
    from .streaming import content_text

    text = content_text(content)
    if not text:
        return output
    metadata = {**(getattr(last, "response_metadata", None) or {}), CONTENT_BLOCKS_KEY: content}
    answer = last.model_copy(update={"content": text, "response_metadata": metadata})
    return {**output, "messages": [*messages[:-1], answer]}


def _replace_last_user_text(input: Any, text: str) -> Any:
    """Return *input* with its last user message's text set to *text*."""
    if isinstance(input, str):
        return text
    if not isinstance(input, dict) or not input.get("messages"):
        return input
    messages = list(input["messages"])
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if isinstance(msg, dict) and msg.get("role") in ("user", "human"):
            messages[i] = {**msg, "content": text}
            break
        if getattr(msg, "type", None) == "human" and hasattr(msg, "model_copy"):
            messages[i] = msg.model_copy(update={"content": text})
            break
    return {**input, "messages": messages}


def _user_messages(input: Any) -> list[str]:
    """Return the text of every user message in an invocation input, in order."""
    if isinstance(input, str):
        return [input] if input else []
    if not isinstance(input, dict):
        return []
    texts: list[str] = []
    for msg in input.get("messages", []) or []:
        if isinstance(msg, dict):
            if msg.get("role") not in ("user", "human"):
                continue
            content = msg.get("content", "")
        elif getattr(msg, "type", None) == "human":
            content = getattr(msg, "content", "")
        else:
            continue
        if isinstance(content, list):
            # Multimodal content: keep the text parts.
            content = " ".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
                if isinstance(part, str) or (isinstance(part, dict) and part.get("type") == "text")
            )
        if content:
            texts.append(str(content))
    return texts


def _replace_user_text(input: Any, new_text: str) -> Any | None:
    """Return a copy of *input* with the user's message text replaced.

    Mirrors :func:`promptise.memory._extract_user_text`: the last message
    of ``{"messages": [...]}``, a plain string, or an ``input`` / ``query``
    / ``question`` / ``text`` key.  Returns ``None`` when the message
    content is not a plain string (multimodal blocks), so the caller can
    tell the rewrite was not applied.
    """
    if isinstance(input, str):
        return new_text
    if not isinstance(input, dict):
        return None
    messages = input.get("messages")
    if messages:
        last = messages[-1]
        if isinstance(last, dict):
            if not isinstance(last.get("content"), str):
                return None
            new_last: Any = {**last, "content": new_text}
        elif isinstance(getattr(last, "content", None), str) and hasattr(last, "model_copy"):
            new_last = last.model_copy(update={"content": new_text})
        else:
            return None
        return {**input, "messages": [*messages[:-1], new_last]}
    for key in ("input", "query", "question", "text"):
        if isinstance(input.get(key), str):
            return {**input, key: new_text}
    return None


def _extract_response_text(output: Any) -> str:
    """Extract the assistant's response text from agent output.

    Handles the multiple output formats LangGraph agents can return:
    dict with ``messages``, dict with ``output``, or raw string.
    """
    if isinstance(output, dict):
        # LangGraph ReAct agent returns {"messages": [...]}
        messages = output.get("messages")
        if messages and isinstance(messages, list):
            # Walk backwards to find the last AI message
            for msg in reversed(messages):
                if hasattr(msg, "content") and getattr(msg, "type", None) == "ai":
                    content = msg.content
                    if isinstance(content, str) and content.strip():
                        return content
                    # Handle list content (multimodal)
                    if isinstance(content, list):
                        texts = [
                            c.get("text", "") if isinstance(c, dict) else str(c) for c in content
                        ]
                        joined = " ".join(t for t in texts if t)
                        if joined:
                            return joined
            # Fallback: last message with content
            for msg in reversed(messages):
                if hasattr(msg, "content"):
                    content = msg.content
                    if isinstance(content, str) and content.strip():
                        return content

        # Older agent format
        if "output" in output:
            return str(output["output"])

    if isinstance(output, str):
        return output

    return str(output)


class _TracedTool(WrappingTool):
    """Fires the agent's tool callbacks around a tool that is not from MCP.

    MCP-discovered tools report to ``trace_tools`` / ``observer`` from inside
    the MCP adapter, and cross-agent tools from their own delegation hooks.
    Sandbox tools and ``extra_tools`` are wrapped in this class so they report
    the same way. Transparent to the LLM: same
    name, description and schema as the inner tool.  The callbacks get the
    arguments as plain JSON, and a call whose arguments fail validation is
    reported as an error before it is raised.
    """

    _inner: BaseTool = PrivateAttr()
    _on_before: Any = PrivateAttr()
    _on_after: Any = PrivateAttr()
    _on_error: Any = PrivateAttr()

    def __init__(
        self,
        inner: BaseTool,
        on_before: Any,
        on_after: Any,
        on_error: Any,
    ) -> None:
        super().__init__(
            name=inner.name,
            description=inner.description,
            args_schema=getattr(inner, "args_schema", None),
            return_direct=inner.return_direct,
        )
        self._inner = inner
        self._on_before = on_before
        self._on_after = on_after
        self._on_error = on_error

    def _on_invalid_arguments(self, arguments: dict[str, Any], exc: ValidationError) -> None:
        with contextlib.suppress(Exception):
            self._on_before(self.name, plain_arguments(arguments))
        with contextlib.suppress(Exception):
            self._on_error(self.name, ToolArgumentError.from_validation_error(self.name, exc))

    async def _arun(self, **kwargs: Any) -> Any:
        with contextlib.suppress(Exception):
            self._on_before(self.name, plain_arguments(kwargs))
        try:
            result = await self._inner.ainvoke(kwargs)
        except Exception as exc:
            with contextlib.suppress(Exception):
                self._on_error(self.name, exc)
            raise
        with contextlib.suppress(Exception):
            self._on_after(self.name, result)
        return result

    def _run(self, **kwargs: Any) -> Any:
        with contextlib.suppress(Exception):
            self._on_before(self.name, plain_arguments(kwargs))
        try:
            result = self._inner.invoke(kwargs)
        except Exception as exc:
            with contextlib.suppress(Exception):
                self._on_error(self.name, exc)
            raise
        with contextlib.suppress(Exception):
            self._on_after(self.name, result)
        return result


class _ReusedToolReporter:
    """Engine hook: reports a call answered from an earlier result
    (``ContextCompaction(reuse_results=...)``, or a repeat in one model turn
    of a ``ToolNode(deduplicate=True)``) to ``trace_tools`` / ``observer``.
    Such a call never reaches the tool or its tracing wrapper, so without
    this it would be invisible."""

    def __init__(self, report: Callable[[str, dict[str, Any], str], None]) -> None:
        self._report = report

    async def on_tool_reused(
        self, tool_name: str, args: dict[str, Any], result: str, state: Any
    ) -> None:
        with contextlib.suppress(Exception):
            self._report(tool_name, plain_arguments(args), result)


def identity_token_provider(
    identity: AgentIdentity | None, spec: HTTPServerSpec, *, owner: str = "Agent"
) -> Callable[[bool], str] | None:
    """The ``bearer_token_provider`` presenting *identity* to an MCP server.

    Returns ``None`` when there is nothing to present: no identity, a local
    (non-verifiable) one, or a server with a credential of its own, which
    always wins: ``spec.bearer_token``, ``spec.api_key``, or an
    ``Authorization`` / ``x-api-key`` header in ``spec.headers``.  (Sending
    the identity's bearer next to an API key would make the server check
    the bearer first and answer ``401``.)

    The provider asks the identity for a credential scoped to the server's
    ``audience`` on every request, so a renewed credential replaces an
    expiring one without a rebuild, and ``force_refresh=True`` (the server
    answered ``401``) bypasses the identity's cache.  It **fails closed**:
    when no credential can be acquired (the IdP is down) it raises, and the
    client fails the request instead of sending it unauthenticated.  The
    outage is logged once, not on every request; the log line names the
    error but never carries a credential.

    Args:
        identity: The agent's identity.
        spec: The MCP server it connects to.
        owner: How log lines name the agent (e.g. ``"AgentProcess 'x'"``).
    """
    if identity is None or not identity.is_verifiable:
        return None
    if (
        spec.bearer_token
        or spec.api_key
        or any(k.lower() in ("authorization", "x-api-key") for k in (spec.headers or {}))
    ):
        return None
    audience = spec.audience
    failing = False

    def _provide(force_refresh: bool) -> str:
        nonlocal failing
        try:
            token = identity.get_credential(audience, force_refresh=force_refresh)
        except IdentityError as exc:
            if not failing:
                logger.warning(
                    "%s identity %r could not acquire a credential for MCP server "
                    "audience %r (%s: %s); requests to it fail until the credential "
                    "can be acquired.",
                    owner,
                    identity.agent_id,
                    audience,
                    type(exc).__name__,
                    exc,
                )
            failing = True
            raise
        if failing:
            logger.info(
                "%s identity %r acquired a credential for MCP server audience %r again.",
                owner,
                identity.agent_id,
                audience,
            )
        failing = False
        return token

    return _provide


def _normalize_model(model: ModelLike) -> Runnable[Any, Any]:
    """Normalize the supplied model into a Runnable.

    A string goes through :func:`promptise.models.resolve_model`, which
    accepts every provider prefix and alias (``azure:``, ``gemini:``,
    ``bedrock:`` …) and turns a missing package or environment variable into
    an actionable :class:`~promptise.models.ModelSetupError`.
    """
    if isinstance(model, str):
        from .models import resolve_model

        return cast(Runnable[Any, Any], resolve_model(model))
    if isinstance(model, Model):
        return cast(Runnable[Any, Any], model.resolve())
    # Already BaseChatModel or Runnable
    return cast(Runnable[Any, Any], model)


#: Pattern names ``build_agent(agent_pattern=...)`` accepts as a string.
#: Anything else is a :class:`~promptise.engine.PromptGraph` you build — for a
#: sequential pipeline, ``agent_pattern=PromptGraph.pipeline(node_a, node_b)``.
AGENT_PATTERNS: tuple[str, ...] = (
    "react",
    "managed",
    "code-action",
    "verify",
    "peoatr",
    "research",
    "autonomous",
    "deliberate",
    "debate",
)


def _with_graph_blocks(nodes: Sequence[Any], blocks: list[Any] | None) -> list[Any]:
    """*nodes* with ``build_agent(graph_blocks=...)`` ahead of each prompt
    node's own blocks.  The nodes are copied, never changed in place."""
    if not blocks:
        return list(nodes)
    import copy

    out: list[Any] = []
    for item in nodes:
        own = getattr(item, "blocks", None)
        if isinstance(own, list):
            item = copy.copy(item)
            item.blocks = [*blocks, *[b for b in own if b not in blocks]]
        out.append(item)
    return out


def _check_agent_pattern(agent_pattern: Any) -> None:
    """Raise ``ValueError`` for an ``agent_pattern`` string that names no
    built-in pattern (instead of silently running ReAct)."""
    if not isinstance(agent_pattern, str) or agent_pattern in AGENT_PATTERNS:
        return
    valid = ", ".join(repr(name) for name in AGENT_PATTERNS)
    if agent_pattern == "pipeline":
        raise ValueError(
            "agent_pattern='pipeline' needs the nodes to chain, so it can't be a "
            "string: pass a graph, e.g. "
            "agent_pattern=PromptGraph.pipeline(node_a, node_b, node_c). "
            f"Pattern names: {valid}."
        )
    raise ValueError(
        f"Unknown agent_pattern {agent_pattern!r}. Use one of {valid}, or pass a PromptGraph."
    )


async def build_agent(
    *,
    servers: Mapping[str, ServerSpec] | None = None,
    model: ModelLike,
    instructions: str | Any | None = None,
    identity: AgentIdentity | None = None,
    trace_tools: bool = False,
    cross_agents: Mapping[str, CrossAgent] | None = None,
    include_broadcast: bool = False,
    max_delegation_depth: int = DEFAULT_MAX_DELEGATION_DEPTH,
    delegation_timeout: float | None = None,
    sandbox: bool | dict[str, Any] | None = None,
    observer: Any | None = None,
    observer_agent_id: str | None = None,
    observe: bool | Any | None = None,
    memory: Any | None = None,
    memory_auto_store: bool = False,
    memory_max_results: int = 5,
    memory_min_score: float = 0.0,
    memory_timeout: float = 5.0,
    extra_tools: Sequence[BaseTool | Callable[..., Any]] | None = None,
    flow: Any | None = None,
    conversation_store: Any | None = None,
    conversation_max_messages: int = 0,
    optimize_tools: Any | None = None,
    guardrails: Any | None = None,
    cache: Any | None = None,
    approval: Any | None = None,
    events: Any | None = None,
    on_tool_progress: Callable[[str, float, float | None, str | None], Any] | None = None,
    max_invocation_time: float = 0,
    adaptive: Any | None = None,
    context_engine: Any | None = None,
    context_compaction: bool | int | Any | None = None,
    agent_pattern: str | Any | None = None,
    pattern: str | Any | None = None,  # Deprecated alias for agent_pattern
    graph_blocks: list[Any] | None = None,
    node_pool: list[Any] | None = None,
    max_agent_iterations: int = 25,
    tool_summary: str = "off",
    code_action: Any | None = None,
    expose_resources: bool = False,
    expose_prompts: bool = False,
) -> PromptiseAgent:
    """Build an MCP-first agent and return a :class:`PromptiseAgent`.

    Discovers tools from the configured MCP servers, converts them into
    LangChain tools, and builds an agent graph.  The result is always a
    :class:`PromptiseAgent` with observability and memory as opt-in
    capabilities.

    Args:
        servers: Mapping of server name to spec (HTTP/SSE recommended).
            Optional: leave it out (or pass ``{}``) for an agent with no
            MCP tools, e.g. one that only uses ``extra_tools`` or just the
            model and its instructions.
        model: REQUIRED. A LangChain chat model instance, a provider id
            string such as ``"openai:gpt-6.1-terra"`` or ``"azure:my-deployment"``
            (see :mod:`promptise.models` for every provider and alias), or a
            Runnable.
        instructions: Optional system prompt.  Defaults to the built-in
            ``DEFAULT_SYSTEM_PROMPT``.
        identity: Optional :class:`~promptise.identity.AgentIdentity`
            giving the agent a traceable identity. When provided, every
            tool call and LLM turn the agent records is attributed to the
            agent's identifier — its ``agent_id`` handle, or, for an
            IdP-backed identity with no handle, the IdP ``subject`` —
            unless ``observer_agent_id`` is set explicitly. A **verifiable**
            identity is also presented to HTTP/SSE MCP servers that have
            no bearer of their own, so the server can authenticate and
            attribute the calling agent. The credential is requested for
            each server's ``audience`` on every request, so it is renewed
            before it expires (the session is reopened with the new one)
            and refreshed once if a server answers ``401``; a call the
            server still rejects fails with
            :class:`~promptise.mcp.client.MCPConnectionRejectedError`
            instead of hanging. If the identity cannot supply a credential
            (the IdP is unreachable), the request is not sent: it fails with
            :class:`~promptise.mcp.client.MCPCredentialError` rather than
            going out unauthenticated. The identity is exposed as
            :attr:`PromptiseAgent.identity`.
        trace_tools: Print each tool invocation and result to stdout. Covers
            MCP tools, cross-agent tools, sandbox tools and ``extra_tools``,
            and calls answered from an earlier result
            (``ContextCompaction(reuse_results=...)``, or a repeat in one
            model turn of a ``ToolNode(deduplicate=True)``), marked as reused.
        cross_agents: Optional mapping of peer name → CrossAgent.  Each
            peer is exposed as an ``ask_agent_<name>`` tool.
        include_broadcast: Also add a ``broadcast_to_agents`` tool that asks
            several peers the same question in parallel.  Off by default.
            A peer whose ``ask_agent_<name>`` tool needs ``approval`` is not
            reachable through it (unless ``broadcast_to_agents`` needs
            approval too).
        max_delegation_depth: Most nested delegations one request may make
            (this agent → peer → peer …).  A deeper call, or a call back into
            a peer that is already working on the request, is refused with a
            :class:`~promptise.cross_agent.DelegationError` the model sees as
            the tool's error.  Default ``3``.
        delegation_timeout: Seconds to wait for a peer's answer when its
            :class:`CrossAgent` sets no ``timeout`` of its own.  ``None``
            (default) = no limit beyond the peer's ``max_invocation_time``.
        memory: Optional :class:`~promptise.memory.MemoryProvider`.
            When provided, the agent automatically searches memory before
            each invocation and injects relevant context as a
            ``SystemMessage``.
        memory_auto_store: When ``True`` and *memory* is provided,
            automatically store each exchange in long-term memory after
            invocation.  Defaults to ``False``.
        memory_max_results: Maximum memories injected per invocation
            (the ``limit`` passed to the provider's ``search``).
            Defaults to ``5``.
        memory_min_score: Drop search results scoring below this
            relevance (``0.0``--``1.0``).  Defaults to ``0.0`` (keep all).
        memory_timeout: Seconds to wait for the memory search before
            answering without memory context, and for an auto-store write
            before returning.  A write that takes longer is not cancelled:
            it finishes in the background, its outcome is logged, and
            :meth:`PromptiseAgent.shutdown` waits up to 30 seconds (or
            ``memory_timeout``, if longer) for it.  Defaults to ``5.0``.
            Raise it when the provider is slow to start (a
            ``ChromaProvider`` loads its embedding model on first use).
        sandbox: Optional sandbox configuration (``True``, a dict of
            :class:`~promptise.sandbox.SandboxConfig` fields, a
            ``SandboxConfig``, or ``None``). Unknown keys raise. The network
            defaults to ``"none"``. When the sandbox cannot be started (no
            ``docker`` package, Docker not running, ``network="restricted"``
            not enforceable) ``build_agent`` raises instead of building an
            agent without it. ``agent_pattern="code-action"`` enables a
            sandbox automatically.
        observer: Optional :class:`ObservabilityCollector` to reuse.
        observer_agent_id: Agent identifier for tool-event recording.  Also
            the ``agent_id`` of every event the agent emits (see ``events``).
        observe: Plug-and-play observability.  Can be:
            - ``True``: Enable with defaults (STANDARD level, HTML report).
              Writes an HTML report file to ``./reports`` when the agent
              shuts down; pass an :class:`ObservabilityConfig` with other
              ``transporters`` or ``output_dir`` to change that.
            - :class:`ObservabilityConfig`: Full configuration.  A config
              with ``level=ObserveLevel.OFF`` records nothing.
            - A dict of :class:`ObservabilityConfig` fields (as in a
              ``.superagent`` file's ``observability:`` section).
            - ``None``/``False``: Disabled (default).
        extra_tools: Tools the agent can call next to the MCP-discovered
            ones: functions made tools with :func:`promptise.tool`, plain
            functions (made tools as if decorated with ``@tool``), and
            LangChain ``BaseTool`` instances.  Anything else raises
            ``TypeError`` before any server is connected.
        expose_resources: Also give the agent the MCP servers' resources:
            adds a ``read_resource`` tool (its description lists the
            available resources and URI templates) and a ``list_resources``
            tool.  Nothing is added when no server serves resources.
        expose_prompts: Also give the agent the MCP servers' prompts: adds a
            ``get_prompt`` tool (its description lists the prompts and their
            arguments) that returns the rendered prompt for the agent to
            follow.  A generated tool is named ``mcp_<name>`` when an MCP
            server already has a tool with its name.  For a server that
            receives caller tokens (``HTTPServerSpec.forwards_caller_token``),
            both send the invoking caller's bearer token, exactly like MCP
            tool calls; otherwise they use the credentials configured for
            the server.
        flow: Optional :class:`~promptise.prompts.flows.ConversationFlow`
            instance, subclass, or zero-argument factory.  The system
            prompt then evolves across turns with the flow's phase and
            active blocks.  Each conversation gets its own flow: per
            ``session_id`` (see :meth:`PromptiseAgent.chat`), else per
            :class:`CallerContext`; an instance is deep-copied as a
            template.  Calls with neither get a throwaway flow built from
            the messages passed in.  The flow's prompt comes first, and
            ``instructions`` and the tool list are appended to it in the
            same system message; with no ``instructions``, the default
            system prompt is not added.
        conversation_store: Optional
            :class:`~promptise.conversations.ConversationStore`.  When
            provided, the agent's :meth:`~PromptiseAgent.chat` method
            automatically loads and persists conversation history.
        conversation_max_messages: Maximum messages to keep per session
            when using the conversation store.  ``0`` = unlimited.
            Oldest messages are dropped when the limit is reached.
        context_engine: Optional :class:`~promptise.ContextEngine`.  Its
            layers (including your ``add_layer`` content) are assembled
            with token budgeting on every call, and what the budget leaves
            after the instructions and tool definitions bounds the tool
            loop through context compaction.  Its window is taken from the
            chat model's profile metadata unless you passed
            ``model_context_window``.
        context_compaction: How long tool loops are compacted
            (:class:`~promptise.engine.ContextCompaction`).  ``None`` or
            ``True``: the defaults (compact after 6 tool results).
            ``False``: never compact; the model always sees the full
            transcript.  An ``int``: compact after that many tool results.
            Applies to nodes with ``context_scope="auto"`` (the default
            ReAct pattern) and the threshold-free settings of ``"ledger"``
            nodes; a node's own ``compaction=`` wins.  Compaction never
            skips a tool call: a repeated call runs the tool, unless its
            tool is opted in with ``ContextCompaction(reuse_results=...)``.
        approval: Human-in-the-loop approval.  An
            :class:`~promptise.approval.ApprovalPolicy` gates the agent's
            own tool calls that match its patterns.  Whatever is given —
            a policy, an :class:`~promptise.approval.ApprovalHandler`, or a
            callable — also answers **server-side** approval gates: MCP
            servers that ask the client to confirm a gated call through
            MCP elicitation (``ElicitationApprover``, MCPcast's default)
            reach this handler instead of being declined.  A bare handler
            does only the latter.  Without ``approval`` the agent declares
            no elicitation support and such servers deny the call.  See
            :func:`~promptise.approval.approval_elicitation_callback` for
            the mapping and its fail-closed rules.  It also answers the
            ``HumanNode`` steps of the agent's graph; without ``approval``
            a ``HumanNode`` fails the run instead of approving.
        guardrails: Optional input/output scanner — a
            :class:`~promptise.guardrails.PromptiseSecurityScanner` or any
            object with ``check_input`` / ``check_output``.  ``True`` uses
            :meth:`PromptiseSecurityScanner.default` (call ``warmup()`` on
            your own scanner to load its model at startup instead of on the
            first message).  When the scanner has
            ``scan_tool_results=True``, every tool is wrapped so its result
            is scanned before the model reads it.

        graph_blocks: Prompt blocks added ahead of the blocks of every
            prompt node: those of a pattern given by name, of the default
            ReAct graph, and of ``node_pool`` (the pool's nodes are copied,
            not changed).  A ``PromptGraph`` passed as ``agent_pattern``
            keeps its nodes as they are.
        node_pool: Nodes for an autonomous graph: the agent picks the next
            node at each step.  Takes precedence over ``agent_pattern``.
        max_agent_iterations: The most node executions one run may make
            (the engine's ``max_iterations``).  With the default ReAct
            graph (and ``"react"`` / ``"managed"``) each execution of the
            ``reason`` node is one model call plus the tool calls it asks
            for, so ``N`` allows at most ``N`` model calls (the ``reason``
            node's limit is ``N`` too).  Other patterns count each node
            execution (planner, tools, reflection...), and their nodes
            keep their own budgets.  A run that reaches the limit
            after the model asked for tools, before it saw their results,
            raises :class:`~promptise.engine.GraphIterationLimitError`.
            Defaults to ``25``.
        tool_summary: Whether the agent's system prompt also lists the
            offered tools in an "Available tools" block, on top of the tool
            definitions the provider receives: ``"off"`` (default),
            ``"names"`` (one line of names) or ``"full"`` (parameters and
            the first 120 characters of each description; the behaviour
            before 1.3.4: 25 to 40 tokens a tool).  Nodes of a custom
            graph that set ``PromptNode(tool_summary=...)`` keep theirs.
        code_action: Options for ``agent_pattern="code-action"``: a
            :class:`~promptise.engine.CodeActionConfig` or a dict with
            ``exec_timeout`` (seconds the program may run, default 120),
            ``max_repairs`` (default 1) and ``max_tool_calls`` (default 50).
            Raises ``ValueError`` with any other pattern.
        events: Optional :class:`~promptise.events.EventNotifier`.  The
            agent emits ``invocation.*``, ``tool.error``, ``tool.slow``,
            ``tool.progress`` (one per progress notification an MCP tool
            sends), ``guardrail.*``, ``approval.*`` and ``cache.*`` events
            to it, whether or not ``observe`` is on, and stops it
            (delivering what is queued) in :meth:`~PromptiseAgent.shutdown`.
        on_tool_progress: Optional callback for progress notifications
            MCP servers send while a tool call runs (``ProgressReporter``
            on a Promptise server), called as ``(tool_name, progress,
            total, message)``; sync or async.  Progress is requested from
            servers only when this, ``events`` or ``trace_tools`` is set.
        adaptive: Adaptive strategy (learning from failed tool calls):
            ``True``, an :class:`~promptise.strategy.AdaptiveStrategyConfig`
            or a dict of its fields.  Requires ``memory``.  Independent of
            ``observe``.  Failures and lessons are partitioned per caller
            by default (``scope="per_user"``); the manager is available as
            :attr:`PromptiseAgent.adaptive_strategy`.
        agent_pattern: The reasoning graph: a :class:`~promptise.engine.PromptGraph`,
            or a pattern name from ``promptise.agent.AGENT_PATTERNS`` —
            ``"react"`` (the default), ``"managed"``, ``"code-action"``,
            ``"verify"``, ``"peoatr"``, ``"research"``, ``"autonomous"``,
            ``"deliberate"`` or ``"debate"``. Nodes of a custom graph
            created with ``inject_tools=True`` receive the discovered tools.
            An unknown name raises ``ValueError``.
        pattern: Deprecated alias for ``agent_pattern``.

    Returns:
        A :class:`PromptiseAgent` instance.
        Use ``agent.get_stats()``, ``agent.generate_report(path)``, and
        ``await agent.shutdown()`` for observability and cleanup.
    """
    if model is None:  # Defensive check; CLI/code must always pass a model now.
        raise ValueError("A model is required. Provide a model instance or a provider id string.")
    # Under `promptise run`, the run may observe this agent and swap its model;
    # outside it no harness is installed and nothing changes.
    _run_harness = _harness.current()
    if _run_harness is not None:
        _ov = _run_harness.build_overrides(
            {
                "model": model,
                "observe": observe,
                "observer_agent_id": observer_agent_id,
                "events": events,
                "identity": identity,
            }
        )
        model = _ov["model"]
        observe = _ov["observe"]
        observer_agent_id = _ov["observer_agent_id"]
        events = _ov["events"]
    # A cache that cannot run fails the build, before any server is connected,
    # instead of warning on every request while caching nothing.
    if cache is not None and hasattr(cache, "check_dependencies"):
        cache.check_dependencies()

    # Checked before any MCP connection is opened, so a bad value leaks nothing.
    if max_delegation_depth < 1:
        raise ValueError(f"max_delegation_depth must be at least 1, got {max_delegation_depth}")
    if delegation_timeout is not None and delegation_timeout <= 0:
        raise ValueError(f"delegation_timeout must be positive, got {delegation_timeout}")

    # Reject an unknown pattern name before connecting to any MCP server.
    _check_agent_pattern(agent_pattern or pattern)
    # Plain functions become tools; anything that is not a tool fails here,
    # before any server is connected.
    from .function_tools import as_tools

    _extra_tools = as_tools(extra_tools)
    # Validate the flow before any server connects: a template that can't be
    # copied per conversation fails here, not after resources are open.
    _flow_sessions = FlowSessions(flow) if flow is not None else None

    # Attribute recorded events to the agent's identity by default, so the
    # observability timeline answers "which agent did what" without extra
    # wiring. An explicit observer_agent_id still wins. When the identity is
    # IdP-backed with no local handle, derive the id from the IdP subject —
    # best-effort, so an unreachable IdP at build time does not fail the build.
    if identity is not None and observer_agent_id is None:
        if identity.agent_id is not None:
            observer_agent_id = identity.agent_id
        else:
            try:
                observer_agent_id = identity.subject()
            except IdentityError as exc:
                # Attribution falls back to the default; lower stakes than the
                # credential presentation above, so this is a debug note.
                logger.debug(
                    "Could not resolve IdP subject for attribution (%s: %s)",
                    type(exc).__name__,
                    exc,
                )
                observer_agent_id = None

    # Simple printing callbacks for tracing (kept dependency-free).
    # When an observer is provided the callbacks also record tool events
    # to the timeline for full agent-level transparency.
    _obs = observer
    _obs_aid = observer_agent_id

    def _before(name: str, kwargs: dict[str, Any]) -> None:
        if trace_tools:
            print(f"→ Invoking tool: {name} with {kwargs}")
        if _obs is not None:
            from .observability import TimelineEventType, _json_safe_arguments

            _obs.record(
                TimelineEventType.TOOL_CALL,
                agent_id=_obs_aid,
                details=f"Calling tool: {name}",
                metadata={
                    "tool_name": name,
                    "arguments": _json_safe_arguments(kwargs),
                },
            )

    # Identifies this agent's guarded tools (scan_tool_results), which make
    # the result reports below with the scanned text.
    _report_scope = object()

    def _after(name: str, res: Any) -> None:
        from .guardrails import _defer_result_report

        if _defer_result_report(
            _report_scope,
            lambda scanned: _report_result(name, res if scanned is None else scanned),
        ):
            return
        _report_result(name, res)

    def _report_result(name: str, res: Any) -> None:
        # Extract a human-readable preview from the raw CallToolResult.
        # The MCP SDK returns CallToolResult with .content = [TextContent, ...]
        # so we extract .text from each item for a clean preview string.
        pretty = res
        if hasattr(res, "content") and isinstance(res.content, list):
            texts = [item.text for item in res.content if hasattr(item, "text") and item.text]
            if texts:
                pretty = "\n".join(texts)
        else:
            for attr in ("data", "text", "result"):
                try:
                    val = getattr(res, attr, None)
                    if val not in (None, ""):
                        pretty = val
                        break
                except Exception:
                    continue
        if trace_tools:
            print(f"✔ Tool result from {name}: {pretty}")
        if _obs is not None:
            from .observability import TimelineEventType, _truncate_for_metadata

            _obs.record(
                TimelineEventType.TOOL_RESULT,
                agent_id=_obs_aid,
                details=f"Tool result from: {name}",
                metadata={
                    "tool_name": name,
                    "result_preview": _truncate_for_metadata(str(pretty)),
                },
            )

    def _progress(name: str, progress: float, total: float | None, message: str | None) -> Any:
        if trace_tools:
            of_total = f"/{total:g}" if total is not None else ""
            print(f"… {name} progress {progress:g}{of_total}" + (f": {message}" if message else ""))
        if events is not None:
            from .events import emit_event

            emit_event(
                events,
                "tool.progress",
                "info",
                {"tool_name": name, "progress": progress, "total": total, "message": message},
                agent_id=_obs_aid,
            )
        if on_tool_progress is not None:
            return on_tool_progress(name, progress, total, message)
        return None

    def _reused(name: str, args: dict[str, Any], result: str) -> None:
        # A call answered from an earlier result (ContextCompaction
        # reuse_results, ToolNode deduplicate): reported like a call,
        # marked as reused.
        if trace_tools:
            print(
                f"↺ Reusing an earlier result for tool: {name} with {args} "
                "(same call earlier in this run; the tool did not run)"
            )
            print(f"✔ Tool result from {name} (reused): {result}")
        if _obs is not None:
            from .observability import (
                TimelineEventType,
                _json_safe_arguments,
                _truncate_for_metadata,
            )

            _obs.record(
                TimelineEventType.TOOL_CALL,
                agent_id=_obs_aid,
                details=f"Reusing an earlier result for tool: {name}",
                metadata={
                    "tool_name": name,
                    "arguments": _json_safe_arguments(args),
                    "reused": True,
                },
            )
            _obs.record(
                TimelineEventType.TOOL_RESULT,
                agent_id=_obs_aid,
                details=f"Tool result from: {name} (reused)",
                metadata={
                    "tool_name": name,
                    "result_preview": _truncate_for_metadata(result),
                    "reused": True,
                },
            )

    def _error(name: str, exc: Exception) -> None:
        if trace_tools:
            print(f"✖ {name} error: {exc}")
        if _obs is not None:
            from .observability import TimelineEventType

            _obs.record(
                TimelineEventType.TOOL_ERROR,
                agent_id=_obs_aid,
                details=f"Tool error in: {name}",
                metadata={"tool_name": name, "error": str(exc)[:500]},
            )

    # ------------------------------------------------------------------
    # Normalize optimize_tools parameter
    # ------------------------------------------------------------------
    _opt_config = None
    if optimize_tools is not None and optimize_tools is not False:
        from .tool_optimization import OptimizationLevel, ToolOptimizationConfig

        if optimize_tools is True:
            _opt_config = ToolOptimizationConfig(level=OptimizationLevel.MINIMAL)
        elif isinstance(optimize_tools, str):
            _opt_config = ToolOptimizationConfig(
                level=OptimizationLevel(optimize_tools),
            )
        elif isinstance(optimize_tools, ToolOptimizationConfig):
            _opt_config = optimize_tools
        else:
            _opt_config = ToolOptimizationConfig(level=OptimizationLevel.MINIMAL)

        from .tool_optimization import _resolve_config, require_semantic_dependencies

        # Validate the config and check optional dependencies before any MCP
        # server is connected.
        if _resolve_config(_opt_config).semantic_selection:
            require_semantic_dependencies()

    # ``approval`` is an ApprovalPolicy (gates the agent's own calls and
    # answers server-side gates) or a bare handler (server-side gates only).
    if approval is not None:
        from .approval import ApprovalHandler, ApprovalPolicy

        if not (isinstance(approval, (ApprovalPolicy, ApprovalHandler)) or callable(approval)):
            raise TypeError(
                "approval must be an ApprovalPolicy, an ApprovalHandler or a callable, "
                f"got {type(approval).__name__}"
            )

    # A HumanNode in the agent's graph asks the same reviewer; without
    # ``approval`` it has no handler and fails instead of approving.
    _human_handler: Any = None
    if approval is not None:
        from .approval import _human_node_handler

        _human_handler = _human_node_handler(approval)

    # Only create MCP client if there are servers to connect to
    tools: list[BaseTool] = []
    _promptise_multi = None  # track for cleanup

    # Also used by the cross-agent tools, which exist without any server.
    _enable_callbacks = trace_tools or _obs is not None
    _cb_before = _before if _enable_callbacks else None
    _cb_after = _after if _enable_callbacks else None
    _cb_error = _error if _enable_callbacks else None
    _wants_progress = trace_tools or events is not None or on_tool_progress is not None
    _cb_progress = _progress if _wants_progress else None

    if servers:
        from .mcp.client import MCPClient, MCPMultiClient, MCPToolAdapter

        clients: dict[str, MCPClient] = {}

        # Server-side approval gates ask the client's human through MCP
        # elicitation. Route those requests to the agent's approval handler;
        # without one, no elicitation support is declared and the server
        # denies the gated call (fail-closed).
        def _elicitation_callback_for(sname: str) -> Any:
            if approval is None:
                return None
            from .approval import approval_elicitation_callback

            return approval_elicitation_callback(
                approval,
                server_name=sname,
                in_flight=lambda: clients[sname].in_flight_calls,
                event_notifier=events,
            )

        for sname, spec in servers.items():
            if isinstance(spec, HTTPServerSpec):
                clients[sname] = MCPClient(
                    url=spec.url,
                    transport=spec.transport,
                    headers=spec.headers,
                    bearer_token=spec.bearer_token.get_secret_value()
                    if spec.bearer_token
                    else None,
                    # A verifiable identity is presented to servers without a
                    # bearer of their own, asked for on every request.
                    bearer_token_provider=identity_token_provider(identity, spec),
                    api_key=spec.api_key.get_secret_value() if spec.api_key else None,
                    elicitation_callback=_elicitation_callback_for(sname),
                )
            else:
                # StdioServerSpec
                clients[sname] = MCPClient(
                    transport="stdio",
                    command=spec.command,
                    args=spec.args,
                    env=spec.env,
                    cwd=spec.cwd,
                    elicitation_callback=_elicitation_callback_for(sname),
                )

        _promptise_multi = MCPMultiClient(clients)
        await _promptise_multi.__aenter__()

        # Every server's tools send the invoking caller's bearer token unless
        # its spec opts out, or has an API key that the caller's bearer
        # would otherwise override (HTTPServerSpec.forwards_caller_token).
        # stdio servers are included so the multi-client can warn that the
        # token cannot reach them.
        forward_to = [
            sname
            for sname, spec in servers.items()
            if not isinstance(spec, HTTPServerSpec) or spec.forwards_caller_token
        ]
        adapter = MCPToolAdapter(
            _promptise_multi,
            on_before=_cb_before,
            on_after=_cb_after,
            on_error=_cb_error,
            optimize=_opt_config,
            forward_caller_token=forward_to,
            on_progress=_cb_progress,
        )
        try:
            discovered = await adapter.as_langchain_tools()
            tools = list(discovered) if discovered else []
            if expose_resources or expose_prompts:
                from .mcp.client._context_tools import make_prompt_tools, make_resource_tools

                # Same caller-token forwarding as the MCP tools: a user's
                # read is judged by the server as that user, never the agent.
                _hooks: dict[str, Any] = {
                    "on_before": _cb_before,
                    "on_after": _cb_after,
                    "on_error": _cb_error,
                    "forward_caller_token": forward_to,
                }
                if expose_resources:
                    tools.extend(
                        await make_resource_tools(
                            _promptise_multi, taken={t.name for t in tools}, **_hooks
                        )
                    )
                if expose_prompts:
                    tools.extend(
                        await make_prompt_tools(
                            _promptise_multi, taken={t.name for t in tools}, **_hooks
                        )
                    )
        except MCPClientError as exc:
            # Clean up on failure
            try:
                await _promptise_multi.__aexit__(None, None, None)
            except Exception:
                logger.debug("MCP multi-client cleanup error", exc_info=True)
            _promptise_multi = None
            raise RuntimeError(
                f"Failed to initialize agent because tool discovery failed. Details: {exc}"
            ) from exc

    # Attach cross-agent tools if provided. They fire the trace / observer
    # callbacks themselves (with the delegation's own arguments and, for a
    # broadcast, the per-peer results).
    if cross_agents:
        tools.extend(
            make_cross_agent_tools(
                cross_agents,
                include_broadcast=include_broadcast,
                caller_identity=identity,
                timeout=delegation_timeout,
                max_delegation_depth=max_delegation_depth,
                on_before=_cb_before,
                on_after=_cb_after,
                on_error=_cb_error,
                # A broadcast must not reach a peer whose ask tool needs approval.
                requires_approval=getattr(approval, "requires_approval", None),
            )
        )

    # MCP and cross-agent tools report to trace_tools / observer on their own.
    # Tools added from here on do not; they are wrapped further down. Wrapping
    # a self-reporting tool again would print and record every call twice.
    _self_reporting_count = len(tools)

    # The code-action pattern REQUIRES a sandbox (the model writes a program we
    # run in a container). Auto-enable one — with no network, since the program
    # reaches the outside world only through the host-bridged tools.
    _ca_name = (
        agent_pattern
        if isinstance(agent_pattern, str)
        else (pattern if isinstance(pattern, str) else None)
    )
    _is_code_action = _ca_name == "code-action"

    async def _close_mcp() -> None:
        if _promptise_multi is not None:
            try:
                await _promptise_multi.__aexit__(None, None, None)
            except Exception:
                logger.debug("MCP multi-client cleanup error", exc_info=True)

    _code_action_cfg = None
    if code_action is not None:
        from .engine.code_action import CodeActionConfig

        try:
            if not _is_code_action:
                raise ValueError("code_action= is only valid with agent_pattern='code-action'")
            _code_action_cfg = (
                code_action
                if isinstance(code_action, CodeActionConfig)
                else CodeActionConfig.model_validate(dict(code_action))
            )
        except ValueError:
            await _close_mcp()
            raise
    if _is_code_action and not sandbox:
        sandbox = {"network": "none"}

    # Attach sandbox tools if enabled. There is no fallback: an agent that
    # asked for a sandbox and cannot get one is not built.
    sandbox_manager = None
    sandbox_session = None
    if sandbox:
        from .sandbox import SandboxManager
        from .sandbox.tools import create_sandbox_tools

        print("[promptise] Initializing sandbox environment...")
        try:
            # Raises on an invalid config (unknown keys, bad values) or a
            # missing ``docker`` package.
            sandbox_manager = SandboxManager(sandbox)
            if _is_code_action:
                # code-action creates a fresh session per run and does NOT expose
                # the sandbox meta-tools to the agent. Probe once so we fail fast
                # with a clear error if Docker is unavailable.
                _probe = await sandbox_manager.create_session()
                await _probe.cleanup()
                print(
                    "[promptise] Sandbox ready for code-action "
                    f"(backend: {sandbox_manager.config.backend})"
                )
            else:
                sandbox_session = await sandbox_manager.create_session()
                try:
                    sandbox_tools = create_sandbox_tools(sandbox_session)
                except Exception:
                    await sandbox_session.cleanup()
                    raise
                tools.extend(sandbox_tools)
                print(
                    f"[promptise] Sandbox ready: {len(sandbox_tools)} sandbox tools added "
                    f"(backend: {sandbox_manager.config.backend})"
                )
        except ValueError:
            await _close_mcp()
            raise
        except Exception as e:
            await _close_mcp()
            requested_by = (
                "agent_pattern='code-action'" if _is_code_action else "sandbox=" + repr(sandbox)
            )
            raise RuntimeError(
                f"{requested_by} requires a working Docker sandbox, "
                f"but it could not be initialized: {e}"
            ) from e

    # code-action: a factory that yields a fresh sandbox session per run.
    _code_action_factory: Any | None = None
    if _is_code_action and sandbox_manager is not None:
        _ca_mgr = sandbox_manager

        async def _code_action_factory() -> Any:
            return await _ca_mgr.create_session()

    # ------------------------------------------------------------------
    # Memory: normalize provider (actual wrapping happens after graph)
    # ------------------------------------------------------------------
    _memory_provider = None
    _memory_auto_store = memory_auto_store
    if memory_max_results < 1:
        raise ValueError(f"memory_max_results must be >= 1 (got {memory_max_results})")
    if not 0.0 <= memory_min_score <= 1.0:
        raise ValueError(f"memory_min_score must be between 0.0 and 1.0 (got {memory_min_score})")
    if memory_timeout <= 0:
        raise ValueError(f"memory_timeout must be > 0 seconds (got {memory_timeout})")
    if memory is not None:
        from .memory import MemoryProvider

        if isinstance(memory, MemoryProvider):
            _memory_provider = memory
        elif isinstance(memory, dict):
            # Config dict from superagent — extract provider settings
            _memory_provider = _build_provider_from_config(memory)
        if _memory_provider is None:
            raise TypeError(
                f"Unrecognized memory type: {type(memory).__name__}. "
                f"Expected a MemoryProvider instance or config dict."
            )

    # Append extra tools (native and LangChain tools, runtime meta-tools)
    tools.extend(_extra_tools)

    # MCP and cross-agent tools report to trace_tools / observer themselves;
    # give every other tool (sandbox, extra_tools) the same callbacks.
    if (trace_tools or _obs is not None) and len(tools) > _self_reporting_count:
        tools[_self_reporting_count:] = [
            _TracedTool(t, _before, _after, _error) for t in tools[_self_reporting_count:]
        ]

    if not tools:
        # A library never writes to stdout: the notice used to be a bare
        # print, which landed in the application's output (and in a stdio
        # MCP server's protocol stream) on every build -- e.g. once per
        # mission evaluation, whose judge is built without servers.  An
        # agent built without servers has no tools by design; configured
        # servers that yield none is worth a warning.
        if servers:
            logger.warning(
                "No tools discovered from MCP servers %s; agent will run without tools.",
                ", ".join(sorted(servers)),
            )
        else:
            logger.debug("Agent built without servers or tools.")

    chat: Runnable[Any, Any] = _normalize_model(model)

    # Handle Prompt/PromptSuite as instructions
    _prompt_config = None
    if instructions is not None and not isinstance(instructions, str):
        try:
            from .prompts.core import Prompt
            from .prompts.suite import PromptSuite

            if isinstance(instructions, (Prompt, PromptSuite)):
                _prompt_config = instructions
                # The static render: the cache fingerprint, the context
                # engine's identity budget, and the fallback when a
                # per-request render fails.  The model gets the per-request
                # render instead (see _inject_prompt_context).
                sys_prompt = _static_prompt_text(instructions)
            else:
                sys_prompt = str(instructions)
        except ImportError:
            sys_prompt = str(instructions)
    elif flow is not None:
        # The flow supplies the prompt; don't append the generic default.
        sys_prompt = instructions or ""
    else:
        sys_prompt = instructions or DEFAULT_SYSTEM_PROMPT

    # A Prompt as instructions is rendered per request, with its context
    # providers, and sent as the agent's prompt on every call.  The graph
    # carries no copy of it, so the model sees the prompt once.
    _instructions_text = sys_prompt
    if _prompt_config is not None:
        sys_prompt = ""

    # ----------------------------------------------------------------------
    # Build the PromptGraph engine (replaces LangGraph).
    # ----------------------------------------------------------------------

    from .engine.compaction import ContextCompaction

    _compaction = (
        ContextCompaction.coerce(context_compaction) if context_compaction is not None else None
    )

    # Take the context window from the chat model's profile metadata.
    if context_engine is not None and hasattr(context_engine, "_apply_model_profile"):
        context_engine._apply_model_profile(chat)

    def _gate_node_tools(graph: Any, graph_tools: list[BaseTool]) -> None:
        """Give the tools a custom graph's nodes carry the agent's gates.

        ``PromptNode("act", tools=[wire_money])`` in a graph passed as
        ``agent_pattern`` holds its own tool objects, which never went
        through the wrapping above: without this, such a tool would run
        with no approval request and its result would not be scanned.
        """
        nodes = getattr(graph, "nodes", None)
        if not isinstance(nodes, dict):
            return
        by_name = {t.name: t for t in graph_tools}
        for node in nodes.values():
            own = getattr(node, "tools", None)
            if not own or not isinstance(own, list):
                continue
            # Wrap from the originals, so a graph used for two agents is not
            # wrapped twice.
            originals = node.__dict__.setdefault("_ungated_tools", list(own))
            gated: list[BaseTool] = []
            for original in originals:
                name = getattr(original, "name", None)
                if name in by_name:
                    gated.append(by_name[name])
                    continue
                wrapped = [original]
                if approval is not None:
                    from .approval import ApprovalPolicy, wrap_tools_with_approval

                    if isinstance(approval, ApprovalPolicy):
                        wrapped = wrap_tools_with_approval(
                            wrapped, approval, event_notifier=events, agent_id=_obs_aid
                        )
                if guardrails is not None and getattr(guardrails, "scan_tool_results", False):
                    from .guardrails import wrap_tools_with_guardrails

                    wrapped = wrap_tools_with_guardrails(
                        wrapped, guardrails, event_notifier=events, report_scope=_report_scope
                    )
                gated.extend(wrapped)
            node.tools = gated

    def _build_graph(graph_tools: list[BaseTool]) -> Runnable[Any, Any]:
        """Build a PromptGraph engine with the given tools."""
        # Resolve agent_pattern (with backward compat for pattern)
        _pattern = agent_pattern or pattern

        # Priority 1: node_pool — build autonomous graph from pool
        if node_pool:
            graph = PromptGraph.from_pool(
                _with_graph_blocks(node_pool, graph_blocks),
                system_prompt=sys_prompt,
                name="autonomous",
            )
        # Priority 2: PromptGraph instance passed directly
        elif isinstance(_pattern, PromptGraph):
            graph = _pattern
            # If autonomous mode and no edges, wrap in AutonomousNode — but
            # only when there is a choice to make.  A single node runs as
            # is: wrapping it makes a planner re-pick it after its answer.
            if graph.mode == "autonomous" and not graph.edges:
                pool = list(graph.nodes.values())
                if len(pool) > 1:
                    graph = PromptGraph.from_pool(pool, system_prompt=sys_prompt)
                elif pool and not graph.entry:
                    graph.set_entry(pool[0].name)
        # Priority 3: String pattern name
        elif isinstance(_pattern, str):
            builders = {
                # The single-node patterns: the run's limit is the node's
                # limit, so N allows N model calls.
                "react": lambda: PromptGraph.react(
                    tools=graph_tools,
                    system_prompt=sys_prompt,
                    blocks=graph_blocks,
                    max_node_iterations=max_agent_iterations,
                ),
                "managed": lambda: PromptGraph.managed(
                    tools=graph_tools,
                    system_prompt=sys_prompt,
                    blocks=graph_blocks,
                    max_node_iterations=max_agent_iterations,
                ),
                "code-action": lambda: PromptGraph.code_action(
                    tools=graph_tools,
                    system_prompt=sys_prompt,
                    blocks=graph_blocks,
                    sandbox_factory=_code_action_factory,
                    **(_code_action_cfg.model_dump() if _code_action_cfg else {}),
                ),
                "verify": lambda: PromptGraph.verify(
                    tools=graph_tools, system_prompt=sys_prompt, blocks=graph_blocks
                ),
                "peoatr": lambda: PromptGraph.peoatr(
                    tools=graph_tools, system_prompt=sys_prompt, blocks=graph_blocks
                ),
                "research": lambda: PromptGraph.research(
                    search_tools=graph_tools, system_prompt=sys_prompt, blocks=graph_blocks
                ),
                "autonomous": lambda: PromptGraph.autonomous(
                    tools=graph_tools, system_prompt=sys_prompt, blocks=graph_blocks
                ),
                "deliberate": lambda: PromptGraph.deliberate(
                    tools=graph_tools, system_prompt=sys_prompt, blocks=graph_blocks
                ),
                "debate": lambda: PromptGraph.debate(
                    tools=graph_tools, system_prompt=sys_prompt, blocks=graph_blocks
                ),
            }
            # _check_agent_pattern() validated the name at the top of build_agent.
            graph = builders[_pattern]()
        # Priority 4: Duck-type PromptGraph-like object
        elif _pattern is not None and hasattr(_pattern, "_nodes"):
            graph = _pattern
        # Default: ReAct.  Its one node runs once per model call, so the
        # run's limit is the node's limit too (the node's own default of 15
        # would otherwise stop a run below max_agent_iterations).
        else:
            graph = PromptGraph.react(
                tools=graph_tools,
                system_prompt=sys_prompt,
                blocks=graph_blocks,
                max_node_iterations=max_agent_iterations,
            )

        _gate_node_tools(graph, graph_tools)

        from langchain_core.language_models import BaseChatModel

        return cast(
            Runnable[Any, Any],
            PromptGraphEngine(
                graph=graph,
                model=cast(BaseChatModel, chat),
                max_iterations=max_agent_iterations,
                # No engine-wide per-node ceiling: each node's own budget
                # applies, and max_agent_iterations caps the run.
                tool_summary=tool_summary,
                # HumanNode steps ask the agent's approval handler.
                human_handler=_human_handler,
                # inject_tools nodes in a custom graph get these tools
                tools=graph_tools,
                compaction=_compaction,
                # Calls answered from an earlier result never reach a tool
                # wrapper; the engine reports them to trace_tools / observer.
                hooks=[_ReusedToolReporter(_reused)] if _enable_callbacks else None,
            ),
        )

    # ------------------------------------------------------------------
    # Wrap tools with approval gates if configured
    # ------------------------------------------------------------------
    # (A bare handler only answers server-side gates; see the MCP clients above.)
    adaptive_config = _resolve_adaptive(adaptive)
    _adaptive_holder: list[Any] = []  # filled once the manager exists (below)
    if approval is not None:
        from .approval import ApprovalPolicy, wrap_tools_with_approval

        if isinstance(approval, ApprovalPolicy):
            if (
                adaptive_config is not None
                and _memory_provider is not None
                and adaptive_config.learn_from_approval_denials
            ):
                import copy

                from .strategy import _DenialLearningHandler

                # A copy, so a policy shared with other agents isn't rewired.
                approval = copy.copy(approval)
                approval.handler = _DenialLearningHandler(approval.handler, _adaptive_holder)
            tools = wrap_tools_with_approval(
                tools, approval, event_notifier=events, agent_id=_obs_aid
            )

    # ------------------------------------------------------------------
    # Guardrails: ``True`` is the default scanner; scan tool results when
    # the scanner asks for it (outermost wrapper, so it sees what the
    # model would see)
    # ------------------------------------------------------------------
    if guardrails is True:
        from .guardrails import PromptiseSecurityScanner

        guardrails = PromptiseSecurityScanner.default()
    elif guardrails is False:
        guardrails = None
    if guardrails is not None and getattr(guardrails, "scan_tool_results", False):
        if not hasattr(guardrails, "check_tool_result"):
            raise TypeError(
                "guardrails has scan_tool_results=True but no check_tool_result() method"
            )
        from .guardrails import wrap_tools_with_guardrails

        tools = wrap_tools_with_guardrails(
            tools, guardrails, event_notifier=events, report_scope=_report_scope
        )

    # ------------------------------------------------------------------
    # Semantic tool selection: index every tool and add the fallback. The
    # graph carries all of them; at run time a selector narrows what each
    # model call is offered (PromptiseAgent._with_tool_selection).
    # ------------------------------------------------------------------
    _tool_index = None
    _semantic_config = None
    if _opt_config is not None:
        from .tool_optimization import ToolIndex, _RequestMoreToolsTool, _resolve_config

        resolved = _resolve_config(_opt_config)
        if resolved.semantic_selection and tools:
            try:
                # The fallback's name is reserved: a server tool of that name
                # would take its place in the index and hide the real one.
                from .tool_optimization import REQUEST_MORE_TOOLS

                impostors = [t.name for t in tools if t.name == REQUEST_MORE_TOOLS]
                if impostors:
                    logger.warning(
                        "Leaving out a tool named %r: the name is reserved for the "
                        "semantic tool selection fallback",
                        REQUEST_MORE_TOOLS,
                    )
                    tools = [t for t in tools if t.name != REQUEST_MORE_TOOLS]
                _tool_index = ToolIndex(tools, model_name_or_path=resolved.embedding_model)
            except BaseException:
                # Don't leave MCP server connections (stdio subprocesses) behind.
                if _promptise_multi is not None:
                    with contextlib.suppress(Exception):
                        await _promptise_multi.__aexit__(None, None, None)
                raise
            _semantic_config = resolved
            if resolved.always_include_fallback:
                tools.append(
                    _RequestMoreToolsTool(
                        tool_index=_tool_index,
                        top_k=resolved.semantic_top_k,
                        context_turns=resolved.semantic_context_turns,
                    )
                )

    graph = _build_graph(tools)

    # ------------------------------------------------------------------
    # Prepare observability components (no wrapping — passed to agent)
    # ------------------------------------------------------------------
    _callback_handler = None
    _collector = None
    _observe_cfg = None
    _created_transporters: list[Any] = []

    if observe is not None and observe is not False:
        from .observability_config import ObservabilityConfig

        # Normalize observe=True / a .superagent dict to a config
        if observe is True:
            _observe_cfg = ObservabilityConfig()
        elif isinstance(observe, ObservabilityConfig):
            _observe_cfg = observe
        elif isinstance(observe, Mapping):
            _observe_cfg = _observability_config_from_mapping(observe)
        else:
            raise TypeError(
                f"observe must be a bool, ObservabilityConfig or dict, got {type(observe).__name__}"
            )

    if _observe_cfg is not None:
        from .callback_handler import PromptiseCallbackHandler
        from .observability import ObservabilityCollector

        # Create or reuse the collector
        if _obs is not None:
            _collector = _obs
        else:
            from .observability import redact_sensitive

            # Tool arguments, tool results, error messages and prompt text
            # are recorded and exported to reports, logs and trace backends:
            # scrub credentials and common PII from them first.
            _collector = ObservabilityCollector(
                session_name=_observe_cfg.session_name,
                max_entries=_observe_cfg.max_entries,
                sanitizer=redact_sensitive if _observe_cfg.redact_sensitive else None,
            )

        # Create the callback handler
        _agent_id = _obs_aid or "agent"
        _callback_handler = PromptiseCallbackHandler(
            _collector,
            agent_id=_agent_id,
            record_prompts=_observe_cfg.record_prompts,
            level=_observe_cfg.level,
            record_tool_io=_observe_cfg.record_tool_io,
        )

        # Create and register transporters from config.  ObserveLevel.OFF
        # records nothing, so it gets none (no empty report on shutdown).
        from .observability_config import ObserveLevel as _ObserveLevel
        from .observability_transporters import create_transporters

        if _observe_cfg.level != _ObserveLevel.OFF:
            _created_transporters = create_transporters(_observe_cfg, _collector)

    # ------------------------------------------------------------------
    # Construct unified PromptiseAgent — no wrapper chain needed
    # ------------------------------------------------------------------
    # Resolve model name string for prompt context
    _model_name: str | None = None
    if isinstance(model, str):
        _model_name = model
    elif isinstance(model, Model):
        _model_name = model.spec
    else:
        # Try to extract from BaseChatModel
        _model_name = getattr(model, "model_name", None) or getattr(model, "model", None)
        if _model_name is not None:
            _model_name = str(_model_name)

    agent = PromptiseAgent(
        inner=graph,
        handler=_callback_handler,
        collector=_collector,
        observe_config=_observe_cfg,
        transporters=_created_transporters,
        memory_provider=_memory_provider,
        memory_max=memory_max_results,
        memory_min_score=memory_min_score,
        memory_timeout=memory_timeout,
        memory_auto_store=_memory_auto_store,
        mcp_multi=_promptise_multi,
        model_name=_model_name,
        prompt_config=_prompt_config,
        conversation_store=conversation_store,
        conversation_max_messages=conversation_max_messages,
        tool_index=_tool_index,
        tool_optimization=_semantic_config,
        tools=list(tools),
        guardrails=guardrails,
        cache=cache,
        approval=approval,
        event_notifier=events,
    )

    # Attach the federated identity (if any) for downstream/tool auth.
    agent.identity = identity
    agent._actor_id = observer_agent_id

    # Set invocation timeout
    if max_invocation_time > 0:
        agent._max_invocation_time = max_invocation_time

    # Set up adaptive strategy manager
    if adaptive_config is not None:
        if _memory_provider is None:
            logger.warning("adaptive is set but memory is not: adaptive strategy is disabled")
        else:
            from .strategy import AdaptiveStrategyManager

            agent._strategy_manager = AdaptiveStrategyManager(
                config=adaptive_config,
                memory=_memory_provider,
                # The model itself: an instance's bare model_name may not resolve.
                agent_model=model.spec if isinstance(model, Model) else model,
                guardrails=guardrails,
                tool_names=[t.name for t in tools],
            )
            _adaptive_holder.append(agent._strategy_manager)

    # Wire context engine
    if context_engine is not None:
        agent._context_engine = context_engine

    from .fallback import FallbackChain

    if isinstance(model, FallbackChain):
        agent._fallback_chain = model

    # Wire event notifier to the cache (tool events come from the agent's
    # own tool-event handler, independent of observability)
    if events is not None:
        if cache is not None:
            cache._event_notifier = events
        # Auto-start the notifier
        await events.start()

    # Store raw instructions for context engine and cache fingerprinting
    agent._raw_instructions = (
        _instructions_text if isinstance(_instructions_text, str) else str(instructions or "")
    )

    # Attach conversation flow if provided
    if _flow_sessions is not None:
        agent._flows = _flow_sessions

    # Attach sandbox for cleanup on shutdown
    if sandbox_session is not None:
        agent._sandbox_session = sandbox_session
    if sandbox_manager is not None:
        agent._sandbox_manager = sandbox_manager

    if _run_harness is not None:
        agent._run_harness = _run_harness
        _run_harness.agent_built(agent)

    return agent


def _observability_config_from_mapping(raw: Mapping[str, Any]) -> Any:
    """Build an :class:`ObservabilityConfig` from a ``.superagent``-style dict.

    Unknown keys raise ``TypeError`` rather than being dropped, so a typo
    in a config file is not silently ignored.
    """
    from .observability_config import ObservabilityConfig, ObserveLevel, TransporterType

    values = dict(raw)
    if "level" in values and not isinstance(values["level"], ObserveLevel):
        values["level"] = ObserveLevel(str(values["level"]).lower())
    if "transporters" in values:
        values["transporters"] = [
            t if isinstance(t, TransporterType) else TransporterType(str(t).lower())
            for t in values["transporters"]
        ]
    return ObservabilityConfig(**values)


def _tool_definitions_text(tools: Sequence[BaseTool]) -> str:
    """Tool names, descriptions and argument schemas, as the model receives them.

    Used to count the tool definitions toward a ContextEngine budget.
    """
    lines: list[str] = []
    for t in tools:
        schema: Any = {}
        try:
            args_schema = getattr(t, "args_schema", None)
            if isinstance(args_schema, dict):
                schema = args_schema
            elif args_schema is not None and hasattr(args_schema, "model_json_schema"):
                schema = args_schema.model_json_schema()
        except Exception:
            schema = {}
        lines.append(f"{t.name}: {t.description or ''} {json.dumps(schema, default=str)}")
    return "\n".join(lines)


def _resolve_adaptive(adaptive: Any) -> Any | None:
    """The enabled :class:`AdaptiveStrategyConfig` for ``build_agent(adaptive=...)``, or ``None``."""
    if adaptive is None or adaptive is False:
        return None
    from .strategy import AdaptiveStrategyConfig

    if adaptive is True:
        config = AdaptiveStrategyConfig(enabled=True)
    elif isinstance(adaptive, AdaptiveStrategyConfig):
        config = adaptive
    elif isinstance(adaptive, Mapping):
        config = AdaptiveStrategyConfig(**{"enabled": True, **adaptive})
    else:
        raise TypeError(
            f"adaptive must be a bool, AdaptiveStrategyConfig or dict (got {type(adaptive).__name__})"
        )
    return config if config.enabled else None


def _build_provider_from_config(config: dict[str, Any]) -> Any:
    """Build a MemoryProvider from a superagent config dict."""
    from .memory import InMemoryProvider

    provider_type = config.get("provider", config.get("backend", "in_memory"))

    if provider_type == "mem0":
        from .memory import Mem0Provider

        return Mem0Provider(
            user_id=config.get("user_id", "default"),
            agent_id=config.get("agent_id"),
            config=config.get("config"),
        )
    elif provider_type == "chroma":
        from .memory import ChromaProvider

        return ChromaProvider(
            collection_name=config.get("collection", "agent_memory"),
            persist_directory=config.get("persist_directory"),
        )
    else:
        # in_memory or legacy backends (file, sqlite) → InMemoryProvider
        return InMemoryProvider()
