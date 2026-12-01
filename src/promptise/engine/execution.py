"""PromptGraphEngine — adaptive graph traversal with runtime self-modification.

The engine traverses a ``PromptGraph``, executing nodes and following
edges.  It provides composable reasoning patterns, parallel tool
execution, and production safety features.

The engine exposes the standard agent interface:
- ``ainvoke(input, config=config)`` → ``{"messages": [...]}``
- ``astream(input, config=config)`` → ``{"messages": [...]}`` after every node
- ``astream_events(input, config=config, version="v2")`` → event stream

All three drive one traversal loop, so a streamed run executes exactly what
``ainvoke()`` would: the same hooks, flags, model calls and tool calls.

A run that ends on a failed node — a model call the provider rejected, a
CRITICAL node error, a RETRYABLE node out of attempts — raises
:class:`GraphExecutionError` (chained to the provider exception) instead of
returning the conversation as if it were an answer.  Node-level errors stay
recorded in ``GraphState.node_history`` / ``ExecutionReport`` for hooks and
observability; a graph that routes a failure to a handler node that
succeeds is not a failed run.  A run that an iteration limit stops in the
middle of a tool loop, before the model saw its tool results, raises
:class:`GraphIterationLimitError` instead of returning a tool result as the
answer.  A hook that ends the run there (``BudgetHook`` when the run goes
over its budget, ``CycleDetectionHook``) raises :class:`GraphStoppedError`
(:class:`GraphBudgetExceededError` for a budget) for the same reason.

Key features:
- **Adaptive traversal**: nodes can modify the graph at runtime
- **Per-invocation isolation**: each ``ainvoke()`` works on a graph copy
- **Hook system**: pre_node, post_node for developer interception
- **Rich observability**: per-node NodeResult with full execution trace
- **Tool auto-execution**: PromptNodes with tools loop until LLM stops
- **Safety**: iteration limits, stuck-node recovery, cycle detection
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from .base import BaseNode
from .code_action import CallBudgetFailure
from .graph import PromptGraph
from .hooks import BudgetHook
from .nodes import failure_cause, record_failure
from .state import ExecutionReport, GraphMutation, GraphState, NodeEvent, NodeFlag, NodeResult

logger = logging.getLogger("promptise.engine")


def _model_may_jump_to(graph: PromptGraph, node: BaseNode, target: str) -> bool:
    """Whether model output may send the run from *node* straight to *target*.

    Any node of the graph (or ``"__end__"``), as documented, unless the graph
    has a ``HumanNode`` or ``GuardNode``. Those are checks the graph's author
    put on the path, and model output (which a tool result or a web page can
    steer) must not route around them: in such a graph the model can only
    pick among the node's declared successors.
    """
    if target != "__end__" and not graph.has_node(target):
        return False
    from .nodes import GuardNode, HumanNode

    if not any(isinstance(n, (GuardNode, HumanNode)) for n in graph.nodes.values()):
        return True
    declared = {e.to_node for e in graph.get_edges_from(node.name)}
    declared.update(node.transitions.values())
    if node.default_next:
        declared.add(node.default_next)
    return target in declared or (target == "__end__" and not declared)


class GraphExecutionError(RuntimeError):
    """A graph run ended on a node failure the graph did not recover from.

    Raised by :meth:`PromptGraphEngine.ainvoke` and, after their output, by
    :meth:`PromptGraphEngine.astream` and :meth:`PromptGraphEngine.astream_events`.  The provider exception (a
    rejected API key, a network failure…) is chained as ``__cause__`` when
    the node recorded one.  ``PromptiseAgent.ainvoke()`` lets it propagate,
    so a broken credential is an exception at the call site, never an
    "answer" that echoes the question.

    Attributes:
        graph_name: Name of the graph that failed.
        node_name: Node whose failure ended the run.
        error: The node's recorded error text.
        report: The :class:`ExecutionReport` of the failed run.
    """

    def __init__(
        self,
        graph_name: str,
        node_name: str,
        error: str,
        *,
        report: ExecutionReport | None = None,
    ) -> None:
        super().__init__(f"Graph {graph_name!r} failed at node {node_name!r}: {error}")
        self.graph_name = graph_name
        self.node_name = node_name
        self.error = error
        self.report = report


class GraphIterationLimitError(GraphExecutionError):
    """A run hit an iteration limit in the middle of a tool loop.

    The model asked for tools, the limit stopped the run before it saw their
    results, so there is no answer: the last message is a tool result.
    Raised instead of returning that tool result as if it were the agent's
    answer.  A subclass of :class:`GraphExecutionError`.

    Which limit: the node's own budget (``PromptNode(max_iterations=...)``,
    capped by the engine's ``max_node_iterations`` when one is set; the
    ``reason`` node of ``build_agent``'s ``react`` and ``managed`` graphs
    gets ``max_agent_iterations``) or
    the engine's ``max_iterations`` for the whole run
    (``build_agent(max_agent_iterations=...)``).

    Attributes:
        limit: The limit that was reached.
        pending_tools: Names of the tools whose results the model never saw.
    """

    def __init__(
        self,
        graph_name: str,
        node_name: str,
        error: str,
        *,
        limit: int,
        pending_tools: list[str],
        report: ExecutionReport | None = None,
    ) -> None:
        super().__init__(graph_name, node_name, error, report=report)
        self.limit = limit
        self.pending_tools = pending_tools


class GraphStoppedError(GraphExecutionError):
    """A hook ended a run in the middle of a tool loop.

    A hook ends a run by setting ``state.current_node = "__end__"``
    (:class:`~promptise.engine.hooks.CycleDetectionHook`, or a custom hook).
    When that happens after the model asked for tools and before it saw their
    results, there is no answer: the last message is a tool result.  Raised
    instead of returning that tool result as the agent's answer, like
    :class:`GraphIterationLimitError`.  A hook stop after the model answered
    returns the answer as usual.

    Attributes:
        reason: Why the run stopped (the hook's ``NodeResult.error`` when it
            set one, e.g. ``"Token budget exceeded: 5078/5000 tokens"``).
        stopped_by: Class name of the hook that ended the run.
        pending_tools: Names of the tools whose results the model never saw.
    """

    def __init__(
        self,
        graph_name: str,
        node_name: str,
        error: str,
        *,
        reason: str,
        stopped_by: str,
        pending_tools: list[str],
        report: ExecutionReport | None = None,
    ) -> None:
        super().__init__(graph_name, node_name, error, report=report)
        self.reason = reason
        self.stopped_by = stopped_by
        self.pending_tools = pending_tools


class GraphBudgetExceededError(GraphStoppedError):
    """A :class:`~promptise.engine.hooks.BudgetHook` stopped a run over its
    token or cost budget before the model gave an answer.

    A subclass of :class:`GraphStoppedError` (and so of
    :class:`GraphExecutionError`); ``reason`` says which budget and by how
    much.
    """


class CodeActionBudgetError(GraphExecutionError):
    """A code-action run could not do the whole job within ``max_tool_calls``.

    Raised when the last program the model wrote reached the per-program
    tool-call cap, or when, after a program reached it, the model answered
    that the job cannot be done in fewer calls.  The run has no answer: a
    partial result computed from part of the data is never returned.

    A subclass of :class:`GraphExecutionError`, so existing
    ``except GraphExecutionError`` handlers still catch it.  Raise
    ``max_tool_calls`` (``CodeActionConfig(max_tool_calls=...)``), or give
    the agent a tool that returns many records per call.

    Attributes:
        max_tool_calls: The per-program cap the run hit.
        attempts: How many programs the model wrote.
    """

    def __init__(
        self,
        graph_name: str,
        node_name: str,
        error: str,
        *,
        max_tool_calls: int,
        attempts: int,
        report: ExecutionReport | None = None,
    ) -> None:
        super().__init__(graph_name, node_name, error, report=report)
        self.max_tool_calls = max_tool_calls
        self.attempts = attempts


def _unseen_calls(names: list[str]) -> str:
    """'a call to x whose result ...' or 'calls to x and y whose results ...'."""
    if len(names) == 1:
        return f"a call to {names[0]} whose result the model never saw"
    listed = ", ".join(names[:-1]) + f" and {names[-1]}"
    return f"calls to {listed} whose results the model never saw"


def _ends_on_answer(messages: list[Any]) -> bool:
    """Whether *messages* end on a model answer: an ``AIMessage`` with text
    and no tool calls."""
    if not messages:
        return False
    last = messages[-1]
    return (
        isinstance(last, AIMessage)
        and bool(last.content)
        and not last.tool_calls
        and not last.invalid_tool_calls
    )


def _pending_tools(messages: list[Any]) -> list[str] | None:
    """Tools whose results end *messages* unanswered, or ``None`` when the
    conversation ends on an answer (anything but a tool exchange).

    The tools are those of the trailing tool results: a model turn's calls,
    and calls a ``ToolNode(tool_selector=...)`` made without one (its
    ``ToolMessage`` carries the tool's ``name``).  A model turn that asked
    for tools that never ran names its calls.
    """
    if not messages:
        return None
    last = messages[-1]
    if isinstance(last, AIMessage):
        calls = [*last.tool_calls, *last.invalid_tool_calls]
        if not calls:
            return None
        return list(dict.fromkeys(str(tc.get("name") or "?") for tc in calls))
    if not isinstance(last, ToolMessage):
        return None
    asked = {
        tc.get("id"): str(tc.get("name") or "?")
        for message in messages
        if isinstance(message, AIMessage)
        for tc in [*message.tool_calls, *message.invalid_tool_calls]
    }
    names: list[str] = []
    for message in reversed(messages):
        if not isinstance(message, ToolMessage):
            break
        names.append(asked.get(message.tool_call_id) or message.name or "?")
    return list(dict.fromkeys(reversed(names)))


class PromptGraphEngine:
    """Adaptive graph traversal engine.

    Traverses a ``PromptGraph`` by executing nodes and following edges.
    The graph is copied per invocation so concurrent calls are safe
    and runtime mutations don't affect the original graph.

    Args:
        graph: The graph to traverse.
        model: LangChain ``BaseChatModel`` for LLM calls.
        max_iterations: Maximum node executions per run: ``N`` allows
            exactly ``N`` (in the ReAct graph, ``N`` model calls).
        max_node_iterations: Optional engine-wide ceiling on how many times a
            single node can execute in one run (each tool-loop round
            counts).  ``None`` (the default) leaves each node's own
            ``max_iterations`` in charge; with a value, the lower of the
            two applies.  When a node has used its budget, the engine does
            not run it again: it
            follows the node's ``"error"`` transition, else an ``__error__``
            node, else ends the run.  A run that ends this way (or on
            ``max_iterations``) in the middle of a tool loop raises
            :class:`GraphIterationLimitError`: the model never answered.
        hooks: List of hook instances for interception.
        allow_self_modification: Allow the LLM to modify the graph
            via structured output ``_graph_action`` fields.
        max_mutations_per_run: Cap on graph mutations per run.
        tools: Tools for nodes with ``inject_tools=True`` (``build_agent``
            passes the MCP tools it discovered).  Tools set on the graph's
            nodes are added to them.
        compaction: :class:`~promptise.engine.compaction.ContextCompaction`
            settings for nodes that compact (``context_scope="auto"`` /
            ``"ledger"``) and set none of their own.
        tool_summary: The "Available tools" block that ``PromptNode`` nodes with
            tools add to their system prompt when they set no
            ``tool_summary`` of their own: ``"off"`` (``None``, the
            default), ``"names"`` or ``"full"``.  The model receives the
            tool definitions either way.
        human_handler: The async ``handler(prompt, state) -> bool`` that
            ``HumanNode`` nodes ask (put in ``config["_human_handler"]``
            unless the run's config has one).  Without a handler a
            ``HumanNode`` fails instead of approving.
    """

    def __init__(
        self,
        graph: PromptGraph,
        model: BaseChatModel,
        *,
        max_iterations: int = 50,
        max_node_iterations: int | None = None,
        hooks: list[Any] | None = None,
        allow_self_modification: bool = True,
        max_mutations_per_run: int = 10,
        lightweight_model: BaseChatModel | None = None,
        tools: list[Any] | None = None,
        compaction: Any | None = None,
        tool_summary: str | None = None,
        human_handler: Any | None = None,
    ) -> None:
        from .nodes import _check_tool_summary

        self.tool_summary = _check_tool_summary(tool_summary)
        self.graph = graph
        self.tools = list(tools) if tools else []
        self.compaction = compaction
        self.model = model
        self.max_iterations = max_iterations
        self.max_node_iterations = max_node_iterations
        self.hooks = list(hooks) if hooks else []
        self.allow_self_modification = allow_self_modification
        self.max_mutations_per_run = max_mutations_per_run
        self.lightweight_model = lightweight_model
        self.human_handler = human_handler
        self._last_report: ExecutionReport | None = None

    # ──────────────────────────────────────────────────────────────────
    # Public entry points — all three drive the same traversal loop
    # ──────────────────────────────────────────────────────────────────

    async def ainvoke(
        self,
        input: dict[str, Any],
        config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run the graph to completion.

        Returns ``{"messages": [...]}`` matching the LangGraph contract.
        """
        messages: list[Any] = list(input.get("messages", []))
        async for _event, state in self._run(input, config, streaming=False):
            messages = state.messages
        return {"messages": messages}

    async def astream(
        self,
        input: dict[str, Any],
        config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[dict[str, Any]]:
        """Run the graph, yielding the conversation after every node.

        Each chunk is ``{"messages": [...]}`` -- the full message list once
        a node has finished (LangGraph's ``stream_mode="values"``).  The
        last chunk equals what :meth:`ainvoke` returns.  Nodes run exactly
        as in :meth:`ainvoke`: one model call per step, tool calls in
        parallel.  A run that ends on a failed node raises
        :class:`GraphExecutionError` after its chunks.
        """
        async for event, state in self._run(input, config, streaming=True):
            if event is None:
                yield {"messages": list(state.messages)}

    async def astream_events(
        self,
        input: dict[str, Any],
        *,
        config: dict[str, Any] | None = None,
        version: str = "v2",
        **kwargs: Any,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream execution events matching LangGraph v2 format.

        Yields event dicts consumed by ``PromptiseAgent.astream_with_tools()``:

        - ``on_chat_model_stream`` -- one per model chunk; ``data["chunk"]``
          is the ``AIMessageChunk``.
        - ``on_tool_start`` / ``on_tool_end`` / ``on_tool_error`` -- one
          start and one end per tool call, sharing a ``run_id``.
          ``on_tool_end`` carries ``data["status"]`` (``"success"`` or
          ``"error"`` when the tool reported an error, e.g. an MCP
          ``ToolError``) and ``data["duration_ms"]``; ``on_tool_error``
          means the tool raised.
        - ``on_node_start``, ``on_node_end``, ``on_node_error`` (engine-specific).

        Nodes stream through :meth:`BaseNode.stream` and run exactly once:
        the events are a view of the same execution :meth:`ainvoke` does.
        """
        async for event, _state in self._run(input, config, streaming=True):
            if event is not None:
                yield event

    # ──────────────────────────────────────────────────────────────────
    # The traversal loop
    # ──────────────────────────────────────────────────────────────────

    def _prepare_config(self, config: dict[str, Any] | None) -> dict[str, Any]:
        """Copy *config* and add the engine's model, hooks and tools."""
        config = dict(config) if config else {}
        config["_engine_model"] = self.model
        config["_max_iterations"] = self.max_iterations
        config["_engine_hooks"] = self.hooks
        config["_allow_self_modification"] = self.allow_self_modification
        if self.compaction is not None and "_engine_compaction" not in config:
            config["_engine_compaction"] = self.compaction
        if self.tool_summary is not None and "_engine_tool_summary" not in config:
            config["_engine_tool_summary"] = self.tool_summary
        if self.human_handler is not None and config.get("_human_handler") is None:
            config["_human_handler"] = self.human_handler

        # Collect all tools from all nodes for runtime injection
        if "_engine_tools" not in config:
            all_tools: list = list(self.tools)
            seen_names: set[str] = {t.name for t in all_tools}
            for node_obj in self.graph.nodes.values():
                for tool in getattr(node_obj, "tools", []) or []:
                    if tool.name not in seen_names:
                        all_tools.append(tool)
                        seen_names.add(tool.name)
            config["_engine_tools"] = all_tools
        return config

    async def _run_node(
        self,
        node: BaseNode,
        state: GraphState,
        config: dict[str, Any],
        *,
        streaming: bool,
    ) -> AsyncIterator[dict[str, Any] | NodeResult]:
        """Execute *node* once; yield its stream events, then its ``NodeResult``.

        The result is always the last item.  With ``streaming=False`` the
        node runs through ``execute()`` and only the result is yielded.
        """
        if not streaming:
            try:
                yield await node.execute(state, config)
            except Exception as exc:
                result = NodeResult(
                    node_name=node.name,
                    node_type=type(node).__name__.lower(),
                    iteration=state.iteration,
                )
                record_failure(result, exc)
                logger.error("Node %r execution failed: %s", node.name, exc)
                yield result
            return

        result_opt: NodeResult | None = None
        try:
            async for event in node.stream(state, config):
                if event.event == "on_node_end" and isinstance(
                    event.data.get("result"), NodeResult
                ):
                    result_opt = event.data["result"]
                    continue
                if event.event in ("on_node_start", "on_node_end"):
                    # The engine emits its own node boundaries.
                    continue
                yield {
                    "event": event.event,
                    "name": event.node_name,
                    # Keep the node's run_id: it pairs a tool's start and end
                    # events (and a model call's chunks).
                    "run_id": str(event.data.get("run_id") or uuid4()),
                    "data": event.data,
                }
        except Exception as exc:
            logger.error("Streaming error in node %r: %s", node.name, exc)
            result = NodeResult(
                node_name=node.name,
                node_type=type(node).__name__.lower(),
                iteration=state.iteration,
            )
            record_failure(result, exc)
            yield result
            return

        if result_opt is None:
            # Re-running the node to get a result would repeat its model
            # calls and side effects; a stream() without one is a bug in it.
            result_opt = NodeResult(
                node_name=node.name,
                node_type=type(node).__name__.lower(),
                iteration=state.iteration,
                error=(
                    f"{type(node).__name__}.stream() ended without an on_node_end "
                    "event carrying the NodeResult under data['result']"
                ),
            )
        yield result_opt

    async def _run(
        self,
        input: dict[str, Any],
        config: dict[str, Any] | None,
        *,
        streaming: bool,
    ) -> AsyncIterator[tuple[dict[str, Any] | None, GraphState]]:
        """Traverse the graph once.

        Yields ``(event, state)`` pairs: stream events (only when
        *streaming*), and ``(None, state)`` after every completed node.
        Raises :class:`GraphExecutionError` at the end when the run ended
        on a failed node.
        """
        config = self._prepare_config(config)

        run_start = time.perf_counter()
        mutations_count = 0

        # Work on a COPY — original graph is never mutated
        live_graph = self.graph.copy()

        if not live_graph.entry:
            raise ValueError(
                f"Graph {live_graph.name!r} has no entry node. "
                f"Call graph.set_entry(name) before running."
            )

        state = GraphState(
            messages=list(input.get("messages", [])),
            current_node=live_graph.entry,
            graph=live_graph,
        )

        # The failure the run ended on, if any. Only the *last* executed node
        # decides: a failure the graph routed to a handler node that then
        # succeeded is recovery, not failure.
        last_failure: NodeResult | None = None
        redirects = 0
        # Set when an iteration limit ended the run: (node, limit, what).
        limit_stop: tuple[str, int, str] | None = None
        # Set when a hook ended the run: (node, hook class name, reason, budget?).
        hook_stop: tuple[str, str, str, bool] | None = None
        stopping_hook: Any = None

        while state.current_node != "__end__":
            try:
                node = live_graph.get_node(state.current_node)
            except (KeyError, ValueError):
                node = None
            if node is None:
                logger.error(
                    "Node %r not found in graph %r: ending execution",
                    state.current_node,
                    live_graph.name,
                )
                break

            # ── Per-node budget ──
            if self._node_exhausted(node, state):
                limit = self._node_limit(node, state)
                stopped = (node.name, limit, f"reached its iteration limit ({limit})")
                redirects += 1
                if redirects > len(live_graph.nodes):
                    limit_stop = stopped  # recovery routes lead only to exhausted nodes
                    break
                route = self._stuck_route(node, live_graph)
                if route is None:
                    # Nothing routes the node anywhere: the limit ends the run.
                    logger.warning("Stuck node %r: forcing graph end", node.name)
                    limit_stop = stopped
                    route = "__end__"
                state.current_node = route
                continue
            state.visited.append(state.current_node)

            if streaming:
                yield (
                    {
                        "event": "on_node_start",
                        "name": node.name,
                        "run_id": str(uuid4()),
                        "data": {"node_type": type(node).__name__},
                    },
                    state,
                )

            # ── Pre-node hooks ──
            for hook in self.hooks:
                if hasattr(hook, "pre_node"):
                    try:
                        state = await hook.pre_node(node, state)
                    except Exception as exc:
                        logger.warning("pre_node hook %r failed: %s", type(hook).__name__, exc)
                    if stopping_hook is None and state.current_node == "__end__":
                        stopping_hook = hook

            # A pre-node hook that ended the run (CycleDetectionHook) stops
            # it before the node runs.
            if state.current_node == "__end__":
                state.visited.pop()
                hook_name = type(stopping_hook).__name__ if stopping_hook else "a hook"
                hook_stop = (
                    node.name,
                    hook_name,
                    f"{hook_name} ended the run",
                    isinstance(stopping_hook, BudgetHook),
                )
                break

            # ── Pre-execute flag processing ──
            node_start = time.perf_counter()
            skip_result = await self._pre_execute_flags(node, state, config)

            if skip_result is not None:
                # Node was skipped (SKIP_ON_ERROR or CACHEABLE cache hit)
                result = skip_result
            else:
                # ── Execute node (with retry if RETRYABLE) ──
                # A node that retries itself (RetryNode) is not retried again.
                if node.has_flag(NodeFlag.RETRYABLE) and not getattr(node, "retries_itself", False):
                    result = await self._execute_with_retry(node, state, config)
                else:
                    result = NodeResult(node_name=node.name)
                    async for item in self._run_node(node, state, config, streaming=streaming):
                        if isinstance(item, NodeResult):
                            result = item
                        else:
                            yield item, state

                # ── Post-execute flag processing ──
                await self._post_execute_flags(node, result, state, config)

            result.duration_ms = (time.perf_counter() - node_start) * 1000

            # Did the node's own execution fail? Decided BEFORE post-node
            # hooks: a hook may annotate a successful result (TimingHook /
            # BudgetHook write ``error`` as a signal and BudgetHook stops the
            # run) — that is governance, not a failed node — or recover a
            # failed one by clearing ``error`` / setting ``error_recovered``.
            node_failed = bool(result.error) and not result.error_recovered
            critical = node.has_flag(NodeFlag.CRITICAL) and bool(result.error)

            # ── on_error hooks: a failed node, before any routing ──
            # A hook may return a node name (or "__end__") to route the run
            # there; a CRITICAL node aborts the run whatever they return.
            forced_next: str | None = None
            if node_failed:
                redirect = await self._on_error_hooks(node, result, state, live_graph)
                if redirect is not None and not critical:
                    forced_next = redirect
                    result.transition_reason = f"on_error hook routed to {redirect!r}"

            if streaming and (node_failed or critical):
                error_data: dict[str, Any] = {"error": result.error}
                if critical:
                    error_data["critical"] = True
                yield (
                    {
                        "event": "on_node_error",
                        "name": node.name,
                        "run_id": str(uuid4()),
                        "data": error_data,
                    },
                    state,
                )

            # ── CRITICAL flag — abort on error ──
            if critical:
                logger.error("CRITICAL node %r failed, aborting graph: %s", node.name, result.error)
                state.node_history.append(result)
                state.record_node_timing(node.name, result.duration_ms)
                state.trim_messages()
                last_failure = result
                yield None, state
                break

            # ── Runtime graph mutations ──
            # Each one is offered to the on_graph_mutation hooks first.
            if result.graph_mutations:
                for mutation in result.graph_mutations:
                    if mutations_count < self.max_mutations_per_run:
                        if await self._mutation_allowed(mutation, state):
                            live_graph.apply_mutation(mutation)
                            mutations_count += 1
                    else:
                        logger.warning(
                            "Mutation budget exhausted (%d/%d)",
                            mutations_count,
                            self.max_mutations_per_run,
                        )

            # LLM-requested graph actions
            if (
                self.allow_self_modification
                and isinstance(result.output, dict)
                and result.output.get("_graph_action")
                and mutations_count < self.max_mutations_per_run
            ):
                applied, action_next = await self._apply_llm_graph_action(
                    live_graph, result.output, state, node
                )
                if applied:
                    mutations_count += 1
                if action_next is not None and forced_next is None:
                    forced_next = action_next

            # ── Post-node hooks ──
            error_before_hooks = result.error
            for hook in self.hooks:
                if hasattr(hook, "post_node"):
                    try:
                        result = await hook.post_node(node, result, state)
                    except Exception as exc:
                        logger.warning("post_node hook %r failed: %s", type(hook).__name__, exc)
                    if stopping_hook is None and state.current_node == "__end__":
                        stopping_hook = hook

            # ── Update state ──
            state.record_node_timing(node.name, result.duration_ms)
            state.total_tokens += result.total_tokens
            state.node_history.append(result)
            state.trim_messages()
            last_failure = (
                result if node_failed and result.error and not result.error_recovered else None
            )

            if streaming:
                yield (
                    {
                        "event": "on_node_end",
                        "name": node.name,
                        "run_id": str(uuid4()),
                        "data": {
                            "duration_ms": result.duration_ms,
                            "tokens": result.total_tokens,
                        },
                    },
                    state,
                )
            yield None, state

            # ── Resolve next node ──
            # If a hook forced __end__ (e.g. BudgetHook), respect it
            if state.current_node == "__end__":
                hook_name = type(stopping_hook).__name__ if stopping_hook else "a hook"
                hook_error = result.error if result.error != error_before_hooks else None
                hook_stop = (
                    node.name,
                    hook_name,
                    hook_error or f"{hook_name} ended the run",
                    isinstance(stopping_hook, BudgetHook),
                )
                break
            if forced_next is not None:
                next_node = forced_next
            else:
                next_node = self._resolve_transition(node, result, state, live_graph)
            state.current_node = next_node

            # A structured-output node that ends the run leaves its output as
            # the answer message (it added no AIMessage of its own).
            if next_node == "__end__" and self._add_structured_answer(node, result, state):
                yield None, state

            # ── Safety checks ──
            state.iteration += 1
            state.increment_node_iteration(node.name)

            # max_iterations counts node executions: the run stops once it
            # has made that many (in the ReAct graph, that many model calls).
            if state.iteration >= self.max_iterations:
                logger.warning(
                    "Max iterations (%d) reached in graph %r", self.max_iterations, live_graph.name
                )
                if state.current_node != "__end__":
                    limit_stop = (
                        node.name,
                        self.max_iterations,
                        f"the run reached the engine's max_iterations ({self.max_iterations})",
                    )
                break

        # A limit (or a hook) that stopped the run between a tool call and
        # the model's next step leaves a tool result as the last message: no
        # answer.
        run_stopped = limit_stop is not None or hook_stop is not None
        pending = _pending_tools(state.messages) if run_stopped else None
        limit_error: str | None = None
        if limit_stop is not None and pending is not None:
            limit_error = (
                f"{limit_stop[2]} before the model gave an answer; the run stopped "
                f"after {_unseen_calls(pending)}"
            )
            logger.warning("Graph %r at node %r: %s", live_graph.name, limit_stop[0], limit_error)
        elif hook_stop is not None and pending is not None:
            limit_error = (
                f"{hook_stop[2]}; {hook_stop[1]} stopped the run before the model gave "
                f"an answer, after {_unseen_calls(pending)}"
            )
            logger.warning("Graph %r at node %r: %s", live_graph.name, hook_stop[0], limit_error)

        # ── Build report ──
        self._last_report = ExecutionReport(
            total_iterations=state.iteration,
            total_tokens=state.total_tokens,
            total_duration_ms=(time.perf_counter() - run_start) * 1000,
            nodes_visited=state.visited,
            tool_calls=state.tool_calls_made,
            graph_mutations=mutations_count,
            guards_passed=sum(len(nr.guards_passed) for nr in state.node_history),
            guards_failed=sum(len(nr.guards_failed) for nr in state.node_history),
            error=last_failure.error if last_failure is not None else limit_error,
        )

        if last_failure is None and hook_stop is not None and limit_error is not None:
            assert pending is not None
            error_cls = GraphBudgetExceededError if hook_stop[3] else GraphStoppedError
            raise error_cls(
                live_graph.name,
                hook_stop[0],
                limit_error,
                reason=hook_stop[2],
                stopped_by=hook_stop[1],
                pending_tools=pending,
                report=self._last_report,
            )

        if last_failure is None and limit_stop is not None and limit_error is not None:
            assert pending is not None
            raise GraphIterationLimitError(
                live_graph.name,
                limit_stop[0],
                limit_error,
                limit=limit_stop[1],
                pending_tools=pending,
                report=self._last_report,
            )

        if last_failure is not None:
            # The run ended on a failure nothing recovered from: surface it.
            # Returning the messages here would hand the caller its own
            # question back as the "answer"; a stream must not end as a
            # silent stop either (consumers have seen on_node_error).
            cause = failure_cause(last_failure)
            if isinstance(cause, CallBudgetFailure):
                raise CodeActionBudgetError(
                    live_graph.name,
                    last_failure.node_name,
                    last_failure.error or "unknown error",
                    max_tool_calls=cause.max_tool_calls,
                    attempts=cause.attempts,
                    report=self._last_report,
                ) from cause
            raise GraphExecutionError(
                live_graph.name,
                last_failure.node_name,
                last_failure.error or "unknown error",
                report=self._last_report,
            ) from cause

    # ──────────────────────────────────────────────────────────────────
    # Transition resolution
    # ──────────────────────────────────────────────────────────────────

    def _resolve_transition(
        self,
        node: BaseNode,
        result: NodeResult,
        state: GraphState,
        graph: PromptGraph,
    ) -> str:
        """Determine the next node after execution.

        Resolution order:
        1. If node had tool_calls → re-enter same node (tool loop)
        2. If NodeResult.next_node is set → use it
        3. Check graph edges with conditions
        4. Check node's transition dict against output
        5. Fall back to node.default_next
        6. Fall back to ``__end__``
        """
        # 1. Tool loop: if tools were called, re-enter the same node
        #    so the LLM sees the tool results and can decide next action
        if result.tool_calls and result.transition_reason == "tool_calls_present":
            return node.name

        # 2. Node explicitly set next_node (from NodeResult)
        if result.next_node:
            return result.next_node

        # 3. LLM-directed routing: if the output contains a _next or route
        #    field that names one of the node's transition keys, or a valid
        #    node, go there directly. This makes every PromptNode a dynamic
        #    router (a reflect node's {"route": "replan"} follows its
        #    "replan" transition).
        if isinstance(result.output, dict):
            for route_key in ("_next", "route", "next_step", "goto"):
                target = result.output.get(route_key)
                if isinstance(target, str):
                    if target in node.transitions:
                        result.transition_reason = f"LLM routed via output.{route_key}={target!r}"
                        return node.transitions[target]
                    if _model_may_jump_to(graph, node, target):
                        result.transition_reason = f"LLM routed via output.{route_key}={target!r}"
                        return target

        # 4. Check graph edges (conditional edges, priority-sorted)
        for edge in graph.get_edges_from(node.name):
            if edge.condition is None:
                # Always edge — take it
                return edge.to_node
            try:
                if edge.condition(result):
                    return edge.to_node
            except Exception as exc:
                logger.debug(
                    "Edge condition failed (%s → %s): %s", edge.from_node, edge.to_node, exc
                )

        # 5. Check node transitions against output keys
        if isinstance(result.output, dict):
            for key, target in node.transitions.items():
                val = result.output.get(key)
                if val is True or val == key or (isinstance(val, str) and val):
                    return target

        # 5. Default next
        if node.default_next:
            return node.default_next

        # 6. No transition found — end
        logger.debug("No transition from node %r: ending graph", node.name)
        return "__end__"

    # ──────────────────────────────────────────────────────────────────
    # Error recovery
    # ──────────────────────────────────────────────────────────────────

    def _node_limit(self, node: BaseNode, state: GraphState) -> int:
        """*node*'s execution budget for this run: the lowest of its own
        ``max_iterations``, the engine's ``max_node_iterations`` (when set)
        and a ``loop_until(max_iterations=...)``."""
        limits = [
            int(value)
            for value in (getattr(node, "max_iterations", None), self.max_node_iterations)
            if value is not None
        ]
        limit = min(limits) if limits else self.max_iterations
        loop_limit = getattr(state.graph, "loop_limit", None)
        loop = loop_limit(node.name) if loop_limit is not None else None
        if loop is not None:
            limit = min(limit, loop[0])
        return int(limit)

    def _node_exhausted(self, node: BaseNode, state: GraphState) -> bool:
        """Whether *node* has used its execution budget for this run (see
        :meth:`_node_limit`)."""
        limit = self._node_limit(node, state)
        if state.node_iterations.get(node.name, 0) < limit:
            return False
        logger.warning(
            "Node %r reached its iteration limit (%d) in graph %r; not running it again",
            node.name,
            limit,
            state.graph.name if state.graph is not None else "?",
        )
        return True

    def _handle_stuck_node(
        self,
        node: BaseNode,
        state: GraphState,
        graph: PromptGraph,
    ) -> str:
        """Route away from a node that has used its iteration budget."""
        route = self._stuck_route(node, graph)
        if route is None:
            logger.warning("Stuck node %r: forcing graph end", node.name)
            return "__end__"
        return route

    def _stuck_route(self, node: BaseNode, graph: PromptGraph) -> str | None:
        """Where the graph routes a node that has used its iteration budget,
        or ``None`` when nothing does and the run is forced to end."""
        # A loop_until() loop exits to its exit node
        loop_limit = getattr(graph, "loop_limit", None)
        loop = loop_limit(node.name) if loop_limit is not None else None
        if loop is not None:
            logger.info("Loop node %r used its budget → exiting to %r", node.name, loop[1])
            return str(loop[1])

        # Try error transition
        if "error" in node.transitions:
            logger.info("Stuck node %r → using error transition", node.name)
            return node.transitions["error"]

        # Try global error handler
        if graph.has_node("__error__"):
            logger.info("Stuck node %r → using __error__ handler", node.name)
            return "__error__"
        return None

    # ──────────────────────────────────────────────────────────────────
    # LLM graph actions
    # ──────────────────────────────────────────────────────────────────

    async def _apply_llm_graph_action(
        self,
        graph: PromptGraph,
        output: dict[str, Any],
        state: GraphState,
        node: BaseNode,
    ) -> tuple[bool, str | None]:
        """Apply a graph action the LLM asked for in its structured output.

        Returns ``(counted, next_node)``: whether the action counts against
        ``max_mutations_per_run``, and the node the run goes to next when
        the action decides it (``skip_to``, ``retry_with``), else ``None``.

        - ``add_node`` (``_node_config``) / ``add_edge`` (``_from``,
          ``_to``) change the live graph, after the ``on_graph_mutation``
          hooks allow it.
        - ``skip_to`` (``_target``) makes the target node (or ``"__end__"``)
          the next node, ahead of edges and transitions.
        - ``retry_with`` (``_context_update``) merges the update into
          ``state.context`` and runs the node again; each retry uses the
          node's iteration budget.
        """
        action = output.get("_graph_action", "")

        if action == "add_node" and output.get("_node_config"):
            mutation = GraphMutation(
                action="add_node",
                node_config=output["_node_config"],
                node_name=output["_node_config"].get("name", ""),
            )
            if not await self._mutation_allowed(mutation, state):
                return False, None
            graph.apply_mutation(mutation)
            logger.info("LLM added node %r to graph", mutation.node_name)
            return True, None

        if action == "skip_to" and output.get("_target"):
            target = output["_target"]
            if isinstance(target, str) and _model_may_jump_to(graph, node, target):
                logger.info("LLM skipped to node %r", target)
                return True, str(target)
            logger.warning("LLM tried to skip to node %r, which it may not jump to", target)
            return False, None

        if action == "add_edge":
            from_n = output.get("_from", "")
            to_n = output.get("_to", "")
            if from_n and to_n:
                mutation = GraphMutation(action="add_edge", from_node=from_n, to_node=to_n)
                if not await self._mutation_allowed(mutation, state):
                    return False, None
                graph.add_edge(from_n, to_n)
                logger.info("LLM added edge %s → %s", from_n, to_n)
                return True, None
            return False, None

        if action == "retry_with" and isinstance(output.get("_context_update"), dict):
            state.context.update(output["_context_update"])
            logger.info("LLM requested a retry of node %r with updated context", node.name)
            return True, node.name

        return False, None

    # ──────────────────────────────────────────────────────────────────
    # Hook points
    # ──────────────────────────────────────────────────────────────────

    async def _mutation_allowed(self, mutation: GraphMutation, state: GraphState) -> bool:
        """Ask the ``on_graph_mutation`` hooks about *mutation*.

        Any hook returning ``False`` blocks it.  A hook that raises blocks
        it too (fail closed: the hook is a gate).
        """
        for hook in self.hooks:
            if not hasattr(hook, "on_graph_mutation"):
                continue
            try:
                allowed = await hook.on_graph_mutation(mutation, state)
            except Exception as exc:
                logger.warning(
                    "on_graph_mutation hook %r failed, blocking the %s mutation: %s",
                    type(hook).__name__,
                    mutation.action,
                    exc,
                )
                return False
            if allowed is False:
                logger.info(
                    "on_graph_mutation hook %r blocked the %s mutation",
                    type(hook).__name__,
                    mutation.action,
                )
                return False
        return True

    async def _on_error_hooks(
        self,
        node: BaseNode,
        result: NodeResult,
        state: GraphState,
        graph: PromptGraph,
    ) -> str | None:
        """Call the ``on_error`` hooks for a failed node.

        Each hook gets the exception behind the failure (a ``RuntimeError``
        carrying ``result.error`` when the node recorded none).  The first
        hook that returns a node of the graph (or ``"__end__"``) decides
        where the run goes next.  Exceptions in hooks are logged.
        """
        error = failure_cause(result)
        if error is None or not isinstance(error, Exception):
            error = RuntimeError(result.error or "unknown error")
        redirect: str | None = None
        for hook in self.hooks:
            if not hasattr(hook, "on_error"):
                continue
            try:
                target = await hook.on_error(node, error, state)
            except Exception as exc:
                logger.warning("on_error hook %r failed: %s", type(hook).__name__, exc)
                continue
            if redirect is not None or target is None:
                continue
            if isinstance(target, str) and (target == "__end__" or graph.has_node(target)):
                redirect = target
            else:
                logger.warning(
                    "on_error hook %r returned %r, which is not a node of graph %r; ignored",
                    type(hook).__name__,
                    target,
                    graph.name,
                )
        return redirect

    @staticmethod
    def _add_structured_answer(node: BaseNode, result: NodeResult, state: GraphState) -> bool:
        """Leave the output of a structured-output node that ends the run as
        the answer: an ``AIMessage`` holding its JSON, when the node added
        no ``AIMessage`` of its own.  Returns whether a message was added.

        A reasoning node (one with ``text_output_fields``: ``ValidateNode``,
        ``CritiqueNode``, ``ReflectNode`` ...) judges the answer before it
        rather than writing one, so when the conversation already ends on an
        answer, that answer stays the last message; the verdict is in
        ``NodeResult.output`` and ``state.context[output_key]``."""
        if (
            getattr(node, "output_schema", None) is None
            or result.error
            or result.output is None
            or not result.raw_output
            or any(isinstance(m, AIMessage) for m in result.messages_added)
        ):
            return False
        if getattr(node, "text_output_fields", ()) and _ends_on_answer(state.messages):
            return False
        message = AIMessage(content=result.raw_output)
        state.messages.append(message)
        result.messages_added.append(message)
        return True

    # ──────────────────────────────────────────────────────────────────
    # Flag processing
    # ──────────────────────────────────────────────────────────────────

    async def _pre_execute_flags(
        self,
        node: BaseNode,
        state: GraphState,
        config: dict[str, Any],
    ) -> NodeResult | None:
        """Process flags before node execution.

        Returns a ``NodeResult`` if the node should be skipped entirely
        (e.g. SKIP_ON_ERROR, CACHEABLE hit). Returns ``None`` to proceed
        with normal execution.
        """
        # SKIP_ON_ERROR — skip this node if the previous one errored
        if node.has_flag(NodeFlag.SKIP_ON_ERROR) and state.node_history:
            last = state.node_history[-1]
            if last.error:
                logger.info(
                    "Skipping node %r (SKIP_ON_ERROR): previous node %r errored",
                    node.name,
                    last.node_name,
                )
                return NodeResult(
                    node_name=node.name,
                    node_type=type(node).__name__.lower(),
                    iteration=state.iteration,
                    transition_reason="skipped_on_error",
                )

        # CACHEABLE — return cached result if available
        if node.has_flag(NodeFlag.CACHEABLE):
            cache_key = self._build_cache_key(node, state)
            cache = state.context.get("_node_cache", {})
            if cache_key in cache:
                logger.debug("Cache hit for node %r (key=%s)", node.name, cache_key[:16])
                cached = cache[cache_key]
                # Return a copy so mutations don't corrupt the cache
                import copy as _copy

                return NodeResult(
                    node_name=cached.node_name,
                    node_type=cached.node_type,
                    iteration=state.iteration,
                    output=_copy.deepcopy(cached.output),
                    raw_output=cached.raw_output,
                    next_node=cached.next_node,
                    transition_reason="cache_hit",
                )
            config["_cache_key"] = cache_key

        # NO_HISTORY — strip conversation messages, keep only system message
        if node.has_flag(NodeFlag.NO_HISTORY):
            config["_saved_messages"] = list(state.messages)
            # Keep only the first message if it's a system message
            if (
                state.messages
                and hasattr(state.messages[0], "type")
                and state.messages[0].type == "system"
            ):
                state.messages = [state.messages[0]]
            else:
                state.messages = []

        # ISOLATED_CONTEXT — isolate state.context for this node
        if node.has_flag(NodeFlag.ISOLATED_CONTEXT):
            config["_saved_context"] = dict(state.context)
            # Only pass input_keys data if the node declares them
            input_keys = getattr(node, "input_keys", None) or []
            if input_keys:
                isolated = {k: state.context[k] for k in input_keys if k in state.context}
            else:
                isolated = {}
            state.context = isolated

        # LIGHTWEIGHT — swap to lightweight model if available
        if (
            node.has_flag(NodeFlag.LIGHTWEIGHT)
            and self.lightweight_model is not None
            and not getattr(node, "model_override", None)
        ):
            config["_original_model"] = config.get("_engine_model")
            config["_engine_model"] = self.lightweight_model

        # REQUIRES_HUMAN — flag in state and emit event to hooks
        if node.has_flag(NodeFlag.REQUIRES_HUMAN):
            state.context["_awaiting_human"] = node.name
            for hook in self.hooks:
                if hasattr(hook, "on_human_required"):
                    try:
                        await hook.on_human_required(node.name, state)
                    except Exception as exc:
                        logger.warning(
                            "on_human_required hook %r failed: %s", type(hook).__name__, exc
                        )

        return None

    async def _post_execute_flags(
        self,
        node: BaseNode,
        result: NodeResult,
        state: GraphState,
        config: dict[str, Any],
    ) -> None:
        """Process flags after node execution. Mutates ``result`` and ``state`` in place."""
        # Restore NO_HISTORY — put back original messages + any new ones from this node
        if node.has_flag(NodeFlag.NO_HISTORY) and "_saved_messages" in config:
            original = config.pop("_saved_messages")
            # Append messages the node added during execution
            if result.messages_added:
                original.extend(result.messages_added)
            state.messages = original

        # Restore ISOLATED_CONTEXT — merge back only the output
        if node.has_flag(NodeFlag.ISOLATED_CONTEXT) and "_saved_context" in config:
            saved = config.pop("_saved_context")
            output_key = getattr(node, "output_key", None)
            if output_key and output_key in state.context:
                saved[output_key] = state.context[output_key]
            # Also merge the auto-written {name}_output
            auto_key = f"{node.name}_output"
            if auto_key in state.context:
                saved[auto_key] = state.context[auto_key]
            state.context = saved

        # Restore LIGHTWEIGHT model
        if node.has_flag(NodeFlag.LIGHTWEIGHT) and "_original_model" in config:
            config["_engine_model"] = config.pop("_original_model")

        # CACHEABLE — store result for future cache hits
        if node.has_flag(NodeFlag.CACHEABLE) and "_cache_key" in config:
            cache_key = config.pop("_cache_key")
            if not result.error:
                cache = state.context.setdefault("_node_cache", {})
                _MAX_NODE_CACHE = 128
                if len(cache) >= _MAX_NODE_CACHE:
                    # Evict oldest entry (FIFO) to bound memory
                    cache.pop(next(iter(cache)))
                cache[cache_key] = result

        # VERBOSE — log full output at debug level
        if node.has_flag(NodeFlag.VERBOSE):
            logger.debug(
                "VERBOSE node %r output (%d chars): %s",
                node.name,
                len(result.raw_output),
                result.raw_output[:2000],
            )

        # OBSERVABLE — emit metrics event to hooks
        if node.has_flag(NodeFlag.OBSERVABLE):
            metrics_data = {
                "node_name": node.name,
                "duration_ms": result.duration_ms,
                "total_tokens": result.total_tokens,
                "tool_calls": len(result.tool_calls),
                "error": result.error,
            }
            for hook in self.hooks:
                if hasattr(hook, "on_observable_event"):
                    try:
                        await hook.on_observable_event(
                            NodeEvent(
                                event="on_node_metrics",
                                node_name=node.name,
                                data=metrics_data,
                            ),
                            state,
                        )
                    except Exception as exc:
                        logger.warning(
                            "on_observable_event hook %r failed: %s", type(hook).__name__, exc
                        )

        # SUMMARIZE_OUTPUT — use LLM to actually summarize long outputs
        if node.has_flag(NodeFlag.SUMMARIZE_OUTPUT):
            if isinstance(result.raw_output, str) and len(result.raw_output) > 1000:
                model = config.get("_engine_model")
                if model is not None:
                    try:
                        summary_response = await model.ainvoke(
                            [
                                SystemMessage(
                                    content=(
                                        "Summarize the following output concisely. "
                                        "Preserve all key facts, numbers, and conclusions. "
                                        "Remove redundancy and verbose explanations."
                                    )
                                ),
                                HumanMessage(content=result.raw_output),
                            ]
                        )
                        summarized = (
                            summary_response.content
                            if hasattr(summary_response, "content")
                            else str(summary_response)
                        )
                        result.raw_output = summarized
                        logger.debug("Summarized output for node %r", node.name)
                    except Exception as exc:
                        logger.warning("Failed to summarize output for node %r: %s", node.name, exc)

        # VALIDATE_OUTPUT — validate against output_schema
        if node.has_flag(NodeFlag.VALIDATE_OUTPUT):
            output_schema = getattr(node, "output_schema", None)
            if output_schema is not None and result.output is not None:
                validation_errors = self._validate_against_schema(result.output, output_schema)
                if validation_errors:
                    result.guards_failed.extend(validation_errors)
                    logger.info(
                        "VALIDATE_OUTPUT failed for node %r: %s",
                        node.name,
                        validation_errors,
                    )
                else:
                    result.guards_passed.append("output_schema_validation")

    async def _execute_with_retry(
        self,
        node: BaseNode,
        state: GraphState,
        config: dict[str, Any],
    ) -> NodeResult:
        """Execute a RETRYABLE node with exponential backoff on failure.

        Uses capped exponential backoff: ``0.5 * 2^attempt`` seconds,
        maxing out at 8 seconds per wait.
        """
        max_retries = max(getattr(node, "max_iterations", 3), 1)
        last_error: str | None = None
        result = NodeResult(
            node_name=node.name,
            node_type=type(node).__name__.lower(),
            iteration=state.iteration,
            error="retry never executed",
        )

        for attempt in range(max_retries):
            try:
                result = await node.execute(state, config)
                if not result.error:
                    # Success — clean up retry context
                    state.context.pop("_retry_attempt", None)
                    state.context.pop("_retry_error", None)
                    return result
                last_error = result.error
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                result = NodeResult(
                    node_name=node.name,
                    node_type=type(node).__name__.lower(),
                    iteration=state.iteration,
                )
                record_failure(result, exc, last_error)

            # Enrich state for next attempt so the node can adapt
            state.context["_retry_attempt"] = attempt + 1
            state.context["_retry_error"] = last_error

            if attempt < max_retries - 1:
                backoff = min(0.5 * (2**attempt), 8.0)  # Cap at 8s
                logger.info(
                    "RETRYABLE node %r attempt %d/%d failed (%s), retrying in %.1fs",
                    node.name,
                    attempt + 1,
                    max_retries,
                    last_error,
                    backoff,
                )
                await asyncio.sleep(backoff)

        logger.warning(
            "RETRYABLE node %r exhausted %d attempts. Last error: %s",
            node.name,
            max_retries,
            last_error,
        )
        state.context.pop("_retry_attempt", None)
        state.context.pop("_retry_error", None)
        return result

    @staticmethod
    def _build_cache_key(node: BaseNode, state: GraphState) -> str:
        """Build a deterministic cache key for a CACHEABLE node."""
        input_keys = getattr(node, "input_keys", None) or []
        if input_keys:
            relevant = {k: state.context.get(k) for k in input_keys}
        else:
            relevant = {}
        raw = f"{node.name}:{json.dumps(relevant, sort_keys=True, default=str)}"
        return hashlib.sha256(raw.encode()).hexdigest()[:32]

    @staticmethod
    def _validate_against_schema(output: Any, schema: type) -> list[str]:
        """Validate output against a Pydantic model or callable schema.

        Returns a list of error messages (empty if valid).
        """
        errors: list[str] = []

        # Pydantic model validation
        if hasattr(schema, "model_validate"):
            try:
                if isinstance(output, dict):
                    schema.model_validate(output)
                elif not isinstance(output, schema):
                    errors.append(f"Expected {schema.__name__}, got {type(output).__name__}")
            except Exception as exc:
                errors.append(f"Schema validation failed: {exc}")
        # Pydantic v1 style
        elif hasattr(schema, "validate"):
            try:
                schema.validate(output)
            except Exception as exc:
                errors.append(f"Schema validation failed: {exc}")
        # Dict schema — check required keys
        elif isinstance(schema, dict):
            if isinstance(output, dict):
                for key in schema:
                    if key not in output:
                        errors.append(f"Missing required key: {key}")
            else:
                errors.append(f"Expected dict, got {type(output).__name__}")

        return errors

    # ──────────────────────────────────────────────────────────────────
    # Report
    # ──────────────────────────────────────────────────────────────────

    @property
    def last_report(self) -> ExecutionReport | None:
        """The execution report from the last run (``ainvoke()`` or a stream)."""
        return self._last_report
