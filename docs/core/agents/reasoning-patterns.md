---
seo_title: "Agent Reasoning Patterns: ReAct to Debate"
description: "Choose how an agent reasons: the default ReAct graph, verify, managed, code-action, PEOATR, research, deliberate and debate patterns, or a custom graph."
---

# Reasoning Patterns

Every Promptise agent is powered by a Reasoning Graph. By default, `build_agent()` creates a ReAct graph (single node with tools), and that default is **smart by default**: it manages context automatically (`context_scope="auto"`), so simple tasks are unchanged and deep tool loops stay token-efficient without you choosing anything.

!!! tip "Which one do I need? (most people: none)"
    - **Just call `build_agent(model, servers)`**: the default handles context and tools well for the overwhelming majority of agents.
    - **Computing over data** (sums, averages, multi-hop joins)? → [`code-action`](#code-action), write one program instead of chaining tool calls.
    - **Want a cheap self-check** on a weak/cheap model? → [`verify`](#verify).
    - **Need a specific multi-stage shape** (debate, research pipeline, deep deliberation)? → the structured patterns below, or [build your own graph](#building-custom-graphs).

    The rest are specialized. Don't reach for a multi-stage pattern expecting more accuracy, on capable models they mostly add latency and tokens; the default plus `code-action` is the efficient path.

You can replace the default with any of the 9 built-in pattern names, a prebuilt graph such as `PromptGraph.pipeline(...)`, or a graph of your own. An unknown pattern name raises `ValueError` listing the valid names.

Every built-in pattern's reply is a written answer. The multi-stage patterns end at a stage that writes it (`answer` in PEOATR, deliberate and debate; `synthesize` in research and autonomous), never at a verdict, a reflection or a routing step, and every stage that routes uses structured output so its decision reaches the engine.

```mermaid
graph TD
    BA[build_agent] -->|'react'| R1[ReAct]
    BA -->|'verify'| R9[Verify]
    BA -->|'managed'| R10[Managed]
    BA -->|'code-action'| R11[Code-Action]
    BA -->|'peoatr'| R2[PEOATR]
    BA -->|'research'| R3[Research]
    BA -->|'autonomous'| R4[Autonomous]
    BA -->|'deliberate'| R5[Deliberate]
    BA -->|'debate'| R6[Debate]
    BA -->|PromptGraph.pipeline| R7[Pipeline]
    BA -->|PromptGraph| R8[Custom]

    subgraph AW["Agent Wrapper"]
        M[Memory] --- G[Guardrails] --- C[Cache]
        G --- O[Observability] --- E[Events]
    end

    R1 --> AW
    R4 --> AW
    R8 --> AW

    style BA fill:#1e3a5f,stroke:#60a5fa,color:#fff
    style R1 fill:#1a2e1a,stroke:#4ade80,color:#fff
    style R9 fill:#1a2e1a,stroke:#4ade80,color:#fff
    style R10 fill:#1a2e1a,stroke:#4ade80,color:#fff
    style R11 fill:#1a2e1a,stroke:#4ade80,color:#fff
    style R2 fill:#2d1b4e,stroke:#c084fc,color:#fff
    style R3 fill:#3a2a0a,stroke:#fbbf24,color:#fff
    style R4 fill:#3a1a1a,stroke:#f87171,color:#fff
    style R5 fill:#2d1b4e,stroke:#c084fc,color:#fff
    style R6 fill:#3a1a1a,stroke:#f87171,color:#fff
    style R7 fill:#1a2e1a,stroke:#4ade80,color:#fff
    style R8 fill:#3a2a0a,stroke:#fbbf24,color:#fff
```

The Reasoning Graph replaces only the inner loop. All other features (memory, guardrails, cache, observability, events, approval, streaming) stay the same regardless of pattern.

## Quick Reference

```python
from promptise import build_agent

# Default: single node with tools
agent = await build_agent(model="openai:gpt-6.1-terra", servers=my_servers)

# Built-in patterns
agent = await build_agent(..., agent_pattern="react")       # Tool-calling loop
agent = await build_agent(..., agent_pattern="verify")      # Plan → Solve → Self-check (1 turn)
agent = await build_agent(..., agent_pattern="managed")     # Tool loop with facts-ledger context
agent = await build_agent(..., agent_pattern="code-action") # Writes ONE sandboxed program (1 turn)
agent = await build_agent(..., agent_pattern="peoatr")      # Plan → Act → Think → Reflect → Answer
agent = await build_agent(..., agent_pattern="research")    # Search → Verify → Synthesize
agent = await build_agent(..., agent_pattern="autonomous")  # Agent builds own path
agent = await build_agent(..., agent_pattern="deliberate")  # Think → Plan → Act → Observe → Reflect → Answer
agent = await build_agent(..., agent_pattern="debate")      # Proposer ↔ Critic → Judge → Answer

# Prebuilt graphs that take your nodes
steps = PromptGraph.pipeline(PromptNode("extract"), PromptNode("analyze"), PromptNode("report"))
agent = await build_agent(..., agent_pattern=steps)  # Sequential chain

# Custom graph
agent = await build_agent(..., agent_pattern=my_graph)

# Node pool (autonomous mode)
agent = await build_agent(..., node_pool=[PlanNode("plan", is_entry=True), ...])
```

## Built-in Patterns

### ReAct (Default)

Single PromptNode with tools. The LLM decides when to call tools and when to produce a final answer. Simplest and fastest for most use cases.

```mermaid
graph LR
    R[reason] -->|tool calls| R
    R -->|final answer| A([answer])
```

**Best for:** Simple tool-calling agents, Q&A, most general tasks.

### Verify

A single PromptNode, but the model must **plan, solve, and check its own answer
within one generation**, the benefit of an explicit verification step at
one-turn latency (no extra LLM calls). The node prompt forces a `PLAN → SOLVE →
VERIFY → final answer` structure where the VERIFY step independently re-checks
the answer a different way and fixes it if wrong.

```mermaid
graph LR
    subgraph T["reason (single turn)"]
        direction LR
        P[PLAN] --> S[SOLVE] --> V[VERIFY]
    end
    V --> A([answer])
```

**Best for:** Arithmetic/logic-heavy questions, anything where a quick
self-check catches careless errors, without paying for a multi-stage pipeline.

!!! note "Honest scope"
    On strong models that already reason internally, `verify` matches a direct
    prompt; its measurable gains show up on weaker/cheaper models where the
    forced self-check recovers errors a single pass would miss. See the
    [Verify prebuilt](../engine-prebuilts.md#verify-single-pass-self-checking).

### Managed

A single tool-using node run with `context_scope="ledger"` for **long tool
chains**. Instead of feeding the model an ever-growing transcript of tool calls
and results (where it loses track and re-queries the same facts repeatedly),
each turn it sees the task plus a compact, **deduplicated "facts gathered"
ledger**. Context stays bounded, and the model consults the ledger instead of
re-querying facts it has. A call it does repeat runs the tool again; to answer
repeated lookups from the earlier result, opt those tools in with
`ContextCompaction(reuse_results=[...])` (see
[Repeated calls run the tool](../../guides/context-lifecycle.md#repeated-calls-run-the-tool)).

```mermaid
graph LR
    R[reason] -->|tool| L[reason + facts ledger]
    L -->|tool| L
    L --> A([answer])
```

**Best for:** Deep multi-tool tasks, traversing a database/graph, gathering
many facts then aggregating.

!!! note "Honest scope"
    `managed` is an **efficiency primitive**: on long tool chains it bounds
    token growth; whether it also cuts tool calls depends on the model (see
    [the note on `managed`](../engine-prebuilts.md#managed-context-managed-tool-loop)).
    It does not by itself make the model answer more correctly. See
    [Context scope](../engine-nodes.md#context-scope) for the mechanism.

### Code-Action

For **aggregation / data-traversal tasks** (gather many facts, then compute),
the model writes **one Python program** over your tools in a single LLM turn,
instead of chaining dozens of conversational tool calls. The program runs in
Promptise's hardened Docker sandbox; its tool calls bridge back to the real host
tools, so the model gets code's exactness (loops, sums, filters) while each tool
keeps its protections, approval gates, plus budget/health/audit hooks when the
Agent Runtime has attached them, and a hard `max_tool_calls` cap on each
program (every call counts; a program that reaches it fails instead of
answering, and a repaired program gets a fresh budget).

```mermaid
graph LR
    R[reason] --> W[write ONE program]
    W --> S[run in sandbox<br/>tools bridged to host]
    S --> A([answer])
```

```python
agent = await build_agent(
    servers=my_servers,            # or extra_tools=[...]
    model="openai:gpt-6.1-terra",
    agent_pattern="code-action",   # sandbox auto-enabled (Docker required)
)
```

**Best for:** computing over a dataset/graph (sums, averages, multi-hop joins),
especially where a conversational loop would re-query facts and mis-aggregate.

!!! warning "Requirements & scope"
    Requires **Docker** (the program runs in a sandbox; auto-enabled). It shines
    when your tools return **structured data** (lists/dicts/numbers) the program
    can use directly. It is a *pattern, not a replacement*, ambiguous or
    conversational tasks are better served by `react`/`managed`. The sandbox has
    a read-only rootfs, dropped capabilities, and **no network**, the program
    reaches the outside world only through your bridged tools.

### PEOATR

Specialized stages: Plan subgoals → Act with tools → Think about results → Reflect on progress → Answer. The reflect stage decides whether to continue, replan, or answer; plan, think and reflect use structured output so those decisions always route, and every stage has a budget, so the run ends with a written answer.

```mermaid
graph LR
    P[plan] --> AC[act] --> T[think] --> RF[reflect] --> AN[answer] --> D([done])
    T -->|continue| AC
    RF -->|continue| AC
    RF -->|replan| P
```

**Best for:** Complex multi-step tasks, research, tasks requiring self-correction.

### Research

Three-stage pipeline: Search gathers information with the tools and summarizes its findings, Verify checks them, Synthesize writes the answer. Verify is a model judgement with a structured verdict (`ResearchVerdict`): every claim must be backed by a tool result, nothing may contradict the sources, and the question must be fully covered. A failed check sends the run back to search with the issues it found; verify runs at most `max_verify_rounds` times (default 2), then the run goes on to synthesize, so it always ends with a written answer.

```mermaid
graph LR
    S[search] --> V[verify] --> SY[synthesize] --> D([done])
    V -->|fail, up to max_verify_rounds| S
```

**Best for:** Fact-checking, research reports, tasks requiring verified information.

### Autonomous

The agent receives a pool of reasoning nodes and dynamically decides which to execute at each step. No static edges, the LLM builds its own execution path. The default pool is `reason` (the agent's tools), `analyze` and `synthesize` (writes the answer and finishes).

A chosen step runs its whole tool loop, so one `reason` step can make several tool calls and read their results before the agent picks again. The agent's step choice (the step menu and its JSON reply) never enters the conversation, a tool name given as the next step runs the step that has that tool, and when the agent finishes without running `synthesize`, it runs before the run ends, the reply is always a written answer.

```mermaid
graph LR
    POOL["pool: reason, analyze, synthesize"] --> C{Agent chooses}
    C -->|runs a step| C
    C --> SY[synthesize] --> D([done])
```

**Best for:** Open-ended tasks, exploration, tasks where the optimal reasoning path isn't known ahead of time.

### Deliberate

Deep reasoning: Think before acting, plan the approach, act with tools, observe results carefully, reflect, then answer. Plan and reflect use structured output, so reflect's `continue` / `replan` / `answer` decision always routes; every stage has a budget, and the `answer` stage writes the reply. Slower and more expensive than ReAct.

```mermaid
graph LR
    T[think] --> P[plan] --> AC[act] --> O[observe] --> RF[reflect] --> AN[answer] --> D([done])
    RF -->|continue| AC
    RF -->|replan| P
```

**Best for:** High-stakes decisions, complex analysis, tasks where accuracy matters more than speed.

### Debate

Adversarial debate. A proposer answers with the agent's tools, a critic challenges the answer and sends it back for revision while its severity is above 0.3, a judge renders a verdict (a failed verdict also sends it back), and an `answer` stage writes the reply. Critic and judge use structured output, so their decisions always route; each runs at most `max_rounds` times (default 3).

```mermaid
graph LR
    PR[proposer] --> CR[critic]
    CR -->|severity high| PR
    CR -->|severity low| J[judge]
    J -->|fail| PR
    J -->|pass| AN[answer] --> D([done])
```

**Best for:** Controversial topics, decision-making, generating well-tested arguments.

### Pipeline

Simple sequential chain. Each node runs once in order. No loops, no conditions. Use when you need a fixed sequence of processing steps. A pipeline needs your nodes, so it is a graph, not a pattern name:

```python
graph = PromptGraph.pipeline(
    PromptNode("extract", instructions="Extract key facts."),
    PromptNode("analyze", instructions="Analyze the facts."),
)
agent = await build_agent(..., agent_pattern=graph)
```

```mermaid
graph LR
    S1[step1] --> S2[step2] --> S3[step3] --> D([done])
```

**Best for:** Data processing, ETL, fixed multi-step workflows.

## Building Custom Graphs

### With Reasoning Nodes

Pre-built building bricks, fully configured with instructions, context management, and default flags:

```python
from promptise import build_agent
from promptise.engine import PromptGraph, PromptNode
from promptise.engine.reasoning_nodes import (
    PlanNode, ThinkNode, ReflectNode, SynthesizeNode,
)

graph = PromptGraph("my-agent", nodes=[
    PlanNode("plan", is_entry=True),
    PromptNode("act", inject_tools=True),
    ThinkNode("think"),
    ReflectNode("reflect"),
    SynthesizeNode("answer", is_terminal=True),
])

agent = await build_agent(
    model="openai:gpt-6.1-terra",
    servers=my_servers,
    agent_pattern=graph,
)
```

In autonomous mode (default), `build_agent` wraps two or more edgeless nodes in an [`AutonomousNode`](../engine-nodes.md#autonomousnode) and the agent decides which node to execute next. No edges needed.

!!! note "How reasoning nodes read their fields"
    `PlanNode`, `ReflectNode`, `CritiqueNode`, `ValidateNode`, `ObserveNode`
    and `JustifyNode` read their fields (`subgoals`, `route`, `severity`,
    `passes`, ...) from a structured output when they have an
    `output_schema`, else from a JSON object they ask the model to end its
    reply with. A schema is the more reliable of the two with a model that
    supports structured output (the prebuilt patterns use `PeoatrPlan`,
    `PeoatrReflection`, `DebateCritique`, `DebateVerdict` from
    `promptise.engine.prebuilts`); see
    [Reasoning Nodes](../engine-nodes.md#reasoning-nodes-pre-built-building-bricks).

### With Static Edges

Wire nodes explicitly for a fixed topology:

```python
graph = PromptGraph("pipeline", mode="static")

graph.add_node(PlanNode("plan"))
graph.add_node(PromptNode("execute", inject_tools=True))
graph.add_node(SynthesizeNode("answer"))

graph.sequential("plan", "execute", "answer")
graph.set_entry("plan")

agent = await build_agent(..., agent_pattern=graph)
```

### Per-Node Model Override

Use cheaper models for lightweight tasks, larger models for complex reasoning:

```python
from promptise.engine import PromptGraph, PromptNode
from promptise.engine.reasoning_nodes import SynthesizeNode, ThinkNode

graph = PromptGraph("cost-optimized", nodes=[
    # Smaller model for simple analysis
    ThinkNode("think", model_override="openai:gpt-6-luna"),

    # Main model for tool calling (uses build_agent's model)
    PromptNode("act", inject_tools=True),

    # Larger model for final synthesis
    SynthesizeNode("answer", model_override="openai:gpt-6.2-sol", is_terminal=True),
])
```

`model_override` takes a model id string, a `Model` or a chat model object.
The `LIGHTWEIGHT` flag (set on `ThinkNode`) does not switch models in an agent:
`build_agent` creates the engine without a `lightweight_model`, so use
`model_override` for per-node models.

### Node Flags

Control execution behavior with typed flags:

```python
from promptise.engine import PromptNode, NodeFlag

# Abort the entire graph if this node fails
PromptNode("critical_step", flags={NodeFlag.CRITICAL})

# Retry on failure with exponential backoff
PromptNode("flaky_api", flags={NodeFlag.RETRYABLE})

# Skip this node if the previous one errored
PromptNode("optional_enrichment", flags={NodeFlag.SKIP_ON_ERROR})

# Cache results: same inputs return cached output
PromptNode("expensive_analysis", flags={NodeFlag.CACHEABLE})

# Don't pass conversation history to this node
PromptNode("stateless_classifier", flags={NodeFlag.NO_HISTORY})

# Isolate context: node only sees its input_keys
PromptNode("isolated", flags={NodeFlag.ISOLATED_CONTEXT}, input_keys=["query"])
```

See [Node Flags](../engine-flags.md) for all 18 flags.

### Data Flow Between Nodes

```python
from pydantic import BaseModel

from promptise.engine import PromptNode


class Findings(BaseModel):
    facts: list[str]


# Node A writes its structured output to state.context["search_data"]
PromptNode("extract", output_schema=Findings, output_key="search_data")

# Node B reads specific keys from state
PromptNode("analyze", input_keys=["search_data"])

# Node C gets node "search"'s reply text (state.context["search_output"])
PromptNode("report", inherit_context_from="search")
```

`output_key` receives the node's output: the parsed object with an
`output_schema`, else the reply text (or a strategy's extracted answer, or a
postprocessor's value). `inherit_context_from` works for any `PromptNode`,
since each writes its reply to `state.context["{name}_output"]`.

### Processors

Transform data before/after the LLM call:

```python
from pydantic import BaseModel

from promptise.engine import PromptNode
from promptise.engine.processors import chain_postprocessors, json_extractor, state_writer


class Answer(BaseModel):
    answer: str
    confidence: float
    notes: str


PromptNode("analyze",
    output_schema=Answer,
    postprocessor=chain_postprocessors(
        json_extractor(keys=["answer", "confidence"]),   # keep two fields
        state_writer(fields={"answer": "final_answer"}),  # copy one to state.context
    ),
)
```

A postprocessor receives the node's output: the parsed object with an
`output_schema`, else the reply text (so `json_extractor()` can parse JSON out
of a plain reply).

See [Processors](../engine-processors.md) for all built-in processors.

## How It Integrates

When you pass `agent_pattern=` to `build_agent()`:

1. MCP tools are discovered from servers (as usual)
2. The graph is used instead of the default ReAct graph
3. Nodes with `inject_tools=True` receive the discovered tools
4. All other agent features work unchanged:
    - Memory injection (before graph execution)
    - Input/output guardrails (before/after graph execution)
    - Semantic cache (before/after graph execution)
    - Conversation persistence (`chat()` method)
    - Observability (callbacks propagated through graph)
    - Events and notifications
    - CallerContext per-request identity

### In an Agent Runtime process

A process started by a cron schedule, a webhook or another trigger picks its pattern in its config. `ProcessConfig(agent_pattern=...)` takes the same pattern names, or a `PromptGraph` in code, and every agent the process builds uses it (after a restart, a hot reload or new instructions):

```python
from promptise.runtime import ProcessConfig, TriggerConfig

config = ProcessConfig(
    model="openai:gpt-6.1-terra",
    instructions="Review yesterday's failed orders and plan the fixes.",
    agent_pattern="peoatr",
    triggers=[TriggerConfig(type="cron", cron_expression="0 7 * * *")],
)
```

In a `.agent` manifest it is the top-level `agent_pattern:` key. See [The agent's reasoning pattern](../../runtime/processes.md#the-agents-reasoning-pattern).

## See Also

- [Reasoning Graph Overview](../engine.md): Architecture and engine details
- [All 21 Node Types](../engine-nodes.md): Full parameter reference
- [Node Flags](../engine-flags.md): 18 typed execution flags
- [Prebuilt Patterns](../engine-prebuilts.md): Pattern factory functions
- [Skills Library](../engine-skills.md): 15 pre-configured node factories
- [Building Custom Reasoning Guide](../../guides/custom-reasoning.md): Step-by-step examples

!!! tip "Learn the concept"

    - [AI Agent Reasoning Patterns in Python: From ReAct to Debate](https://www.promptise.com/guides/view/ai-agent-reasoning-patterns) -- How each reasoning pattern works and how to choose one.
    - [ReAct Agent From Scratch in Python: The Reason-Act Loop](https://www.promptise.com/guides/view/build-reliable-reason-and-act-agent-loops-react-from-scratch) -- The Thought, Action, Observation loop built from scratch.
    - [Plan-and-Execute Agents in Python: Beyond the ReAct Loop](https://www.promptise.com/guides/view/plan-and-execute-agent-python) -- When planning first beats a ReAct loop.
