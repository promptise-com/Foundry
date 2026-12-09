---
title: "MCP Client: native Python client for the Model Context Protocol"
seo_title: "Python MCP Client: Connect to MCP Servers"
description: "Connect to one or many MCP servers with MCPClient and MCPMultiClient: bearer token and API key auth, HTTP, SSE and stdio, tool calls, resources and prompts."
keywords: MCP client Python, Model Context Protocol client, MCP client SDK, MCPMultiClient, MCPClient, MCP tool adapter, LangChain MCP
---

# MCP Client

Connect to MCP servers as a client: authenticate, discover tools, and invoke them programmatically.

## Quick Start

```python
import asyncio
from promptise import MCPClient

async def main():
    async with MCPClient(url="http://localhost:8080/mcp") as client:
        tools = await client.list_tools()
        print(f"Discovered {len(tools)} tools")

        result = await client.call_tool("add", {"a": 1, "b": 2})
        print(result.content[0].text)  # "3"

asyncio.run(main())
```

## Concepts

The client library has three classes:

- **MCPClient** connects to a single MCP server. It handles transport selection (HTTP, SSE, stdio), auth header injection, and session lifecycle.
- **MCPMultiClient** connects to multiple servers simultaneously and routes `call_tool` to the correct server based on tool discovery.
- **MCPToolAdapter** converts MCP tools into LangChain `BaseTool` instances for use with LangGraph agents.

All three use async context managers to manage connection lifecycle.

## MCPClient

### Unauthenticated connection

```python
async with MCPClient(url="http://localhost:8080/mcp") as client:
    tools = await client.list_tools()
```

### Bearer token authentication

```python
async with MCPClient(
    url="http://localhost:8080/mcp",
    bearer_token="eyJhbGciOiJIUzI1NiIs...",
) as client:
    result = await client.call_tool("search", {"query": "python"})
```

The `bearer_token` is injected as an `Authorization: Bearer <token>` header on every request.

### Short-lived tokens

A fixed `bearer_token` stops working when it expires. A server that refuses unauthenticated requests at the transport (`MCPServer(auth=...)` with nothing `public=True`, or `require_auth=True`) answers `401`, and the call fails with `MCPConnectionRejectedError` (`mid_session=True`). A server with a `public=True` definition answers `200` instead, and the call returns an `AUTHENTICATION_ERROR` tool result. For tokens that expire while the client is open, such as an agent identity's credential, pass `bearer_token_provider` instead: a callable (sync or async) that returns the current token:

```python
async with MCPClient(
    url="https://billing.internal/mcp",
    bearer_token_provider=lambda force: identity.get_credential(
        "api://billing", force_refresh=force
    ),
) as client:
    result = await client.call_tool("search", {"query": "python"})
```

- Its type is `promptise.mcp.client.BearerTokenProvider`: `Callable[[bool], str | None | Awaitable[str | None]]`. The argument is `force` (`True` after a `401`); returning `None` sends no `Authorization` header.
- It is asked on every HTTP request, so keep it cheap (cache the token, as `AgentIdentity.get_credential` does). Sync callables run in a worker thread.
- When the server answers `401`, it is called with `force=True` and the request is re-sent once with the new token. If that is refused too, the call fails with `MCPConnectionRejectedError`.
- Only an HTTP `401` triggers that refresh. A server with a `public=True` definition never answers `401`: a rejected token comes back as an `AUTHENTICATION_ERROR` tool result (`isError`), the provider is not called with `force=True`, and nothing is re-sent. Against such a server, return a token that is still valid from every call of the provider.
- When it returns a token other than the one the session was opened with, the client opens a new session for the next call (a server created with `auth=` binds a session to the token that opened it and answers `404` to any other); calls still running on the old session finish there and are never re-sent.
- If it raises, the call fails with `MCPCredentialError` and nothing is sent, never a request without the credential.

`build_agent(identity=...)` wires this up for every HTTP/SSE server without a credential of its own (`bearer_token`, `api_key`, or an `Authorization` / `x-api-key` header), scoped to the server's `audience`. A caller token forwarded with `call_tool(..., bearer_token=...)` (see [Calling a tool as a specific user](#calling-a-tool-as-a-specific-user)) takes precedence: the per-caller session presents the caller's token, not the provider's.

### API key authentication

```python
async with MCPClient(
    url="http://localhost:8080/mcp",
    api_key="sk-my-secret-key",
) as client:
    tools = await client.list_tools()
```

The `api_key` is injected as an `x-api-key` header on every request.

### Custom headers

```python
async with MCPClient(
    url="http://localhost:8080/mcp",
    headers={"x-org-id": "acme-corp", "x-trace-id": "abc123"},
) as client:
    tools = await client.list_tools()
```

### Transports

MCPClient supports three transports:

| Transport | Use case | Required params |
|---|---|---|
| `"http"` (default) | Streamable HTTP for remote servers | `url` |
| `"sse"` | Server-Sent Events for streaming | `url` |
| `"stdio"` | Local process communication | `command`, `args` |

**HTTP (default):**

```python
async with MCPClient(url="http://localhost:8080/mcp") as client:
    ...
```

**SSE:**

```python
async with MCPClient(url="http://localhost:8080/sse", transport="sse") as client:
    ...
```

**stdio:**

```python
async with MCPClient(
    transport="stdio",
    command="python",
    args=["my_server.py"],
    env={"MY_VAR": "value"},
) as client:
    ...
```

### Constructor parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `url` | `str \| None` | `None` | Server endpoint URL (HTTP/SSE) |
| `transport` | `str` | `"http"` | Transport type: `"http"`, `"sse"`, `"stdio"` |
| `headers` | `dict[str, str]` | `{}` | Extra HTTP headers |
| `bearer_token` | `str \| None` | `None` | Bearer token (auto-injected as `Authorization` header) |
| `api_key` | `str \| None` | `None` | API key (auto-injected as `x-api-key` header) |
| `command` | `str \| None` | `None` | Executable for stdio transport |
| `args` | `list[str]` | `[]` | Arguments for the stdio command |
| `env` | `dict[str, str]` | `{}` | Environment variables for the stdio process |
| `cwd` | `str \| None` | `None` | Working directory for the stdio process |
| `timeout` | `float` | `30.0` | HTTP request timeout in seconds |
| `elicitation_callback` | SDK `ElicitationFnT \| None` | `None` | Answers the server's MCP elicitation requests; the elicitation capability is declared only when set. See [Answering elicitation](#answering-elicitation-server-side-approval-gates) |
| `auto_reconnect` | `bool` | `True` | Open a new session and retry once when an HTTP/SSE server has lost the session: see [Reconnecting after a server restart](#reconnecting-after-a-server-restart). Ignored for stdio |
| `bearer_token_provider` | `Callable[[bool], str \| None]` (or async) | `None` | Returns the current token on every request, instead of `bearer_token`: see [Short-lived tokens](#short-lived-tokens). HTTP/SSE only |
| `protocol` | `str` | `"handshake"` | `"handshake"` always opens the connection with `initialize`. `"auto"` (mcp 2.x, HTTP and stdio) uses the 2026-07-28 protocol when the server offers it. See [Protocol versions](#protocol-versions) |

### Fetching tokens

Use the static `fetch_token` helper to acquire a JWT from a server's built-in token endpoint:

```python
token = await MCPClient.fetch_token(
    "http://localhost:8080/auth/token",
    client_id="agent-admin",
    client_secret="admin-secret",
)

async with MCPClient(url="http://localhost:8080/mcp", bearer_token=token) as client:
    tools = await client.list_tools()
```

`fetch_token` sends a standard OAuth 2.0 `client_credentials` request (RFC 6749: a form-encoded POST with `grant_type`, `client_id` and `client_secret`) and returns the `access_token` string from the JSON response. It works against the built-in endpoint and any token endpoint that accepts client credentials in the request body; against a built-in endpoint from Promptise 1.3.2 or earlier, which reads JSON only, it retries once as JSON.

!!! warning "Production token acquisition"
    `fetch_token` is a convenience for development when the server has a built-in token endpoint. In production, obtain tokens from your Identity Provider (Auth0, Keycloak, Okta) and pass them via `bearer_token`.

### Calling tools

```python
async with MCPClient(url="http://localhost:8080/mcp", bearer_token=token) as client:
    # List available tools
    tools = await client.list_tools()
    for tool in tools:
        print(f"{tool.name}: {tool.description}")

    # Call a tool with arguments
    result = await client.call_tool("search_employees", {
        "query": "python",
        "remote_only": True,
        "limit": 5,
    })

    # Extract text from result
    for item in result.content:
        if hasattr(item, "text"):
            print(item.text)
```

### Progress notifications

Long-running tools can report progress (`ProgressReporter` on a Promptise server). Pass a `progress_callback` to receive it; it is awaited for each notification the server sends for that call:

```python
async def on_progress(progress: float, total: float | None, message: str | None) -> None:
    print(f"{progress}/{total} {message or ''}")

result = await client.call_tool("crawl_site", {"pages": 3}, progress_callback=on_progress)
```

Without a callback the call carries no progress token, and servers don't send progress for it. `MCPMultiClient.call_tool()` accepts the same argument. Agents built with `build_agent()` take `on_tool_progress=` instead: see [Progress Reporting](../server/resilience-patterns.md#receiving-progress-in-a-promptise-client-or-agent).

### Accessing the session

For advanced use cases, access the underlying MCP `ClientSession`:

```python
async with MCPClient(url="http://localhost:8080/mcp") as client:
    session = client.session  # mcp.client.session.ClientSession
    headers = client.headers  # Read-only copy of HTTP headers
```

### Answering elicitation (server-side approval gates)

A server can ask the human behind the client for input mid-call through MCP
elicitation. The common case is a server-side
[approval gate](../server/approval-gates.md): `ElicitationApprover` (the
default on [MCPcast](../server/mcpcast.md#human-approval)-generated servers
with `env-token`, `passthrough` or `none` auth) asks the client to confirm each
gated tool call.

By default `MCPClient` declares **no** elicitation support, so such a server
denies the call with `APPROVAL_DENIED` and nothing runs. That is fail-closed and
stays the behaviour until you pass `elicitation_callback`. The callback has the
MCP SDK's signature, `async (context, params) -> ElicitResult | ErrorData`. To
send the requests to a human through any
[approval handler](../../core/approval.md), use
`approval_elicitation_callback`:

```python
from promptise.approval import CallbackApprovalHandler, approval_elicitation_callback
from promptise.mcp.client import MCPClient

async def ask_human(request):
    print(request.context_summary)                     # the server's own message
    print(f"{request.tool_name}({request.arguments})") # the call this client sent
    return input("Approve? [y/N] ").strip().lower() == "y"

client = MCPClient(
    transport="stdio",
    command="python",
    args=["petstore-mcp/server.py"],
    env={"MCPCAST_UPSTREAM_TOKEN": "Bearer <your API token>"},
    elicitation_callback=approval_elicitation_callback(
        CallbackApprovalHandler(ask_human),
        server_name="petstore",
        in_flight=lambda: client.in_flight_calls,
    ),
)
async with client:
    result = await client.call_tool("add_pet", {"name": "Rex"})
```

`build_agent(approval=...)` does this for every server automatically (see
[Server-side approval gates](../../core/approval.md#server-side-approval-gates)).
`examples/mcp/approve_server_gates.py` runs both cases, with and without a
handler, against a gated server and needs no LLM.

A request carries no tool name on the wire, so the client relates it to a call
itself. `client.in_flight_calls` lists the `call_tool` requests still awaiting a
result (`InFlightToolCall`: `name`, `arguments` and the caller's `contextvars`
snapshot). With exactly one call in flight, the approval request gets that
call's tool name and arguments. Otherwise the reviewer decides from the
server's message alone.

What the client guarantees:

- **No acceptance without a handler decision.** A callback that raises is answered with a JSON-RPC error, which a fail-closed server reads as a denial, and the session stays up.
- **Only confirmations are answered.** `approval_elicitation_callback` accepts only an empty form or a form whose one decision field is a boolean from `CONFIRMATION_FIELDS` (`approve`, `confirm`, `proceed`, ...). URL-mode requests, and forms that ask for anything else, are declined without asking the handler.
- **Elicitation is sequential per connection.** The MCP SDK handles server requests on the session's receive loop, so while a reviewer decides, other responses from that server wait. Keep handler timeouts below the server's approval timeout.

`MCPMultiClient(clients, elicitation_callback=...)` installs a default callback
on every client that has none of its own. The SDK callback does not say which
server asked, so give each `MCPClient` its own callback when the handler needs
the server name.

### Protocol versions

By default `MCPClient` opens every connection with the `initialize` handshake, which every MCP server accepts. The connection then has a session: the server can keep per-session state and send elicitation requests mid-call. With `protocol="auto"` (mcp 2.x SDK, HTTP or stdio) the client asks the server with `server/discover` first and uses the 2026-07-28 protocol revision when the server offers it, or falls back to the handshake:

```python
async with MCPClient(url=url, protocol="auto", elicitation_callback=answer) as client:
    print(client.protocol_version)  # "2026-07-28" against a server that offers it
    result = await client.call_tool("checkout", {"cart": "c1"})
```

At 2026-07-28 each request stands alone. A server that needs input answers a tool call with an `InputRequiredResult`; the client runs `elicitation_callback` on each question and sends the call again with the answers (up to 10 rounds), so `call_tool` returns the final result as before. Without a callback the server is told the client can't answer. There is no session, so a server tool that keeps per-session state answers with an error (a Promptise server's `SESSION_REQUIRED`): keep the handshake for such servers. `build_agent` and the Agent Runtime connect with the handshake.

## MCPMultiClient

Connect to multiple servers and aggregate their tools. Routes `call_tool` to the correct server automatically.

```python
from promptise import MCPClient, MCPMultiClient

multi = MCPMultiClient({
    "hr": MCPClient(url="http://hr-server:8080/mcp", bearer_token=hr_token),
    "docs": MCPClient(url="http://docs-server:9090/mcp", api_key="sk-docs"),
})

async with multi:
    # Discover tools from all servers
    tools = await multi.list_tools()
    print(f"Total tools: {len(tools)}")

    # Call a tool -- routed to the correct server
    result = await multi.call_tool("search_employees", {"query": "python"})

    # Inspect routing
    print(multi.tool_to_server)  # {"search_employees": "hr", "search_docs": "docs"}
    print(multi.servers)         # {"hr": <MCPClient>, "docs": <MCPClient>}
```

### Calling a tool as a specific user

`call_tool(..., bearer_token=...)` sends that token as
`Authorization: Bearer <token>` instead of the server's configured
credentials. It is what `build_agent()` uses to make each invocation's tool
calls as the invoking user (`CallerContext.bearer_token`):

```python
async with multi:
    await multi.list_tools()
    alice_view = await multi.call_tool("my_tickets", {}, bearer_token=alice_jwt)
    bob_view = await multi.call_tool("my_tickets", {}, bearer_token=bob_jwt)
```

Each distinct token gets its own MCP session to the server: opened on first
use, reused by later calls with the same token, and closed after
`caller_session_idle_timeout` seconds unused (default 300). At most
`max_caller_sessions` idle sessions stay open (default 256; least recently
used first). Concurrent calls with different tokens never share a session,
a header or an HTTP connection, and a session in use is never closed. The token replaces any
`Authorization` header the client was configured with; other headers,
including `x-api-key`, are kept. A server that rejects the token raises
`MCPConnectionRejectedError` for that call only.

stdio servers have no request headers: the token is ignored for them and a
warning is logged once per server. `MCPClient.with_bearer_token(token)`
returns an unconnected copy of a client that authenticates with *token*, if
you manage sessions yourself.

### Tool name collisions

If two servers expose a tool with the same name, the server listed last wins: `list_tools()` returns only its copy, `call_tool()` routes the name to it, and a warning names both servers. The other copy is not reachable through `MCPMultiClient` (or an agent built on it), so use server-specific prefixes on your MCP servers to avoid collisions.

### Error handling

```python
from promptise import MCPClientError

try:
    result = await multi.call_tool("unknown_tool", {})
except MCPClientError as e:
    print(f"Error: {e}")
    # "Unknown tool 'unknown_tool'. Call list_tools() first to discover tools."
```

### Rejected connections

When an HTTP server answers the `initialize` handshake with a 4xx status, connecting raises `MCPConnectionRejectedError` (a subclass of `MCPClientError`) immediately. The most common case is a server that authenticates every tool (`MCPServer(auth=...)` with nothing `public=True`) receiving no credentials, or the wrong ones:

```python
from promptise import MCPClient, MCPConnectionRejectedError

try:
    async with MCPClient(url="http://localhost:8080/mcp") as client:
        tools = await client.list_tools()
except MCPConnectionRejectedError as e:
    print(e.status_code)  # 401
    print(e)
    # "Server at http://localhost:8080/mcp rejected the connection:
    #  401 Unauthorized. Check the bearer_token/api_key configured for it."
```

Through `MCPMultiClient` and `build_agent()` the message names the server instead (`Server 'orders' rejected the connection: 401 Unauthorized. ...`) and `e.server_name` is set. A `404` (usually a URL without the `/mcp` path) points you at the URL instead of the credentials:

```text
Server at http://localhost:8080 rejected the connection: 404 Not Found.
Check the URL (http://localhost:8080); Promptise servers serve MCP at /mcp.
```

Retrying with the same configuration fails the same way, so fix the credentials or URL instead of retrying.

Other connection failures (server down, connection refused) raise a plain `MCPClientError` such as `Failed to connect to http://localhost:8080/mcp (ConnectError: ...)`. If an established connection drops during a call, that call raises `MCPClientError` (`Connection to ... was lost`) at once. An error the server answers with is not a lost connection, whatever its JSON-RPC code: reading a resource whose handler raised `ToolError` raises `MCPClientError: Failed to read resource 'docs://pages/holidays': There is no handbook page 'holidays'.`, and the session keeps working. The failure never cancels the task that opened the client, because the client owns its transport in a task of its own. That also makes it safe to close a client from a different task than the one that opened it.

### Reconnecting after a server restart

A Streamable HTTP server keeps its sessions in memory. After a restart or redeploy it answers the old `mcp-session-id` with `404`, and the MCP specification requires the client to start a new session. `MCPClient` does this transparently:

1. A call answered `404` for its session opens a new session (`initialize`) and is retried **once**. The server refused the request without running it, so the retry cannot run a tool twice. Concurrent calls that hit the same lost session share one re-initialisation.
2. A connection that drops **during** a call (the server died mid-request) is not retried (the tool may already have run) and that call raises `MCPClientError`. The next call opens a new session, so the client recovers as soon as the server is back.
3. `MCPMultiClient` (and so every agent from `build_agent()`) then re-lists that server's tools, so routing follows the tools the new deployment serves.

```python
async with MCPClient(url="http://localhost:8080/mcp") as client:
    await client.call_tool("check_stock", {"sku": "SKU-1"})
    # ... the server is redeployed ...
    await client.call_tool("check_stock", {"sku": "SKU-1"})  # new session, same result
    print(client.session_generation)  # 2
```

`client.session_generation` counts the sessions the client has opened (`1` after connecting). Pass `auto_reconnect=False` to handle a lost session yourself; the call then raises `MCPClientError` saying the server no longer knows the session.

If the retry is answered `404` as well, the request reached a process that does not hold the brand-new session either (typically several replicas or workers behind a load balancer without sticky sessions. The error says so; route each `mcp-session-id` to one process, or serve the app stateless (see [Deployment) Sessions, restarts and replicas](../server/deployment.md#sessions-restarts-and-replicas)).

The legacy SSE transport has no session-level `404`: when its stream breaks, the call in progress fails and the next call opens a new session.

### Connections

An `MCPClient` keeps one MCP session while it is open, and its HTTP requests share keep-alive connections: calls made one after another reuse one connection, and concurrent calls take one each. A Streamable HTTP session also holds one connection for the event stream the server sends on. Idle connections stay open for 5 seconds (at most 20 of them); one that the server has closed meanwhile is replaced on the next call, on the same session.

With a busy agent this matters: a client that opened a new TCP connection per request would leave each closed one in `TIME_WAIT` for 30 seconds or more, and at a few hundred calls per second the machine would run out of local ports (`Can't assign requested address`).

## Resources and prompts

Besides tools, an MCP server can publish **resources** (documents and data, by URI) and **prompts** (ready-made instructions, by name). `MCPClient` and `MCPMultiClient` read both:

```python
async with MCPClient(url="http://localhost:8080/mcp", api_key="sk-docs") as client:
    resources = await client.list_resources()            # list[Resource]
    templates = await client.list_resource_templates()   # list[ResourceTemplate]

    result = await client.read_resource("docs://pages/refunds")
    item = result.contents[0]
    print(item.mime_type)       # e.g. "text/markdown" (item.mimeType with mcp 1.x)
    print(item.text)            # TextResourceContents; binary data arrives
                                # base64-encoded in BlobResourceContents.blob

    prompts = await client.list_prompts()                # list[Prompt]
    prompt = await client.get_prompt("code_review", {"code": src, "strict": True})
    for message in prompt.messages:
        print(message.role, message.content.text)
```

MCP carries prompt arguments as strings. `get_prompt` sends strings as they are and other values as JSON (`True` → `"true"`, `3` → `"3"`); a Promptise server converts them back to the prompt's parameter types.

The list methods fetch every page. A read the server refuses (unknown URI, missing credentials, a guard such as `roles=["admin"]`) raises `MCPClientError`.

`MCPMultiClient` routes `read_resource` by URI (static resources first, then the servers' URI templates) and `get_prompt` by name. It discovers what each server serves on the first call that needs it, or when you call `list_resources()`, `list_resource_templates()` or `list_prompts()`. Pass `server=` to pick a server yourself, and `bearer_token=` to read as a caller over that caller's own session, as with `call_tool`:

```python
async with multi:
    page = await multi.read_resource("docs://pages/refunds")
    plan = await multi.get_prompt("onboarding", {"name": "Ada"}, server="hr")
    payroll = await multi.read_resource("hr://payroll", bearer_token=user_token)
    print(multi.resource_to_server, multi.template_to_server, multi.prompt_to_server)
```

To give an agent these resources and prompts, see `build_agent(expose_resources=True, expose_prompts=True)` in [Building Agents](../../core/agents/building-agents.md).

## MCPToolAdapter

Convert MCP tools into LangChain `BaseTool` instances for use with LangGraph or any LangChain-compatible agent.

```python
from promptise import MCPClient, MCPMultiClient, MCPToolAdapter

multi = MCPMultiClient({
    "hr": MCPClient(url="http://localhost:8080/mcp", bearer_token=token),
})

async with multi:
    adapter = MCPToolAdapter(multi)
    lc_tools = await adapter.as_langchain_tools()

    # Each tool is a LangChain BaseTool with a Pydantic args_schema
    for tool in lc_tools:
        print(f"{tool.name}: {tool.description}")
        print(f"  Schema: {tool.args_schema.model_json_schema()}")

    # Invoke directly
    result = await lc_tools[0].ainvoke({"query": "revenue"})
```

### Recursive schema handling

`MCPToolAdapter` builds fully-typed Pydantic models from MCP JSON Schemas, including:

- Nested objects (e.g., `Address` inside `CreateEmployeeRequest`)
- Arrays of objects
- `$ref` / `$defs` references
- Union types
- Field constraints (`minLength`, `pattern`, `ge`, `le`, etc.)
- Default values and descriptions

### Tracing callbacks

Attach callbacks for observability. Integrate with Datadog, Prometheus, OpenTelemetry, or any logging backend:

```python
def on_before(tool_name: str, kwargs: dict) -> None:
    print(f"Calling {tool_name} with {kwargs}")

def on_after(tool_name: str, result) -> None:
    print(f"{tool_name} returned successfully")

def on_error(tool_name: str, exc: Exception) -> None:
    print(f"{tool_name} failed: {exc}")

def on_progress(tool_name: str, progress: float, total: float | None, message: str | None) -> None:
    print(f"{tool_name}: {progress}/{total} {message or ''}")  # may also be async

adapter = MCPToolAdapter(
    multi,
    on_before=on_before,
    on_after=on_after,
    on_error=on_error,
    on_progress=on_progress,  # progress notifications during a call
)
lc_tools = await adapter.as_langchain_tools()
```

### Tool introspection

Get metadata about discovered tools without converting to LangChain:

```python
tool_infos = await adapter.list_tool_info()
for info in tool_infos:
    print(f"{info.name} (server: {info.server_guess})")
    print(f"  {info.description}")
    print(f"  Schema: {info.input_schema}")
```

## Complete Example

A client that acquires a token, connects to a server, discovers tools, and calls them:

```python
import asyncio
import json
from promptise import MCPClient, MCPMultiClient, MCPToolAdapter

SERVER_URL = "http://127.0.0.1:8080"

async def main():
    # 1. Acquire a token
    token = await MCPClient.fetch_token(
        f"{SERVER_URL}/auth/token",
        client_id="agent-admin",
        client_secret="admin-secret",
    )

    # 2. Single-server connection
    async with MCPClient(url=f"{SERVER_URL}/mcp", bearer_token=token) as client:
        tools = await client.list_tools()
        print(f"Discovered {len(tools)} tools")

        result = await client.call_tool("list_employees")
        for item in result.content:
            if hasattr(item, "text"):
                employees = json.loads(item.text)
                print(f"Found {len(employees)} employees")

    # 3. Multi-server with LangChain adapter
    multi = MCPMultiClient({
        "hr": MCPClient(url=f"{SERVER_URL}/mcp", bearer_token=token),
    })

    async with multi:
        adapter = MCPToolAdapter(multi)
        lc_tools = await adapter.as_langchain_tools()
        print(f"Converted {len(lc_tools)} tools for LangChain")

        # These tools are ready for build_agent(extra_tools=lc_tools)

asyncio.run(main())
```

## API Summary

| Symbol | Type | Description |
|---|---|---|
| `MCPClient(url, transport, bearer_token, ...)` | Class | Single-server MCP client |
| `MCPClient.fetch_token(token_url, client_id, client_secret, *, timeout=10.0)` | Static method | Acquire a JWT from a token endpoint |
| `client.with_bearer_token(token)` | Method | An unconnected copy of the client that authenticates with *token* |
| `client.supports_bearer_token` | Property | `False` for stdio (no request headers) |
| `client.transport` | Property | `"http"`, `"sse"` or `"stdio"` |
| `client.list_tools()` | Method | Discover all tools on the server |
| `client.call_tool(name, arguments, progress_callback=None)` | Method | Call a tool and get a `CallToolResult`; the callback receives progress notifications |
| `client.list_resources()` / `client.list_resource_templates()` | Method | Discover the server's resources and resource templates |
| `client.read_resource(uri)` | Method | Read a resource and get a `ReadResourceResult` |
| `client.list_prompts()` | Method | Discover the server's prompts |
| `client.get_prompt(name, arguments)` | Method | Get a rendered prompt as a `GetPromptResult` |
| `client.in_flight_calls` | Property | `InFlightToolCall`s awaiting a result (for relating elicitation to a call) |
| `client.session` | Property | Underlying MCP `ClientSession` (no automatic reconnect for calls made on it directly) |
| `client.session_generation` | Property | Number of sessions opened; grows by one on each transparent re-initialisation |
| `client.headers` | Property | Read-only copy of HTTP headers |
| `MCPMultiClient(clients, *, elicitation_callback=None, max_caller_sessions=256, caller_session_idle_timeout=300.0)` | Class | Multi-server aggregating client |
| `approval_elicitation_callback(handler, ...)` | Function | Elicitation callback that asks an approval handler (`promptise.approval`) |
| `multi.list_tools()` | Method | Discover tools from all servers |
| `multi.call_tool(name, arguments=None, *, bearer_token=None, progress_callback=None)` | Method | Call a tool, auto-routed to the correct server; `bearer_token` calls as that user |
| `multi.tool_to_server` | Property | Tool name to server name mapping |
| `multi.read_resource(uri, *, server=None, bearer_token=None)` | Method | Read a resource, routed by URI |
| `multi.get_prompt(name, arguments, *, server=None, bearer_token=None)` | Method | Get a prompt, routed by name |
| `multi.resource_to_server` / `template_to_server` / `prompt_to_server` | Property | Routing maps filled by discovery |
| `multi.servers` | Property | Server name to `MCPClient` mapping |
| `MCPToolAdapter(multi, *, on_before=None, on_after=None, on_error=None, optimize=None, forward_caller_token=False, on_progress=None)` | Class | MCP-to-LangChain tool converter ([Tool Adapter](tool-adapter.md)) |
| `MCPToolError` | Exception | A tool call that returned an error result, raised by adapter tools ([Tool Adapter](tool-adapter.md)) |
| `adapter.as_langchain_tools()` | Method | Convert MCP tools to `BaseTool` instances |
| `adapter.list_tool_info()` | Method | Get tool metadata for introspection |
| `MCPClientError` | Exception | Raised on client operation failures |
| `MCPConnectionRejectedError` | Exception | The server refused the handshake with a 4xx, or an established session's credential (`status_code`, `reason`, `url`, `server_name`, `mid_session`) |
| `MCPCredentialError` | Exception | `bearer_token_provider` could not supply a token; nothing was sent |

!!! tip "Persistent connections"
    `MCPClient` and `MCPMultiClient` maintain persistent connections for the lifetime of the context manager. Avoid creating a new client per tool call: instead, keep the client alive for the duration of your agent session.

!!! warning "Call list_tools() before call_tool()"
    With `MCPMultiClient`, you must call `list_tools()` at least once before `call_tool()` so the client can discover which server owns each tool. Without discovery, `call_tool()` raises `MCPClientError`.

!!! tip "LangChain integration"
    The tools returned by `MCPToolAdapter.as_langchain_tools()` are standard LangChain `BaseTool` instances. Pass them directly to `build_agent(extra_tools=lc_tools)` or any LangChain-compatible workflow.

## What's Next?

- [Tool Adapter](tool-adapter.md): Convert MCP tools to LangChain `BaseTool` instances
- [Step-by-Step Guide](../../guides/production-mcp-servers.md): Build the server your client connects to
- [Server Fundamentals](../server/building-servers.md): Full reference for tools, resources, and config
- [Auth & Security](../server/auth-security.md): Set up JWT auth on the server side

!!! tip "Learn the concept"

    - [How to Connect MCP Servers to Your AI Agent in Python](https://www.promptise.com/guides/view/connect-mcp-servers-to-ai-agent-python): Connect local and remote MCP servers to an agent.
    - [MCP Transports: stdio vs Streamable HTTP vs SSE (Python)](https://www.promptise.com/guides/view/mcp-transports-stdio-streamable-http-sse): How each transport looks on the wire.
