---
seo_title: "MCP Server Routers and Middleware"
description: "Group MCP tools, resources and prompts into routers with prefixes, and add logging, timeouts and other cross-cutting behaviour with middleware."
---

# MCP Server Routers & Middleware

Organize tools into modular routers and add cross-cutting concerns like logging and timeouts via middleware.

## Quick Start

```python
from promptise.mcp.server import MCPServer, MCPRouter, LoggingMiddleware, TimeoutMiddleware

# Create a router for database tools
db_router = MCPRouter(prefix="db", tags=["database"])

@db_router.tool()
async def query(sql: str) -> list:
    """Execute a read-only SQL query."""
    return await run_query(sql)

@db_router.tool()
async def tables() -> list[str]:
    """List all table names."""
    return ["users", "orders", "products"]

# Assemble the server
server = MCPServer(name="api")
server.add_middleware(LoggingMiddleware())
server.add_middleware(TimeoutMiddleware(default_timeout=30.0))
server.include_router(db_router)

if __name__ == "__main__":
    server.run()
```

After mounting, the tools are registered as `db_query` and `db_tables` (prefix + underscore + function name).

## Concepts

**MCPRouter** groups related tools, resources, and prompts into a reusable module: analogous to FastAPI's `APIRouter`. Routers carry their own prefix, tags, auth defaults, middleware, and guards. When mounted on a server via `include_router()`, all registrations are merged into the server's registries.

**Middleware** intercepts every tool call, enabling cross-cutting concerns like logging, timeouts, authentication, and rate limiting. Middleware runs in registration order (first added = outermost), wrapping the handler like layers of an onion.

## Routers

### Creating a router

```python
from promptise.mcp.server import HasScope, MCPRouter

analytics_router = MCPRouter(
    prefix="analytics",    # Prepended to tool names: "analytics_<name>"
    tags=["reporting"],    # Default tags merged with per-tool tags
    guard=HasScope("analytics:read"),  # Router-level guard applied to all tools
)
```

`MCPRouter(*, prefix="", tags=None, auth=None, middleware=None, guards=None, roles=None, guard=None)`:

| Parameter | Default | Description |
|---|---|---|
| `prefix` | `""` | Prepended to tool names with an underscore |
| `tags` | `None` | Merged with each registration's tags |
| `auth` | `None` | `True` requires an authenticated caller for every registration. Only needed on a [server without `auth=`](auth-security.md#servers-without-auth). `False` never opens a registration. Must be `True`, `False` or `None`; anything else raises `TypeError` |
| `middleware` | `None` | Middleware for this router's tools, resources and prompts, run after the server's |
| `guards` | `None` | Guards added to every registration (before its own guards); all must pass |
| `roles` | `None` | A caller needs one of these roles for every registration, in addition to the registration's own `roles=` |
| `guard` | `None` | One guard or guard expression (`&`, `\|`, `~`) added to every registration |

### Registering tools on a router

Routers expose the same decorator API as `MCPServer`:

```python
@analytics_router.tool()
async def daily_report(date: str) -> dict:
    """Generate a daily analytics report."""
    return {"date": date, "views": 1500}

@analytics_router.tool(tags=["admin"], roles=["admin"])
async def reset_counters() -> str:
    """Reset all analytics counters (admin only)."""
    return "Counters reset"
```

### Resources and prompts on routers

```python
@analytics_router.resource("analytics://config", mime_type="application/json")
async def analytics_config() -> str:
    return '{"retention_days": 90}'

@analytics_router.prompt()
async def report_prompt(metric: str) -> str:
    """Generate a prompt for analyzing a metric."""
    return f"Analyze the trend for {metric} over the last 30 days."
```

URIs and prompt names are not prefixed. The router's `roles`, `guard`, `guards`, `middleware` and `tags` apply to its resources and prompts exactly as they do to its tools.

### Mounting routers on the server

```python
from promptise.mcp.server import JWTAuth, MCPServer

# The router's guard and roles need a verified caller: give the server a provider
server = MCPServer(name="platform", auth=JWTAuth(secret="your-secret-key-min-32-chars-long!!"))
server.include_router(analytics_router)
```

Add an extra prefix and tags at mount time. Resource URIs and prompt names are not prefixed, so include a router that has them only once per server:

```python
v2_server = MCPServer(name="platform-v2", auth=JWTAuth(secret="your-secret-key-min-32-chars-long!!"))
v2_server.include_router(analytics_router, prefix="v2", tags=["v2"])
# Tool names: "v2_analytics_daily_report", ...
```

`include_router(router, *, prefix="", tags=None)` **adds** `prefix` in front of the router's own prefix; it does not replace it. Registrations are copied into the server when you call it, so tools added to the router afterwards are not served. Two registrations with the same final name raise `ValueError`.

### Nesting routers

Routers can include other routers for deeper module hierarchies:

```python
reports_router = MCPRouter(prefix="reports")
finance_router = MCPRouter(prefix="finance")

@finance_router.tool()
async def revenue() -> dict:
    return {"total": 1_000_000}

reports_router.include_router(finance_router)
server.include_router(reports_router)
# Tool name: "reports_finance_revenue"
```

### Prefix mechanics

Prefixes are joined with underscores. Given:

- Server `include_router(router, prefix="v1")`
- Router `MCPRouter(prefix="users")`
- Tool function name `search`

The final tool name is `v1_users_search`.

Resource URIs are **not** prefixed: they use the URI you specify.

## Middleware

### How middleware works

A middleware is any async callable matching this signature:

```python
async def my_middleware(ctx: RequestContext, call_next) -> Any:
    # Pre-processing (before the handler runs)
    print(f"Calling {ctx.tool_name}")
    result = await call_next(ctx)
    # Post-processing (after the handler returns)
    print(f"Result: {result}")
    return result
```

`call_next` invokes the next middleware in the chain, or the handler itself at the innermost layer.

### Adding middleware

```python
server.add_middleware(LoggingMiddleware())
server.add_middleware(TimeoutMiddleware(default_timeout=15.0))
```

Or use the decorator form:

```python
@server.middleware
async def track_calls(ctx, call_next):
    ctx.state["start"] = time.time()
    result = await call_next(ctx)
    elapsed = time.time() - ctx.state["start"]
    print(f"{ctx.tool_name} took {elapsed:.3f}s")
    return result
```

The chain runs for tool calls, resource reads and prompt requests alike. `ctx.request_type` says which (`"tool"`, `"resource"` or `"prompt"`), `ctx.tool_name` holds the tool, resource or prompt name, and a resource read sets `ctx.state["resource_uri"]`. Branch on `ctx.request_type` in a middleware that only makes sense for tools.

### Built-in middleware

#### LoggingMiddleware

Logs every tool call with timing information.

```python
from promptise.mcp.server import LoggingMiddleware

server.add_middleware(LoggingMiddleware(log_level=logging.INFO))
```

Output, on the `promptise.server.<server name>` logger: `[abc123def456] search completed in 0.045s` (or `... failed after 0.045s`). `LoggingMiddleware(log_level=logging.INFO)`. For JSON log lines, use [`StructuredLoggingMiddleware`](observability.md).

#### TimeoutMiddleware

Enforces per-call timeouts. Uses the tool's `timeout` setting if present, otherwise falls back to `default_timeout`.

```python
from promptise.mcp.server import TimeoutMiddleware

server.add_middleware(TimeoutMiddleware(default_timeout=30.0))
```

If a tool exceeds the timeout, a `ToolError` with code `TIMEOUT` is returned to the client. It says the call's outcome is unknown, and is `retryable` only for a tool declared with `read_only_hint=True` or `idempotent_hint=True`. `TimeoutMiddleware(default_timeout=30.0)` applies to every request that passes through it (tools, resources and prompts), so include it only when you want a server-wide default.

#### ConcurrencyLimiter

Prevents resource exhaustion by capping the number of in-flight requests. Excess requests are rejected at once (not queued) with a retryable `ConcurrencyLimitError` (code `CONCURRENCY_LIMIT_EXCEEDED`). `ConcurrencyLimiter(max_concurrent=100)`; `0` means unlimited (tracking only). For a cap on one tool, use `@server.tool(max_concurrent=N)`.

```python
from promptise.mcp.server import ConcurrencyLimiter

limiter = ConcurrencyLimiter(max_concurrent=50)
server.add_middleware(limiter)

# Inspect stats at runtime
print(limiter.active_requests)   # Currently in-flight
print(limiter.peak_concurrent)   # Highest observed
print(limiter.total_requests)    # Total since server start
print(limiter.stats())           # {"active": ..., "total": ..., "peak": ..., "max_concurrent": 50}
```

### Writing custom middleware

Implement the middleware protocol as a class:

```python
class AuditMiddleware:
    """Log every tool call to an audit trail."""

    def __init__(self, audit_log: list):
        self._log = audit_log

    async def __call__(self, ctx, call_next):
        self._log.append({
            "tool": ctx.tool_name,
            "client": ctx.client_id,
            "request_id": ctx.request_id,
        })
        return await call_next(ctx)

audit_trail = []
server.add_middleware(AuditMiddleware(audit_trail))
```

### Middleware ordering

Middleware runs in **registration order**: the first middleware added is the outermost layer. `MCPServer(auth=...)` puts authentication ahead of the middleware you add:

```python
server = MCPServer(name="api", auth=jwt_auth)      # 1. Auth runs first (outermost)
server.add_middleware(LoggingMiddleware())         # 2. Runs second
server.add_middleware(TimeoutMiddleware())         # 3. Runs third (innermost)
```

To run an observing middleware ahead of authentication, add it with `server.add_middleware(mw, before_auth=True)`. It sees a call that authentication refuses only when that call reaches MCP: over stdio, or over HTTP on a server with a `public=True` definition. It never sees a request the HTTP transport answers with `401`, and never a call to an unknown name. See [Middleware that runs before authentication](auth-security.md#middleware-that-runs-before-authentication).

The execution flow for a tool call:

```
AuthMiddleware  ->  LoggingMiddleware  ->  TimeoutMiddleware  ->  handler
     <-                  <-                    <-                  <-
```

A call whose arguments fail the tool's input model goes through the same chain:
middleware sees it (authentication, rate limiting and audit count it like any
other call), and the `VALIDATION_ERROR` is raised where the handler would run.
`ctx.state["_tool_arguments"]` is `{}` for such a call, so middleware never sees
the rejected input. The error envelope is bounded: it names the failing fields
and constraints, never the value.

### Router-level middleware

Routers can carry their own middleware that runs **after** server-level middleware:

```python
db_router = MCPRouter(prefix="db", middleware=[TimeoutMiddleware(default_timeout=5.0)])
```

The combined chain for tools on this router is: server middleware, then router middleware, then the handler.

## RequestContext

Every middleware receives a `RequestContext`. A handler gets it by declaring a parameter typed `RequestContext` (it is injected and left out of the tool schema) or by calling `get_context()`, which raises `RuntimeError` outside a request:

| Attribute | Type | Description |
|---|---|---|
| `server_name` | `str` | Name of the MCP server |
| `tool_name` | `str` | Name of the tool, resource or prompt being invoked |
| `request_id` | `str` | The client's `X-Request-ID` header, or a random 12-character hex string |
| `client_id` | `str \| None` | Authenticated client identifier (set by `AuthMiddleware`) |
| `client` | `ClientContext` | Roles, scopes, claims, tenant, IP and user agent of the caller ([Auth](auth-security.md)) |
| `meta` | `dict` | HTTP headers of this request, lower-cased (empty on stdio) |
| `state` | `dict` | Mutable state shared across the middleware chain; `state["tool_def"]` is the definition being invoked |
| `request_type` | `str` | `"tool"`, `"resource"` or `"prompt"` |
| `logger` | `Logger` | `promptise.server.<server name>` (property) |

```python
from promptise.mcp.server import MCPServer, RequestContext, get_context

server = MCPServer(name="ctx-demo")

@server.tool()
async def whoami(ctx: RequestContext) -> dict:
    """Return the caller's identity."""
    return {"client": ctx.client_id, "roles": sorted(ctx.client.roles), "request": ctx.request_id}

def audit_helper() -> str:
    return get_context().tool_name   # works anywhere inside a request
```

`get_request_headers()` returns the HTTP headers of the request being served (an empty dict on stdio); `set_request_headers()` and `clear_request_headers()` exist for transports and tests that need to bind them by hand.

## API Summary

| Symbol | Type | Description |
|---|---|---|
| `MCPRouter(prefix, tags, auth, middleware, guards, roles, guard)` | Class | Modular tool/resource/prompt grouping |
| `router.tool(...)` | Decorator | Register a tool on the router |
| `router.resource(uri, ...)` | Decorator | Register a resource on the router |
| `router.resource_template(uri, ...)` | Decorator | Register a resource template on the router |
| `router.prompt(...)` | Decorator | Register a prompt on the router |
| `router.include_router(sub)` | Method | Nest a sub-router |
| `server.include_router(router)` | Method | Mount a router on the server |
| `server.add_middleware(mw)` | Method | Append middleware to the chain |
| `@server.middleware` | Decorator | Register a middleware function |
| `LoggingMiddleware(log_level)` | Class | Log tool calls with timing |
| `TimeoutMiddleware(default_timeout)` | Class | Enforce per-call timeouts |
| `ConcurrencyLimiter(max_concurrent=100)` | Class | Cap in-flight requests |
| `MiddlewareChain(middlewares=None)` | Class | Run a list of middleware by hand: `await chain.run(ctx, handler, kwargs)` (the server compiles its own chain) |
| `get_context()` | Function | The current `RequestContext` |

!!! tip "Pre-compiled middleware chains"
    Middleware chains are compiled once when the server is built into closures, so no chain is assembled per request. Middleware added after the server starts serving is not part of the compiled chain.

!!! warning "Middleware order matters"
    Authentication must run **before** any middleware that reads `ctx.client_id` or `ctx.state["roles"]`. `MCPServer(auth=...)` places `AuthMiddleware` first for you.

!!! tip "Router prefix convention"
    Use short, lowercase prefixes that describe the domain: `db`, `users`, `reports`. The underscore separator is added automatically.

## What's Next?

- [Authentication & Security](auth-security.md): Add JWT, API keys, and role-based guards
- [Production Features](production-features.md): Add caching, rate limiting, health checks, and metrics
- [Testing](testing.md): Test servers in-process with `TestClient`
- [Client Guide](../client/index.md): Connect to your server from Python code
