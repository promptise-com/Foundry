---
seo_title: "MCP Server Authentication: JWT and API Keys"
description: "Secure an MCP server with JWT, asymmetric JWT, JWKS and API key auth, role and scope guards, client context, request tracing and dependency injection."
---

# MCP Server Authentication & Security

Secure your MCP servers with JWT tokens, API keys, role-based guards, and dependency injection.

## Quick Start

```python
from promptise.mcp.server import (
    MCPServer, AuthMiddleware, JWTAuth, HasRole, Depends, LoggingMiddleware,
)

server = MCPServer(name="secure-api", auth=JWTAuth(secret="my-secret-key"))
server.add_middleware(LoggingMiddleware())

@server.tool(roles=["admin"])
async def delete_user(user_id: str) -> str:
    """Delete a user (admin only)."""
    return f"Deleted {user_id}"

@server.tool()
async def list_users() -> list[str]:
    """List users (any authenticated client)."""
    return ["alice", "bob"]

@server.tool(public=True)
async def health() -> str:
    """Public health check (no auth required)."""
    return "ok"

if __name__ == "__main__":
    server.run(transport="http", host="127.0.0.1", port=8080)
```

`auth=` on the server protects every tool, resource and prompt. `public=True` is the only way to open one, so unauthenticated clients can call `health` and nothing else.

## Secure by default

`MCPServer(auth=provider)` does three things:

1. It installs an `AuthMiddleware` for the provider, ahead of every other middleware.
2. Every tool, resource and prompt needs a verified caller, including those from routers, mounts, OpenAPI imports and `include_prompts()`, and those registered while the server is running.
3. A caller without valid credentials sees only the public definitions in `tools/list`, `resources/list` and `prompts/list`.

| You write | Who may call it |
|---|---|
| `@server.tool()` | Any authenticated caller |
| `@server.tool(roles=["admin"])` | A caller with one of the roles |
| `@server.tool(guard=HasRole("admin") \| HasScope("users:write"))` | A caller the guard expression allows |
| `@server.tool(public=True)` | Everyone |

`public=True` cannot be combined with `roles=`, `auth=True` or an identity guard: that raises `ValueError` when the tool is registered. A public tool also cannot sit in a router that requires a caller. Pass an `AuthMiddleware` as `auth=` when you need its `on_authenticate` hook or a custom `tenant_claim`:

```python
server = MCPServer(name="secure-api", auth=AuthMiddleware(jwt_auth, on_authenticate=enrich))
```

Over HTTP, a server with no public definitions refuses a request without a valid credential with `401` before it reaches MCP. With a public definition, the server accepts the connection and authenticates each call.

### What to know about public definitions

- **A public tool does not identify the caller.** Authentication is skipped for it, even when a valid credential is sent: `ctx.client_id` is `None`. Rate limits and caches treat all its callers as one. Leave a tool protected when it needs to know who is calling.
- **One public definition turns the HTTP `401` off.** The connection has to be accepted so the public definition can be reached. Every other call is still refused one by one. A session opened with a valid credential stays bound to it: a request for that session with another credential, or with none, gets `404`. A caller that has not been verified gets `AUTHENTICATION_ERROR` for an unknown name as well as for a protected one, so it cannot probe what the server has. Use `require_auth=True` when nothing may be public.
- **Public definitions can be added to a running server.** Whether a request without a credential is refused is decided per request.
- **stdio has no credential channel.** On a server run over stdio, every definition that is not public is refused. Serve an `auth=` server over HTTP.
- **A mounted server brings its own rules.** When a child server with its own provider is mounted, both the parent's and the child's authentication run on its tools, and both read the same request. A caller needs a credential both accept, and `mount()` logs a warning. To let one provider decide, give parent and child the same provider object, or mount a child without `auth=` and let the parent protect it.

### Rules add up

The server, every router around a definition and the definition itself each add rules. Nothing below can remove a rule from above:

```python
admin = MCPRouter(prefix="admin", roles=["admin"])   # every tool in it needs the admin role

@admin.tool(guard=HasScope("users:write"))           # and this one the scope too
async def delete_user(user_id: str) -> str: ...

server.include_router(admin)
```

`MCPRouter(auth=False)` does not open a tool: a router can add authentication and never remove it.

### Servers without `auth=`

A server created without `auth=` works as in earlier versions: a definition is protected when it says `auth=True`, `roles=` or has an identity guard, and you add the middleware yourself with `server.add_middleware(AuthMiddleware(provider))`. Existing servers need no change. On a server with `auth=`, `auth=True` is redundant and emits a `DeprecationWarning`.

## Concepts

The auth system has three layers:

1. **Auth providers** (`JWTAuth`, `APIKeyAuth`, `AsymmetricJWTAuth`) verify credentials and extract client identity.
2. **AuthMiddleware** runs in the middleware chain, calling the provider for every tool, resource and prompt that is not `public=True`. `MCPServer(auth=provider)` installs it for you. On success, it populates `ctx.client` with a structured `ClientContext` containing identity, roles, scopes, JWT claims, IP address, and user-agent.
3. **Guards** (`RequireAuth`, `HasRole`, `HasAllRoles`, `HasScope`, `HasAllScopes`, `RequireClientId`, `RequireTenant`, `HasTenant`) enforce fine-grained permissions after authentication. When a guard denies access, the error message explains *why*, which roles or scopes were required vs. what the client has.

After authentication, everything you need is on `ctx.client`:

```python
@server.tool()
async def my_tool(ctx: RequestContext) -> str:
    ctx.client.client_id   # "agent-007"
    ctx.client.roles       # {"admin", "analyst"}
    ctx.client.scopes      # {"read", "write"} (from JWT "scope" claim)
    ctx.client.issuer      # "https://auth.example.com" (JWT "iss")
    ctx.client.audience    # "my-api" (JWT "aud")
    ctx.client.subject     # "agent-007" (JWT "sub")
    ctx.client.ip_address  # "192.168.1.42"
    ctx.client.user_agent  # "MCP-Client/1.0"
    ctx.client.extra       # {} (populated by on_authenticate hook)
    ctx.client.claims      # Full JWT payload dict
    return "ok"
```

## Authentication Providers

### JWTAuth

Validates HS256 JWT tokens from request metadata. Verified tokens are cached in an LRU to avoid repeated crypto operations on the hot path.

```python
from promptise.mcp.server import JWTAuth

jwt_auth = JWTAuth(
    secret="my-secret-key",               # Shared secret for HS256 verification
    audience="api://crm",                 # Required "aud" (a string or a list)
    issuer="https://auth.example.com",    # Required "iss"
    meta_key="authorization",             # Key in request metadata (default)
    cache_size=256,                       # Max cached tokens (0 to disable)
)
```

Every token must be signed with `secret`, carry an `exp` in the future, and
not have an `nbf` in the future. `audience` and `issuer` are optional; when
set, they are checked too:

- **`audience`**: the token's `aud` (a string or a list) must include one of
  the configured values. A token without `aud` is rejected. Set it whenever
  the secret is shared by more than one service, so a token minted for one
  of them is refused by the others.
- **`issuer`**: the token's `iss` must equal it exactly. A token without
  `iss` is rejected.

`create_token()` adds the (first) configured audience and the issuer when
the payload does not set them, so test tokens verify against the same
provider.

Clients send tokens via the `Authorization: Bearer <token>` header. The provider strips the `Bearer ` prefix automatically. Only HS256 tokens are accepted (a token whose header names another algorithm is rejected), and a token without `exp` is rejected.

| Parameter | Default | Description |
|---|---|---|
| `secret` | required | Shared HS256 secret |
| `audience` | `None` | Accepted `aud` value or list of values |
| `issuer` | `None` | Required `iss` value |
| `meta_key` | `"authorization"` | Lower-case header name that carries the token |
| `cache_size` | `256` | Verified tokens kept in the LRU cache; `0` disables it |
| `revoked_jtis` | `None` | Token ids (`jti`) to reject; see [Revoking tokens](#revoking-tokens) |
| `revoked_subjects` | `None` | Subjects whose tokens are all rejected |
| `is_revoked` | `None` | `(claims) -> bool`, sync or async, asked on every request; `True` rejects the token |

**Token payload format:**

```json
{
  "sub": "agent-admin",
  "roles": ["admin", "finance"],
  "exp": 1717200000
}
```

The `sub` (or `client_id`) claim becomes `ctx.client_id`. The `roles` array is extracted by `AuthMiddleware` into `ctx.state["roles"]`.

**Utility methods:**

```python
# Create a token (for testing)
token = jwt_auth.create_token(
    {"sub": "test-agent", "roles": ["admin"]},
    expires_in=3600,  # 1 hour
)

# Verify a token without a request context
is_valid = jwt_auth.verify_token(token)
```

### APIKeyAuth

Pre-shared key authentication with optional role support. Maps API keys to client identifiers.

**Simple format**: key maps to a client ID string:

```python
from promptise.mcp.server import APIKeyAuth

api_auth = APIKeyAuth(
    keys={
        "sk-abc123": "frontend-app",
        "sk-xyz789": "backend-service",
    },
    header="x-api-key",  # Header name (default)
)
```

**Rich format**: key maps to a config dict with roles for guard compatibility:

```python
api_auth = APIKeyAuth(
    keys={
        "sk-admin-abc": {"client_id": "admin-agent", "roles": ["admin", "write"]},
        "sk-read-xyz":  {"client_id": "viewer-agent", "roles": ["read"]},
    },
)
```

Rich keys automatically populate `ctx.state["roles"]`, so role-based guards (`HasRole`, `HasAllRoles`) work out of the box, with no JWT required. A rich entry may also carry `"tenant_id": "acme"`, which becomes `ctx.client.tenant_id` for [tenant guards](multi-tenancy.md).

Clients send their key via the `x-api-key` header (configurable via `header`). The matching client ID becomes `ctx.client_id`. Keys are compared in constant time.

The header name is matched case-insensitively, as HTTP header names are: `header="X-Custom-Key"` and `header="x-custom-key"` read the same header. The [transport gate](deployment.md#transport-level-auth-gate) reads the API key from the same header.

#### Revoking and adding keys while the server runs

Every change below applies to the next request, on the transport gate and in `AuthMiddleware`, without a restart.

With a `keys` dict, use `revoke_key()` and `add_key()`:

```python
import os

api_auth = APIKeyAuth(keys={os.environ["FRONTEND_KEY"]: "frontend-app"})

api_auth.revoke_key(os.environ["FRONTEND_KEY"])   # True if the key was registered
api_auth.add_key(new_key, {"client_id": "frontend-app", "roles": ["read"]})
```

To keep the keys somewhere else, pass a callable instead of the dict. Both forms can be sync or async:

```python
# keys=: returns the keys valid right now, called on every request
api_auth = APIKeyAuth(keys=lambda: key_registry.snapshot())

# lookup=: gets the presented key, returns its config, or None when the key
# is unknown or revoked
async def find_key(key: str) -> dict | None:
    row = await db.fetch_api_key(hash_key(key))
    if row is None or row.revoked:
        return None
    return {"client_id": row.client_id, "roles": row.roles, "tenant_id": row.tenant_id}

api_auth = APIKeyAuth(lookup=find_key)
```

| Parameter | Default | Description |
|---|---|---|
| `keys` | | A dict `{api_key: client_id_or_config}`, or a callable returning one |
| `header` | `"x-api-key"` | Header that carries the key |
| `lookup` | `None` | `(api_key) -> config \| None`, used instead of `keys`. It compares keys itself: store hashes and compare in constant time |

Pass exactly one of `keys` and `lookup`. If the callable raises, the request is rejected with `Could not check the API key` and a warning is logged. `revoke_key()` and `add_key()` only work with a `keys` dict and raise `TypeError` otherwise. `verify_token(key)` is sync, so it cannot run an async callable and rejects the key; `averify_token(key)` runs it, and the transport gate uses `averify_token`.

### AsymmetricJWTAuth

For production deployments using RS256 or ES256 (asymmetric) JWT tokens: common with Auth0, Keycloak, and other identity providers:

```python
from promptise.mcp.server import AsymmetricJWTAuth, MCPServer

# RS256 with a PEM public key
auth = AsymmetricJWTAuth(
    public_key="-----BEGIN PUBLIC KEY-----\nMIIBI...\n-----END PUBLIC KEY-----",
    algorithm="RS256",  # or "ES256" for ECDSA
)

server = MCPServer(name="secure-api", auth=auth)
```

Load the key from a file:

```python
auth = AsymmetricJWTAuth(
    public_key=open("/path/to/public.pem").read(),
    algorithm="RS256",
)
```

`AsymmetricJWTAuth(public_key, *, algorithm="RS256", audience=None, issuer=None, meta_key="authorization", cache_size=256, revoked_jtis=None, revoked_subjects=None, is_revoked=None)` uses the same interface as `JWTAuth`: it works with `MCPServer(auth=...)`, guards, and `ctx.client_id`. `public_key` is a PEM string or the path to a PEM file; `algorithm` must be `"RS256"` or `"ES256"` (anything else raises `ValueError`). Set `audience` for IdP-issued tokens: without it, a token that carries an `aud` claim is rejected. Requires the `PyJWT` and `cryptography` packages (optional dependencies).

### JwksAuth

For tokens issued by an identity provider whose signing keys rotate and are published at a **JWKS** endpoint: Microsoft Entra, Okta, Auth0, Keycloak, any OIDC provider. This is the server-side counterpart to [Agent Identity](../../identity/overview.md): an agent presents an IdP-issued identity credential, and `JwksAuth` verifies it against the IdP's public keys (fetched on demand and cached, so key rotation needs no reconfiguration):

```python
from promptise.mcp.server import JwksAuth, MCPServer

auth = JwksAuth(
    jwks_url="https://login.microsoftonline.com/<tenant>/discovery/v2.0/keys",
    issuer="https://login.microsoftonline.com/<tenant>/v2.0",
    audience="api://my-mcp-server",   # the resource agents target
)
server = MCPServer(name="secure-api", auth=auth)
```

The validated token's `sub` and claims are surfaced on `ctx.client` (subject, issuer, audience, claims), so guards (`RequireClientId`, `HasRole`) and audit logs can see **which agent** called. Requires the `PyJWT` and `cryptography` packages.

| Parameter | Default | Description |
|---|---|---|
| `jwks_url` | required | The IdP's JWKS endpoint |
| `audience` | required | Expected `aud`; an empty value raises `ValueError` |
| `issuer` | `None` | Expected `iss` (recommended) |
| `algorithms` | `("RS256", "ES256")` | Accepted signing algorithms (asymmetric only) |
| `meta_key` | `"authorization"` | Header carrying the bearer token |
| `leeway` | `60.0` | Seconds of clock skew allowed on `exp`, `nbf` and `iat` |
| `revoked_jtis`, `revoked_subjects`, `is_revoked` | `None` | Deny list, as for `JWTAuth`; see [Revoking tokens](#revoking-tokens) |

Keys are cached for five minutes; a token signed with an unknown `kid` triggers an immediate re-fetch (at most once per key id per minute), so a rotated key works on first use.

!!! note "`audience` is required"
    `JwksAuth` verifies the `aud` claim on every token. This is what stops an agent from replaying a token it was legitimately issued for a *different* resource of the same IdP. Set `audience` to the resource this server represents.

You can let the JWKS endpoint be **discovered** from the issuer's OIDC metadata (`{issuer}/.well-known/openid-configuration`) instead of passing `jwks_url`:

```python
auth = JwksAuth.from_discovery(
    issuer="https://login.microsoftonline.com/<tenant>/v2.0",
    audience="api://my-mcp-server",
)
```

The discovery document is fetched once (lazily, on the first verified call) and its `issuer` is checked against the configured one before its `jwks_uri` is trusted. `from_discovery(*, issuer, audience, algorithms=("RS256", "ES256"), meta_key="authorization", request_timeout=5.0, leeway=60.0, revoked_jtis=None, revoked_subjects=None, is_revoked=None)`.

### Revoking tokens

A JWT is valid until its `exp`. To reject one sooner, `JWTAuth`, `AsymmetricJWTAuth` and `JwksAuth` keep an optional deny list, checked on every request after the signature and claims check, including tokens served from the verification cache:

```python
import os

auth = JWTAuth(secret=os.environ["JWT_SECRET"])

auth.revoke("2f6c1e0a9b7d4c3e")                 # one token, by its jti claim
auth.revoke("2f6c1e0a9b7d4c3e", until=exp)      # ... forgotten after the token's exp
auth.revoke(subject="agent-007")               # every token of this subject
auth.unrevoke(subject="agent-007")             # True if it was listed
```

A subject entry matches the token's `sub`, or its `client_id` when it has no `sub`. Entries passed with `until` (a Unix time, normally the token's `exp`) are dropped once that time has passed, since an expired token is refused anyway; entries without it stay until `unrevoke()`. Revoking a single token needs a `jti` claim in it: `create_token()` does not add one, so pass it in the payload (`create_token({"sub": "agent-7", "jti": secrets.token_hex(16)})`) or revoke by subject. Start with a list with `revoked_jtis=[...]` and `revoked_subjects=[...]`.

The deny list lives in the process. To share revocations between replicas, or keep them across restarts, pass `is_revoked`: it receives the verified claims on every request and returns `True` to reject the token. It can be sync or async:

```python
async def is_revoked(claims: dict) -> bool:
    return await redis.sismember("revoked-jtis", claims.get("jti", ""))

auth = JwksAuth(
    jwks_url="https://idp.example.com/.well-known/jwks.json",
    audience="api://my-mcp-server",
    is_revoked=is_revoked,
)
```

A revoked token is rejected with `Token has been revoked`. If `is_revoked` raises, the token is rejected (`Could not check whether the token was revoked`) and a warning is logged. `verify_token()` is sync, so with an async `is_revoked` it rejects every token; `averify_token()` runs the hook, and the [transport gate](deployment.md#transport-level-auth-gate) uses it.

### Custom auth provider

Implement the `AuthProvider` protocol for custom authentication (OAuth2 introspection, mTLS, etc.): verify the credential, return the client id, and store the verified claims in `ctx.state["jwt_payload"]`. `AuthMiddleware` builds `ctx.client` from those claims exactly as it does for a JWT: `roles`, `scope`, the tenant claim, and `iss` / `aud` / `sub` / `iat` / `exp`.

```python
from collections.abc import Awaitable, Callable

from promptise.mcp.server import AuthenticationError, RequestContext


class OAuth2Introspection:
    """Verify opaque tokens with your IdP's introspection endpoint (RFC 7662)."""

    def __init__(self, introspect: Callable[[str], Awaitable[dict]]):
        self._introspect = introspect  # e.g. a call to your IdP's /introspect

    async def authenticate(self, ctx: RequestContext) -> str:
        token = ctx.meta.get("authorization", "").removeprefix("Bearer ")
        if not token:
            raise AuthenticationError("Missing authentication token")
        claims = await self._introspect(token)
        if not claims.get("active"):
            raise AuthenticationError("Token is not active")
        ctx.state["jwt_payload"] = claims  # roles, scopes and tenant for ctx.client
        return claims["sub"]
```

Install it like any provider: `MCPServer(name="secure-api", auth=OAuth2Introspection(introspect))`. A tool declared with `roles=["admin"]` then passes for a token whose claims include `"roles": ["admin"]`. Without the `jwt_payload` claims the caller is authenticated but has no roles or scopes.

**Refusing a request.** Raise `AuthenticationError` with the reason. The call ends with an `AUTHENTICATION_ERROR` result carrying your message, and the tool never runs. Returning `None`, `True`, `False` or an empty string is refused the same way, with the message `Authentication failed` and a warning in the server log, so a provider that forgets to raise can't let a caller through.

**Refusing at the transport.** On HTTP or SSE, a server with `auth=` and no public definition, or with `require_auth=True`, runs the [transport gate](deployment.md#transport-level-auth-gate). It checks the credential on every HTTP request and answers a bad one with `401` before any MCP message is handled. The gate only has the credential (the bearer token, or the API key header), not a `RequestContext`, so it can't call `authenticate()`. It calls the provider's `async def averify_token(credential) -> bool` (or a sync `verify_token`) instead. The built-in providers have one. A custom provider without one still refuses every call in `AuthMiddleware`, but any client can open a session (it is shown only `public=True` definitions), and the server logs a warning at startup. Add `averify_token` to close that gap:

```python
import hashlib
import json
from pathlib import Path

from promptise.mcp.server import AuthenticationError, RequestContext


class RevocableKeyAuth:
    """API keys checked against a store that can revoke them while the server runs."""

    header = "x-api-key"  # the header the transport gate reads the key from

    def __init__(self, store: Path):
        self._store = store

    def _entry(self, key: str) -> dict | None:
        entry = json.loads(self._store.read_text()).get(hashlib.sha256(key.encode()).hexdigest())
        return None if entry is None or entry["revoked"] else entry

    async def averify_token(self, credential: str) -> bool:
        return self._entry(credential) is not None  # False: 401 at the transport

    async def authenticate(self, ctx: RequestContext) -> str:
        entry = self._entry(ctx.meta.get(self.header, ""))
        if entry is None:
            raise AuthenticationError("Invalid or revoked API key")
        return entry["client"]
```

For keys alone, `APIKeyAuth(lookup=...)` does all of this for you (see [APIKeyAuth](#apikeyauth)).

## AuthMiddleware

`AuthMiddleware` wraps an auth provider and runs it for every tool, resource and prompt that is not `public=True`. `MCPServer(auth=provider)` creates one for you. Build it yourself when you need its options, and pass it as `auth=`:

```python
from promptise.mcp.server import AuthMiddleware, MCPServer

server = MCPServer(name="secure-api", auth=AuthMiddleware(jwt_auth, tenant_claim="org_id"))
```

`AuthMiddleware(provider, *, on_authenticate=None, tenant_claim="tenant_id")`:

| Parameter | Default | Description |
|---|---|---|
| `provider` | required | Any `AuthProvider`: an object with `async def authenticate(ctx) -> str` (the client id; raise `AuthenticationError` to refuse). `averify_token(credential) -> bool` (or a sync `verify_token`) is optional; the [transport gate](deployment.md#transport-level-auth-gate) only runs for a provider that has one |
| `on_authenticate` | `None` | `OnAuthenticateHook`: sync or async `(client: ClientContext, ctx: RequestContext)`, called after a successful authentication |
| `tenant_claim` | `"tenant_id"` | JWT claim copied to `ctx.client.tenant_id` (string values only) |

When a call reaches a tool that is not public:

1. The middleware calls `provider.authenticate(ctx)`.
2. On success, `ctx.client_id` is set and `ctx.client` is populated with a full `ClientContext`: identity, roles, scopes, JWT claims (`iss`, `aud`, `sub`, `iat`, `exp`), client IP address, and user-agent.
3. On failure (the provider raised, or returned `None`, a bool or an empty string), an `AuthenticationError` is returned to the client and the tool does not run.

`public=True` tools pass through the middleware without authentication checks. Every other tool is authenticated, so `roles=[...]`, the built-in identity guards (`RequireAuth`, `HasRole`, `HasAllRoles`, `HasScope`, `HasAllScopes`, `RequireClientId`, `RequireTenant`, `HasTenant`) and custom guards can all read `ctx.client`. On a server without `auth=`, see [Servers without `auth=`](#servers-without-auth).

### Middleware that runs before authentication

On a server created with `auth=`, authentication runs before every other middleware. A middleware you add therefore only sees verified callers, and a call refused for a missing or bad credential never reaches it.

An audit log or a request log usually should record those refusals. Add it with `before_auth=True`:

```python
from promptise.mcp.server import AuditMiddleware

server.add_middleware(AuditMiddleware(log_path="audit.jsonl"), before_auth=True)
```

A refused call is then written with `error_code: "AUTHENTICATION_ERROR"`. Several `before_auth=True` middlewares keep the order you add them in.

A middleware placed there runs for callers nobody has verified yet, so use it only to observe. `CacheMiddleware` and `ApprovalGateMiddleware` are refused with a `ValueError`: a cache ahead of authentication could answer an unverified caller, and an approval gate there would let one queue requests. A rate limiter placed there cannot tell callers apart, so give it a `key_func=`. `before_auth=True` also raises on a server without `auth=`: there you order `AuthMiddleware` yourself.

### Identity is resolved per request

On the HTTP and SSE transports an MCP session spans many HTTP requests. The credential the provider verifies, and everything `ctx.client` reports (client id, tenant, roles, IP address, user-agent), come from the HTTP request that carries **this** `tools/call`, never from the request that opened the session:

- A call that presents a different valid credential than the one that opened the session runs as *that* credential's principal, with its own tenant and roles.
- A call with no credential is unauthenticated, even inside a session opened with a valid one: every tool that is not `public=True` answers `AuthenticationError`.
- On a server with `auth=` or `require_auth=True`, the transport goes one step further and binds the session to the credential that created it: a different credential on a known `mcp-session-id` is answered `404 Session not found`. See [Transport-level auth gate](deployment.md#transport-level-auth-gate).

`TestClient` behaves the same way: headers passed to one `call_tool` apply to that call only.

### Client enrichment hook

Use `on_authenticate` to load additional client metadata (org, tenant, plan tier) from your database after authentication:

```python
async def enrich_client(client: ClientContext, ctx: RequestContext):
    """Called after successful authentication."""
    org = await db.get_org_for_client(client.client_id)
    client.extra["org_id"] = org.id
    client.extra["plan"] = org.plan
    client.extra["rate_limit_tier"] = org.rate_limit_tier

server = MCPServer(name="secure-api", auth=AuthMiddleware(jwt_auth, on_authenticate=enrich_client))
```

The hook receives `(ClientContext, RequestContext)` and can be sync or async. Mutate `client.extra` to attach custom metadata that's available to all handlers and middleware for the rest of the request.

```python
@server.tool()
async def my_tool(ctx: RequestContext) -> str:
    org_id = ctx.client.extra["org_id"]
    plan = ctx.client.extra["plan"]
    return f"Handling request for org {org_id} on {plan} plan"
```

### ClientContext

After successful authentication, `ctx.client` is a `ClientContext` dataclass with typed fields:

| Field | Type | Source |
|---|---|---|
| `client_id` | `str` | JWT `sub` (else `client_id` claim) or API key mapping; `"anonymous"` before authentication |
| `tenant_id` | `str \| None` | JWT claim named by `tenant_claim`, or the API key's `tenant_id` |
| `roles` | `set[str]` | JWT `roles` claim + provider roles |
| `scopes` | `set[str]` | JWT `scope` claim (space-separated per RFC 8693) |
| `claims` | `dict` | Full JWT payload (empty for API key auth) |
| `issuer` | `str \| None` | JWT `iss` claim |
| `audience` | `str \| list \| None` | JWT `aud` claim |
| `subject` | `str \| None` | JWT `sub` claim |
| `issued_at` | `float \| None` | JWT `iat` claim (Unix timestamp) |
| `expires_at` | `float \| None` | JWT `exp` claim (Unix timestamp) |
| `ip_address` | `str \| None` | Client IP from transport layer |
| `user_agent` | `str \| None` | `User-Agent` header |
| `extra` | `dict` | Custom metadata from `on_authenticate` hook |

Helper methods: `has_role()`, `has_any_role()`, `has_all_roles()`, `has_scope()`, `has_any_scope()`.

### Force auth on all tools

`MCPServer(auth=provider)` already requires a caller everywhere except `public=True` definitions. Add `require_auth=True` to allow no exceptions: registering a `public=True` definition then raises `ValueError`, and the HTTP transport always refuses a request without a valid credential.

```python
server = MCPServer(name="locked-down", auth=jwt_auth, require_auth=True)
```

## Guards

Guards check fine-grained permissions after authentication. They run **after** middleware (so `AuthMiddleware` has already populated `ctx.client_id` and `ctx.state["roles"]`).

### RequireAuth

Denies access if `ctx.client_id` is not set:

```python
from promptise.mcp.server import RequireAuth

@server.tool(guard=RequireAuth())
async def protected() -> str:
    return "authenticated"
```

### HasRole

Grants access if the client has **any** of the specified roles:

```python
from promptise.mcp.server import HasRole

@server.tool(guard=HasRole("admin", "manager"))
async def manage_team() -> str:
    return "team managed"
```

The `roles=["admin", "manager"]` shorthand on `@server.tool()` creates a `HasRole` guard automatically:

```python
# These two tools are protected the same way:
@server.tool(roles=["admin", "manager"])
async def manage_team_shorthand() -> str:
    return "team managed"

@server.tool(guard=HasRole("admin", "manager"))
async def manage_team_explicit() -> str:
    return "team managed"
```

### HasAllRoles

Grants access only if the client has **all** of the specified roles:

```python
from promptise.mcp.server import HasAllRoles

@server.tool(guard=HasAllRoles("admin", "finance"))
async def approve_budget() -> str:
    return "budget approved"
```

### RequireClientId

Grants access only to specific client identifiers:

```python
from promptise.mcp.server import RequireClientId

@server.tool(guard=RequireClientId("cron-service", "admin-agent"))
async def run_migration() -> str:
    return "migration complete"
```

### HasScope

Grants access if the client has **any** of the specified OAuth2 scopes (from the JWT `scope` claim):

```python
from promptise.mcp.server import HasScope

@server.tool(guard=HasScope("read", "admin"))
async def get_data() -> str:
    return "data"
```

!!! note "JWT only"
    Scopes are extracted from the JWT `scope` claim. When using `APIKeyAuth` without JWT, `ctx.client.scopes` will be empty and scope guards will always deny. Use role-based guards (`HasRole`) for API key auth.

### HasAllScopes

Grants access only if the client has **all** of the specified scopes:

```python
from promptise.mcp.server import HasAllScopes

@server.tool(guard=HasAllScopes("read", "write"))
async def update_data() -> str:
    return "updated"
```

### Combining guards

Guards combine with `&` (both), `|` (either) and `~` (not). Pass the expression as `guard=`:

```python
from promptise.mcp.server import HasRole, HasScope

@server.tool(guard=HasRole("admin") | HasScope("users:write"))
async def update_user(user_id: str, name: str) -> str: ...

@server.tool(guard=(HasRole("admin") | HasRole("clerk")) & ~HasRole("suspended"))
async def refund(order_id: str) -> str: ...
```

- Evaluation stops as soon as the result is known, so put the cheap guard first.
- `~guard` passes only when the guard returns exactly `False`. A tool with `~HasRole("suspended")` still needs an authenticated caller, so an anonymous request is refused.
- `guard=`, `guards=[...]` and `roles=[...]` on one tool all apply.
- `AllOf(a, b)`, `AnyOf(a, b)` and `Not(a)` are the same combinations as classes, for guards that do not have the operators.

### Descriptive guard errors

When a guard denies access, the error message explains *why*:

```
# HasRole denial:
"Requires any of roles [admin, manager], but client has [viewer]"

# HasAllRoles denial:
"Requires all roles [admin, analyst, ops], client has [admin], missing [analyst, ops]"

# HasScope denial:
"Requires any of scopes [read, write], but client has [(none)]"
```

This makes debugging auth issues straightforward: you see exactly which roles or scopes are required, which the client has, and what's missing.

### Custom guards

Write a class with `async def check(ctx) -> bool`, plus an optional `describe_denial(ctx) -> str` for the error message (the default names the guard class). Inherit from `GuardBase` to combine it with `&`, `|` and `~`. On a server without `auth=`, a custom guard does not imply authentication; set `auth=True` on the tool when the guard reads `ctx.client`:

```python
from promptise.mcp.server import GuardBase, RequestContext

class IPAllowlist(GuardBase):
    def __init__(self, allowed_ips: set[str]):
        self._allowed = allowed_ips

    async def check(self, ctx: RequestContext) -> bool:
        return ctx.client.ip_address in self._allowed

    def describe_denial(self, ctx: RequestContext) -> str:
        return (
            f"Client IP '{ctx.client.ip_address}' is not in the "
            f"allowlist [{', '.join(sorted(self._allowed))}]"
        )
```

## Request Tracing

Every request gets a unique `request_id`. If the client sends an `X-Request-ID` header, that value is used; otherwise one is generated automatically. The header is read from the HTTP request carrying each call, so every `tools/call` in a session carries its own id. This ID is available to all middleware, handlers, and audit logging:

```python
@server.tool()
async def my_tool(ctx: RequestContext) -> str:
    ctx.logger.info("Processing", extra={"request_id": ctx.request_id})
    return "done"
```

Propagate the `X-Request-ID` from your upstream services to enable end-to-end distributed tracing through your MCP tools.

## ToolResponse: response metadata

Handlers can return a `ToolResponse` to attach metadata for audit, observability, and middleware:

```python
from promptise.mcp.server import ToolResponse

@server.tool()
async def search(query: str, ctx: RequestContext) -> ToolResponse:
    results = await db.search(query)
    return ToolResponse(
        content=results,
        metadata={
            "source": "primary_db",
            "result_count": len(results),
            "cache": "miss",
        },
    )
```

The `content` is serialized normally (the agent sees the results). The `metadata` is stored on `ctx.state["response_metadata"]` for downstream use by audit middleware, webhook middleware, or custom logging. The agent never sees the metadata: it's for your infrastructure.

## Dependency Injection

Use `Depends()` to inject shared resources into tool handlers: database connections, HTTP clients, configuration, or any callable.

### Basic injection

```python
from promptise.mcp.server import Depends

async def get_db():
    db = await Database.connect()
    try:
        yield db       # Yielded value is injected
    finally:
        await db.close()  # Cleanup runs after the handler

@server.tool()
async def query(sql: str, db: Database = Depends(get_db)) -> list:
    """Run a SQL query."""
    return await db.execute(sql)
```

!!! warning "Dependencies run before authentication and guards"
    A call goes through argument validation, then dependency injection, then
    the middleware chain (where `AuthMiddleware` runs), then guards, then the
    handler. A dependency therefore cannot read the caller: inside it,
    `get_context().client` has no `tenant_id`, roles or scopes yet. A dependency
    that raises also hides the real outcome, so an anonymous caller sees the
    dependency's error instead of `AUTHENTICATION_ERROR`. Inject only resources
    that do not depend on the caller (connections, clients, settings), and read
    `ctx.client` inside the handler for anything tenant- or user-specific.

### Supported dependency types

| Type | Example | Lifecycle |
|---|---|---|
| Async generator | `async def dep(): yield val` | Cleanup after handler |
| Sync generator | `def dep(): yield val` | Cleanup after handler |
| Async callable | `async def dep(): return val` | Called once per request |
| Sync callable | `def dep(): return val` | Called once per request |
| Class | `Depends(MySettings)` | Constructor called per request |

### Request-scoped caching

By default, the same dependency is resolved once per request (cached by identity). Disable with `use_cache=False`:

```python
# Resolved once per request (default):
db: Database = Depends(get_db, use_cache=True)

# Resolved fresh each time (e.g., for unique IDs):
request_id: str = Depends(generate_id, use_cache=False)
```

### Injecting RequestContext

Handler parameters typed as `RequestContext` are injected automatically:

```python
from promptise.mcp.server import RequestContext

@server.tool()
async def whoami(ctx: RequestContext) -> dict:
    """Return the authenticated client's identity."""
    return {
        "client_id": ctx.client.client_id,
        "roles": sorted(ctx.client.roles),
        "scopes": sorted(ctx.client.scopes),
        "issuer": ctx.client.issuer,
        "ip": ctx.client.ip_address,
    }
```

## Token Endpoint (Dev/Testing)

For development and testing, enable a built-in `/auth/token` endpoint that issues JWT tokens:

```python
jwt_auth = JWTAuth(secret="dev-secret")
server = MCPServer(name="secure-api", auth=jwt_auth)

server.enable_token_endpoint(
    jwt_auth=jwt_auth,
    clients={
        "agent-admin":  {"secret": "admin-secret",  "roles": ["admin", "finance"]},
        "agent-viewer": {"secret": "viewer-secret", "roles": ["viewer"]},
    },
    path="/auth/token",           # HTTP path (default)
    default_expires_in=86400,     # Token lifetime in seconds (default: 24h)
)
```

Clients request tokens with a standard OAuth 2.0 `client_credentials` request (RFC 6749, form-encoded):

```bash
curl -X POST http://localhost:8080/auth/token \
  -d grant_type=client_credentials \
  -d client_id=agent-admin \
  -d client_secret=admin-secret
```

The client can authenticate with HTTP Basic instead (`curl -u agent-admin:admin-secret -d grant_type=client_credentials ...`). Any OAuth 2.0 client library works, and so does `MCPClient.fetch_token()`. A JSON body (`{"client_id": ..., "client_secret": ...}`, where `grant_type` defaults to `client_credentials`) is still accepted for older clients.

Response:

```json
{"access_token": "eyJhbGciOiJIUzI1NiIs...", "refresh_token": "prf_...", "token_type": "bearer", "expires_in": 86400}
```

Exchange the refresh token for a new pair with `grant_type=refresh_token&refresh_token=prf_...`; each refresh token works once and expires after 30 days. Refresh tokens are kept in memory, so a restart invalidates them. Errors use the OAuth 2.0 shape: `{"error": "invalid_client", "error_description": "..."}`.

`enable_token_endpoint(jwt_auth, clients, *, path="/auth/token", default_expires_in=86400)`. Each client entry needs `"secret"` and may set `"roles"` (list), `"expires_in"` (seconds, overrides the default) and `"claims"` (extra JWT claims, for example `{"tenant_id": "acme", "scope": "read write"}`). The issued token has `sub` = the client id and `roles`, plus the provider's audience and issuer. The endpoint is served on the HTTP and SSE transports and by `asgi_app()`. The settings are held in a `TokenEndpointConfig(jwt_auth, clients, *, path="/auth/token", default_expires_in=3600, refresh_token_ttl=2592000)`; `enable_token_endpoint()` builds it for you.

!!! warning "Not for production"
    The built-in token endpoint is a convenience for development. In production, use a proper Identity Provider (Auth0, Keycloak, Okta) and pass tokens to clients via `bearer_token`.

## Complete Auth Setup

A full example combining JWT auth, guards, dependency injection, and the token endpoint:

```python
from promptise.mcp.server import (
    MCPServer, MCPRouter, JWTAuth,
    LoggingMiddleware, TimeoutMiddleware, ConcurrencyLimiter,
    BackgroundTasks, Depends, RequestContext, get_context,
)

# Auth
jwt_auth = JWTAuth(secret="production-secret")
server = MCPServer(name="hr-api", version="1.0.0", auth=jwt_auth)
server.add_middleware(LoggingMiddleware())
server.add_middleware(TimeoutMiddleware(default_timeout=30.0))
server.add_middleware(ConcurrencyLimiter(max_concurrent=50))

# Dev token endpoint
server.enable_token_endpoint(
    jwt_auth=jwt_auth,
    clients={
        "agent-admin":  {"secret": "s3cret", "roles": ["admin"]},
        "agent-viewer": {"secret": "v1ewer", "roles": ["viewer"]},
    },
)

# Public tool (no auth)
@server.tool(public=True)
async def ping() -> str:
    """Health check."""
    return "pong"

# Read tools (admin or viewer)
@server.tool(roles=["admin", "viewer"])
async def list_items() -> list[str]:
    """List all items."""
    return ["item-1", "item-2"]

# Write tools (admin only, with background tasks)
@server.tool(roles=["admin"])
async def delete_item(
    item_id: str,
    bg: BackgroundTasks = Depends(BackgroundTasks),
) -> dict:
    """Delete an item (admin only)."""
    ctx = get_context()
    bg.add(log_audit, "DELETE", ctx.client_id, item_id)
    return {"deleted": item_id}

async def log_audit(action: str, client: str, target: str) -> None:
    print(f"AUDIT: {action} by {client} on {target}")

if __name__ == "__main__":
    server.run(transport="http", host="127.0.0.1", port=8080)
```

## Connecting from Promptise Agents

When a Promptise agent connects to your MCP server, identity flows automatically:

```python
# Agent side — CallerContext carries the JWT
from promptise.agent import CallerContext

caller = CallerContext(
    user_id="user-42",
    bearer_token=jwt_token,  # This gets sent to your server
)
result = await agent.ainvoke(input, caller=caller)
```

The agent's `MCPClient` sends the `bearer_token` as an `Authorization: Bearer <token>` header. Your server's `AuthMiddleware` validates it and populates `ctx.client`: the handler never sees the raw token.

```python
# Server side — handler receives validated identity
@server.tool(roles=["analyst"])
async def query_data(sql: str, ctx: RequestContext) -> str:
    # ctx.client.client_id = "user-42" (from JWT 'sub' claim)
    # ctx.client.roles = {"analyst"} (from JWT 'roles' claim)
    # The raw bearer_token is NOT accessible here — only parsed claims
    return await db.query(sql, user_id=ctx.client.client_id)
```

| Agent side (CallerContext) | Wire | Server side (ClientContext) |
|---|---|---|
| `bearer_token` | → `Authorization: Bearer` header → | JWT validated, claims extracted |
| `user_id` | *(not sent)* | Extracted from JWT `sub` claim |
| `roles` | *(not sent)* | Extracted from JWT `roles` claim |
| `scopes` | *(not sent)* | Extracted from JWT `scope` claim |

See [CallerContext: Agent to MCP Identity](../../guides/multi-user-identity.md) for the complete flow with examples.

## API Summary

| Symbol | Type | Description |
|---|---|---|
| `JWTAuth(secret, audience, issuer, meta_key, cache_size)` | Class | HS256 JWT authentication provider |
| `JWTAuth.create_token(payload, expires_in)` | Method | Create a signed JWT (testing utility) |
| `JWTAuth.verify_token(token)` / `averify_token(token)` | Method | Check token validity without context (the async form also runs an async `is_revoked`) |
| `JWTAuth.revoke(jti, subject, until)` / `unrevoke(jti, subject)` | Method | Add to or remove from the deny list (also on `AsymmetricJWTAuth` and `JwksAuth`) |
| `APIKeyAuth(keys, header, lookup)` | Class | Pre-shared API key authentication (simple or rich format, a dict or a callable store) |
| `APIKeyAuth.revoke_key(key)` / `add_key(key, config)` | Method | Change the keys of a running server (dict form) |
| `AsymmetricJWTAuth(public_key, algorithm, audience, issuer)` | Class | RS256/ES256 asymmetric JWT authentication |
| `JwksAuth(jwks_url, audience, issuer, algorithms, meta_key, leeway)` | Class | JWT authentication against an IdP's rotating JWKS keys |
| `JwksAuth.from_discovery(issuer, audience, ...)` | Class method | Discover the JWKS URL from OIDC metadata |
| `AuthProvider` | Protocol | `async authenticate(ctx) -> str` for custom providers (raise `AuthenticationError` to refuse); add `averify_token(credential) -> bool` for the transport gate |
| `AuthMiddleware(provider, on_authenticate, tenant_claim)` | Class | Middleware that enforces auth and populates `ClientContext`; `MCPServer(auth=provider)` installs it, or pass a configured one as `auth=` |
| `OnAuthenticateHook` | Type | `(ClientContext, RequestContext) -> None` (sync or async) |
| `ClientContext` | Dataclass | Structured client info: identity, roles, scopes, JWT claims, IP, user-agent |
| `ToolResponse(content, metadata)` | Dataclass | Response wrapper with metadata for audit/observability |
| `MCPServer(auth=provider)` | Parameter | Authenticate every tool, resource and prompt unless it is `public=True` |
| `server.add_middleware(mw, before_auth=True)` | Parameter | Run an observing middleware (audit, request log) ahead of authentication |
| `public=True` | Parameter | On a tool, resource or prompt: open to callers without credentials |
| `guard=` | Parameter | One guard or expression, on a tool, resource, prompt or `MCPRouter` |
| `a & b`, `a \| b`, `~a` | Operators | Combine guards; also `AllOf`, `AnyOf`, `Not` |
| `GuardBase` | Class | Base class that gives a custom guard the operators |
| `RequireAuth()` | Guard | Require any authenticated client |
| `HasRole(*roles)` | Guard | Require **any** of the given roles |
| `HasAllRoles(*roles)` | Guard | Require **all** of the given roles |
| `HasScope(*scopes)` | Guard | Require **any** of the given OAuth2 scopes (JWT only) |
| `HasAllScopes(*scopes)` | Guard | Require **all** of the given OAuth2 scopes (JWT only) |
| `RequireClientId(*ids)` | Guard | Require specific client identifiers |
| `RequireTenant()` / `HasTenant(*ids)` | Guard | Require a tenant / one of the given tenants ([Multi-Tenancy](multi-tenancy.md)) |
| `Guard` | Protocol | `async check(ctx) -> bool`, optional `describe_denial(ctx) -> str` |
| `Depends(dependency, use_cache)` | Function | Dependency injection marker |
| `server.enable_token_endpoint(...)` | Method | Enable built-in dev token endpoint |

!!! tip "Guard composition"
    Pass one guard or an expression as `guard=`, or several guards as a `guards` list. They are checked in order after the middleware chain; the first failure short-circuits and returns an `ACCESS_DENIED` error with the guard's `describe_denial()` text.

!!! warning "Secret management"
    Never hardcode JWT secrets in source code. Use environment variables or a secrets manager. The `ServerSettings` class supports loading secrets from env vars with a configurable prefix.

!!! tip "Token caching"
    `JWTAuth` caches verified tokens in a thread-safe LRU (default: 256 entries). This avoids repeated HMAC-SHA256 computation when the same token is reused across requests, which is the common case for agent sessions. The deny list and `is_revoked` are checked on cache hits too, so a revoked token is refused on its next request.

## What's Next

- [Caching & Performance](caching-performance.md): Cache tool results, rate limit agents, control concurrency
- [Observability & Monitoring](observability.md): Metrics, tracing, audit trails, structured logging
- [Resilience Patterns](resilience-patterns.md): Circuit breakers, health checks, background tasks
- [Deployment](deployment.md): HTTP transport, CORS, transport-level auth, Docker
- [Testing](testing.md): Test authenticated endpoints with `TestClient`
- [Client Guide](../client/index.md): Connect to your server with authentication

!!! tip "Learn the concept"

    - [MCP Authentication in Python: API Keys, JWT and OAuth](https://www.promptise.com/guides/view/mcp-server-authentication-jwt-oauth): API keys, JWTs and OAuth with JWKS, roles and scopes.
    - [MCP Security Best Practices: A Checklist for MCP Servers](https://www.promptise.com/guides/view/mcp-security-best-practices): A checklist for securing an MCP server.
