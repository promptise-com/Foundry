"""Transport adapters: stdio, Streamable HTTP, SSE.

Each adapter creates the appropriate read/write streams and calls
``lowlevel_server.run()`` with them.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import inspect
import ipaddress
import json as _json
import logging
import secrets
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from mcp.server.lowlevel import Server as LowLevelServer
from mcp.server.transport_security import TransportSecuritySettings

from ._types import TransportType

if TYPE_CHECKING:
    from ._lifecycle import LifecycleManager

logger = logging.getLogger("promptise.server")


# =====================================================================
# Host / Origin validation (DNS rebinding protection)
# =====================================================================

LOOPBACK_ALLOWED_HOSTS: tuple[str, ...] = (
    "127.0.0.1",
    "127.0.0.1:*",
    "localhost",
    "localhost:*",
    "[::1]",
    "[::1]:*",
)
"""``Host`` header values a loopback-bound server accepts (any port)."""

LOOPBACK_ALLOWED_ORIGINS: tuple[str, ...] = (
    "http://127.0.0.1",
    "http://127.0.0.1:*",
    "http://localhost",
    "http://localhost:*",
    "http://[::1]",
    "http://[::1]:*",
    "https://127.0.0.1",
    "https://127.0.0.1:*",
    "https://localhost",
    "https://localhost:*",
    "https://[::1]",
    "https://[::1]:*",
)
"""``Origin`` header values a loopback-bound server accepts (any port)."""


def is_loopback_host(host: str) -> bool:
    """True when *host* is a loopback bind address (``127.0.0.0/8``, ``::1``, ``localhost``).

    Args:
        host: Bind host as passed to ``MCPServer.run`` (an IPv6 literal may
            be bracketed).
    """
    if host in ("localhost", "ip6-localhost"):
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def _host_pattern(host: str) -> str:
    """``Host`` header base for *host* (IPv6 literals are bracketed)."""
    bare = host.strip("[]")
    return f"[{bare}]" if ":" in bare else bare


def build_transport_security(
    host: str,
    *,
    allowed_hosts: list[str] | None = None,
    allowed_origins: list[str] | None = None,
) -> TransportSecuritySettings | None:
    """Decide the Host/Origin validation policy for an HTTP or SSE bind.

    A loopback bind is protected against DNS rebinding by default: a page in
    the operator's browser whose hostname was rebound to ``127.0.0.1`` sends
    the attacker's ``Host``/``Origin``, and both are refused (``421`` /
    ``403``) before any MCP message is processed.  The loopback names are
    accepted on any port (plus the bind address itself when it is another
    loopback address) — a request that names the bind address is by
    definition not rebound, so an explicit list *adds* the names a reverse
    proxy forwards (``Host: api.example.com``) without taking the loopback
    names away from local clients and health checks.

    A non-loopback bind is not restricted unless the operator names the
    hosts it serves: the framework cannot know the public hostname, and a
    wrong guess would refuse every request.  Pass ``allowed_hosts`` (and
    ``allowed_origins`` for browser clients on another origin) to enable the
    validation there, or terminate at a gateway that validates ``Host`` and
    ``Origin``.  On such a bind the lists are used exactly as given.

    Args:
        host: Bind host.
        allowed_hosts: ``Host`` values to accept, e.g. ``["api.example.com"]``
            or ``["api.example.com:*"]`` (any port).
        allowed_origins: ``Origin`` values to accept, e.g.
            ``["https://app.example.com"]``.  A request without an ``Origin``
            header (non-browser MCP clients) always passes this check.

    Returns:
        The settings to hand to the MCP SDK transports, or ``None`` when
        validation stays off (non-loopback bind without an explicit list).

    Raises:
        ValueError: ``allowed_origins`` without ``allowed_hosts`` on a
            non-loopback bind — the SDK validates ``Host`` whenever the
            protection is on, and an empty host list would refuse every
            request.
    """
    if allowed_hosts is not None and not allowed_hosts:
        raise ValueError("allowed_hosts must name at least one Host value or be None")
    if is_loopback_host(host):
        base = _host_pattern(host)
        hosts = list(LOOPBACK_ALLOWED_HOSTS)
        origins = list(LOOPBACK_ALLOWED_ORIGINS)
        for extra in (base, f"{base}:*", *(allowed_hosts or ())):
            if extra not in hosts:
                hosts.append(extra)
        own_origins = [
            f"{scheme}://{base}{suffix}" for scheme in ("http", "https") for suffix in ("", ":*")
        ]
        for extra in (*own_origins, *(allowed_origins or ())):
            if extra not in origins:
                origins.append(extra)
        return TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=hosts,
            allowed_origins=origins,
        )
    if allowed_hosts is None:
        if allowed_origins is not None:
            raise ValueError(
                "allowed_origins requires allowed_hosts on a non-loopback bind: Host validation "
                "cannot be skipped once the protection is on, and no Host value would be accepted."
            )
        return None
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=list(allowed_hosts),
        allowed_origins=list(allowed_origins or []),
    )


def _log_transport_security(security: TransportSecuritySettings | None, host: str) -> None:
    """Log the Host/Origin policy at startup.

    An unvalidated non-loopback bind is logged at ``WARNING`` so it shows
    under the default logging configuration; the policy that is on is
    logged at ``INFO``.
    """
    if security is None:
        logger.warning(
            "Host/Origin validation off for non-loopback bind %s: front the server with a "
            "gateway that validates Host and Origin, or pass allowed_hosts/allowed_origins",
            host,
        )
        return
    logger.info(
        "Host/Origin validation on: hosts=%s origins=%s",
        security.allowed_hosts,
        security.allowed_origins,
    )


# =====================================================================
# CORS configuration
# =====================================================================


MCP_CORS_ALLOW_HEADERS: tuple[str, ...] = (
    "Content-Type",
    "Authorization",
    "x-api-key",
    "mcp-session-id",
    "mcp-protocol-version",
    "last-event-id",
    "mcp-method",
    "mcp-name",
)
"""Request headers a browser MCP client sends: auth, plus the Streamable
HTTP session, protocol-version and stream-resumption headers, and the
``mcp-method`` / ``mcp-name`` headers a 2026-07-28 client adds to every
request."""

MCP_CORS_EXPOSE_HEADERS: tuple[str, ...] = ("mcp-session-id",)
"""Response headers a browser MCP client must read: the session id the
server assigns on ``initialize``."""


@dataclass(frozen=True)
class CORSConfig:
    """CORS configuration for HTTP and SSE transports.

    The defaults cover a browser MCP client: the preflight admits the MCP
    request headers (:data:`MCP_CORS_ALLOW_HEADERS`) and the session id is
    readable from the ``initialize`` response
    (:data:`MCP_CORS_EXPOSE_HEADERS`).  No origin is allowed until you name
    one.

    CORS only decides what a browser lets the page read.  The server's
    ``Origin`` validation is separate: pass the same origins to
    ``allowed_origins`` on ``run()``, or the server answers the browser's
    requests ``403``.

    Args:
        allow_origins: Allowed origin URLs. Use ``["*"]`` to allow all.
            Default: none.
        allow_methods: Allowed HTTP methods.
        allow_headers: Allowed request headers.  When you replace the
            default, keep ``mcp-session-id`` and ``mcp-protocol-version``
            or the browser refuses every request after ``initialize``, and
            ``mcp-method`` and ``mcp-name`` or it refuses every 2026-07-28
            request.
        expose_headers: Response headers the page may read.  Keep
            ``mcp-session-id``: without it a browser client cannot continue
            the session it opened.
        allow_credentials: Whether to allow credentials (cookies, auth).
            Cannot be combined with ``allow_origins=["*"]``: Starlette's
            CORS layer would then echo *every* origin back with
            ``Access-Control-Allow-Credentials: true``, letting any site
            make credentialed requests and read the answers.  Name the
            origins instead.
        max_age: Max seconds browsers may cache preflight responses.

    Raises:
        ValueError: ``"*"`` in ``allow_origins`` with
            ``allow_credentials=True``.

    Example::

        server.run(
            transport="http",
            port=8080,
            allowed_origins=["https://app.example.com"],
            cors=CORSConfig(allow_origins=["https://app.example.com"]),
        )
    """

    allow_origins: list[str] = field(default_factory=list)
    allow_methods: list[str] = field(default_factory=lambda: ["GET", "POST", "DELETE", "OPTIONS"])
    allow_headers: list[str] = field(default_factory=lambda: list(MCP_CORS_ALLOW_HEADERS))
    expose_headers: list[str] = field(default_factory=lambda: list(MCP_CORS_EXPOSE_HEADERS))
    allow_credentials: bool = False
    max_age: int = 600

    def __post_init__(self) -> None:
        if self.allow_credentials and "*" in self.allow_origins:
            raise ValueError(
                'CORSConfig: allow_origins=["*"] cannot be combined with '
                "allow_credentials=True: every origin would be echoed back with "
                "Access-Control-Allow-Credentials, so any website could make "
                "credentialed requests to the server. List the allowed origins explicitly."
            )


# =====================================================================
# Transport-level auth gate (ASGI middleware)
# =====================================================================


# Per-process key for credential fingerprints.  Sessions live in this
# process's memory, so the fingerprint only has to be stable here; keying it
# means a fingerprint that leaks (a log line, a debug dump) cannot be used to
# test guesses of a low-entropy API key offline.
_PRINCIPAL_KEY = secrets.token_bytes(32)

#: How many sessions callers without a valid credential may open within
#: :data:`ANONYMOUS_SESSION_WINDOW` seconds on a server that has a public
#: definition.  The MCP SDK keeps at most 10,000 sessions and drops an idle
#: one after 30 minutes, so this leaves room for clients with credentials.
ANONYMOUS_SESSION_LIMIT = 2000
ANONYMOUS_SESSION_WINDOW = 1800.0


def session_principal(scheme: str, credential: str) -> Any:
    """The transport-level principal a verified *credential* represents.

    Returned as the MCP SDK's ``AuthenticatedUser`` and stored on
    ``scope["user"]`` so the SDK's Streamable HTTP and SSE transports bind
    every session to the credential that opened it: a request that presents
    a different credential for an existing session is answered ``404`` as
    if the session did not exist, so a leaked ``mcp-session-id`` cannot be
    ridden by another caller.  The principal is a fingerprint of the
    credential bytes (never the credential itself) prefixed with its
    scheme, so a bearer token and an API key can never collide.  The
    fingerprint is an HMAC-SHA256 under a random per-process key, so it is
    stable for the life of the process (as long as the sessions it guards)
    but reveals nothing about the credential outside it.

    Args:
        scheme: ``"bearer"`` or ``"api-key"``.
        credential: The verified token or key.
    """
    from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
    from mcp.server.auth.provider import AccessToken

    fingerprint = hmac.new(_PRINCIPAL_KEY, credential.encode("utf-8"), hashlib.sha256).hexdigest()
    return AuthenticatedUser(
        AccessToken(token=credential, client_id=f"{scheme}:{fingerprint}", scopes=[])
    )


class AuthGateVerifier:
    """The transport auth gate's verifier, with the API key header to read.

    Callable like the plain ``(token) -> bool`` verifier it wraps (which
    may also be async, e.g. a provider's ``averify_token``); *api_key_header*
    is the header the gate reads an API key from (the configured
    ``APIKeyAuth(header=...)``, lower-cased).
    """

    def __init__(
        self,
        verify: Callable[[str], bool | Awaitable[bool]],
        api_key_header: str = "x-api-key",
        *,
        required: Callable[[], bool] | None = None,
    ) -> None:
        self._verify = verify
        self.api_key_header = api_key_header.lower()
        #: Asked on every request: ``True`` refuses a request without a valid
        #: credential with ``401``; ``False`` lets it through unbound (the
        #: server has a public definition), and each call is authenticated
        #: in the middleware chain instead.
        self.required = required

    def __call__(self, token: str) -> bool | Awaitable[bool]:
        return self._verify(token)


async def _verified(verify: Callable[[str], Any], credential: str) -> bool:
    """Run a sync or async verifier; anything but ``True`` (or an error) fails."""
    try:
        result = verify(credential)
        if inspect.isawaitable(result):
            result = await result
    except Exception as exc:  # noqa: BLE001 - fail closed
        logger.warning("Auth gate verifier raised %s; request rejected", type(exc).__name__)
        return False
    return bool(result)


class _AuthGateASGI:
    """ASGI middleware that rejects HTTP requests without valid auth.

    Wraps the Starlette application and checks the ``Authorization``
    or ``x-api-key`` header before forwarding to the MCP session manager.
    Applied on a server created with ``auth=`` that has no public
    definition, or with ``require_auth=True``.

    Supports two auth methods (checked in order):

    1. **Bearer token** (JWT): ``Authorization: Bearer <token>``
    2. **API key**: ``x-api-key: <key>``

    A request that passes is tagged with the principal of its credential
    (see :func:`session_principal`), which the MCP SDK transports compare
    against the principal that created the session the request addresses.

    Args:
        app: The inner ASGI application.
        verify_fn: Callable ``(token) → bool`` (sync or async), the
            primary verifier (typically ``JWTAuth.averify_token``).
        skip_paths: Set of paths that bypass authentication (e.g. the
            token endpoint, which *issues* tokens and so cannot require
            one).
        api_key_verify_fn: Optional callable ``(key) → bool`` for API
            key verification.  When not provided but an API key header is
            present, falls back to ``verify_fn``.
        api_key_header: Header to read an API key from (default
            ``x-api-key``, or the ``api_key_header`` of an
            :class:`AuthGateVerifier`).
    """

    def __init__(
        self,
        app: Any,
        verify_fn: Callable[[str], Any],
        skip_paths: set[str] | None = None,
        api_key_verify_fn: Callable[[str], Any] | None = None,
        api_key_header: str | None = None,
    ) -> None:
        self.app = app
        self._verify = verify_fn
        self._skip_paths = skip_paths or set()
        self._verify_api_key = api_key_verify_fn
        header = api_key_header or getattr(verify_fn, "api_key_header", None) or "x-api-key"
        self._api_key_header = header.lower()
        self._required = getattr(verify_fn, "required", None)
        # Sessions opened without a valid credential (possible only while the
        # server has a public definition) are counted over a sliding window, so
        # anonymous callers cannot use up the session table and lock out
        # clients that do present a credential.
        self._anonymous_opened: deque[float] = deque()

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        # Let lifespan events through unconditionally
        if scope["type"] == "lifespan":
            await self.app(scope, receive, send)
            return

        if scope["type"] in ("http", "websocket"):
            # Skip auth for whitelisted paths (e.g. token endpoint)
            path = scope.get("path", "")
            if path in self._skip_paths:
                await self.app(scope, receive, send)
                return

            headers = dict(scope.get("headers", []))
            # A server with a public definition accepts every request and
            # authenticates each call in the chain.  A valid credential still
            # binds the session it opens, so nobody else can ride it.
            optional = self._required is not None and not self._required()

            # Try Bearer token first (Authorization: Bearer <token>)
            auth_value = headers.get(b"authorization", b"").decode("latin-1")
            # The JWT providers also accept a bare token in Authorization, so
            # the gate reads it the same way (unless that header is the API
            # key header, handled below).
            bare = bool(auth_value) and " " not in auth_value.strip()
            if auth_value and (
                auth_value.startswith("Bearer ")
                or (bare and self._api_key_header != "authorization")
            ):
                token = auth_value[7:] if auth_value.startswith("Bearer ") else auth_value.strip()
                if await _verified(self._verify, token):
                    scope["user"] = session_principal("bearer", token)
                    await self.app(scope, receive, send)
                    return
                if optional:
                    await self._anonymous(scope, receive, send, headers)
                    return
                await _send_json(
                    send,
                    401,
                    {
                        "error": "Invalid authentication token",
                        "message": "The provided token could not be verified.",
                    },
                )
                return

            # Try API key (x-api-key, or the configured header). ASGI
            # header names are lower-case.
            api_key = headers.get(self._api_key_header.encode("latin-1"), b"").decode("latin-1")
            if api_key:
                verify_key = self._verify_api_key or self._verify
                if await _verified(verify_key, api_key):
                    scope["user"] = session_principal("api-key", api_key)
                    await self.app(scope, receive, send)
                    return
                if optional:
                    await self._anonymous(scope, receive, send, headers)
                    return
                await _send_json(
                    send,
                    401,
                    {
                        "error": "Invalid API key",
                        "message": "The provided API key could not be verified.",
                    },
                )
                return

            # No credentials at all
            if optional:
                await self._anonymous(scope, receive, send, headers)
                return
            await _send_json(
                send,
                401,
                {
                    "error": "Authentication required",
                    "message": "This server requires authentication. "
                    "Pass a Bearer token via the Authorization header "
                    f"or an API key via the {self._api_key_header} header.",
                },
            )
            return

        await self.app(scope, receive, send)

    async def _anonymous(
        self, scope: Any, receive: Any, send: Any, headers: dict[Any, Any]
    ) -> None:
        """Forward a request that carries no valid credential.

        A request that would open a new session is refused with ``503``
        once :data:`ANONYMOUS_SESSION_LIMIT` anonymous sessions were opened
        within :data:`ANONYMOUS_SESSION_WINDOW` seconds.
        """
        opens_session = scope["type"] == "http" and b"mcp-session-id" not in headers
        if not opens_session:
            await self.app(scope, receive, send)
            return
        now = time.monotonic()
        opened = self._anonymous_opened
        while opened and now - opened[0] > ANONYMOUS_SESSION_WINDOW:
            opened.popleft()
        if len(opened) >= ANONYMOUS_SESSION_LIMIT:
            await _send_json(
                send,
                503,
                {
                    "error": "Too many unauthenticated sessions",
                    "message": "Send a credential, or retry later.",
                },
            )
            return

        async def counting_send(message: Any) -> None:
            if message.get("type") == "http.response.start" and any(
                name.lower() == b"mcp-session-id" for name, _ in message.get("headers", [])
            ):
                opened.append(time.monotonic())
            await send(message)

        await self.app(scope, receive, counting_send)


async def _send_json(send: Any, status: int, body: dict[str, Any]) -> None:
    """Send a JSON HTTP response via raw ASGI."""
    payload = _json.dumps(body).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                [b"content-type", b"application/json"],
                [b"content-length", str(len(payload)).encode()],
            ],
        }
    )
    await send(
        {
            "type": "http.response.body",
            "body": payload,
        }
    )


# =====================================================================
# Stdio transport
# =====================================================================


def _rpc_message(item: Any) -> tuple[str | None, Any, Any]:
    """``(method, id, params)`` of a stdio message (either SDK's classes).

    A request has a method and an id, a notification only a method, a
    response or an error only an id; a parse error (an ``Exception``)
    has neither.
    """
    message = getattr(item, "message", None)
    root = getattr(message, "root", message)  # mcp 1.x wraps it in a RootModel
    return getattr(root, "method", None), getattr(root, "id", None), getattr(root, "params", None)


#: Requests that stay open until the client leaves (a 2026-07-28 listen
#: stream): nothing to wait for once stdin has closed.
_STREAM_METHODS = frozenset({"subscriptions/listen"})


class _StdinDrain:
    """Answers a stdio client's last requests after it closes stdin.

    Both SDKs cancel the requests still running when the session's read
    stream ends, so a client that writes a request and closes stdin at
    once (a shell pipe, a one-shot script) never got the answer.  The
    session reads from :meth:`forward_in` instead: after stdin's EOF it
    keeps the read side open until every request it passed on has been
    answered and handed to the stdout writer, for at most *timeout*
    seconds (``None``: no limit).  It stops waiting at once when the
    server waits on the client (an elicitation or sampling request),
    which can no longer answer.
    """

    def __init__(self, timeout: float | None) -> None:
        self._timeout = timeout
        self._pending: set[Any] = set()  # client requests not answered yet
        self._asking: set[Any] = set()  # server requests the client has not answered
        self._changed: Any = None  # anyio.Event set when either set changes

    def _notify(self) -> None:
        if self._changed is not None:
            self._changed.set()

    async def forward_in(self, source: Any, sink: Any) -> None:
        """Pass stdin's messages to the session; hold it open after EOF."""
        import anyio

        async with source, sink:
            try:
                async for item in source:
                    method, rpc_id, params = _rpc_message(item)
                    if method is not None and rpc_id is not None:
                        if method not in _STREAM_METHODS:
                            self._pending.add(rpc_id)
                    elif method == "notifications/cancelled" and isinstance(params, dict):
                        # A cancelled request gets no answer.
                        self._pending.discard(params.get("requestId"))
                    elif method is None and rpc_id is not None:
                        self._asking.discard(rpc_id)
                    await sink.send(item)
            except (anyio.BrokenResourceError, anyio.ClosedResourceError):
                return  # the session ended before stdin did
            await self._wait_for_answers()

    async def forward_out(self, source: Any, sink: Any) -> None:
        """Pass the session's messages to the stdout writer, noting answers."""
        async with source, sink:
            async for item in source:
                await sink.send(item)
                method, rpc_id, _ = _rpc_message(item)
                if rpc_id is None:
                    continue
                if method is None:
                    self._pending.discard(rpc_id)
                else:
                    self._asking.add(rpc_id)
                self._notify()

    async def _wait_for_answers(self) -> None:
        import anyio

        if not self._pending:
            return
        logger.debug("stdin closed; answering %d request(s) before exiting", len(self._pending))
        with anyio.move_on_after(self._timeout):
            while self._pending and not self._asking:
                self._changed = anyio.Event()
                await self._changed.wait()
        if self._pending:
            logger.warning(
                "stdin closed; exiting without answering %d request(s) %s",
                len(self._pending),
                "that wait on the client"
                if self._asking
                else f"still running after {self._timeout:g}s (shutdown_timeout)",
            )


async def run_stdio(
    server: LowLevelServer,
    init_options: Any,
    lifecycle: LifecycleManager,
    *,
    shutdown_timeout: float | None = None,
) -> None:
    """Run the server over stdio (stdin/stdout).

    This is the default transport for local MCP connections.  When the
    client closes stdin, requests still running are answered before the
    server exits, waiting at most *shutdown_timeout* seconds (see
    :class:`_StdinDrain`).
    """
    import anyio
    from mcp.server.stdio import stdio_server

    await lifecycle.startup()
    try:
        async with stdio_server() as (read_stream, write_stream):
            logger.info("MCP server running on stdio")
            drain = _StdinDrain(shutdown_timeout)
            to_session, session_in = anyio.create_memory_object_stream[Any](0)
            session_out, from_session = anyio.create_memory_object_stream[Any](0)
            reading = anyio.CancelScope()
            async with anyio.create_task_group() as tg:
                tg.start_soon(drain.forward_out, from_session, write_stream)
                tg.start_soon(_in_scope, reading, drain.forward_in, read_stream, to_session)
                try:
                    await server.run(
                        session_in,
                        session_out,
                        init_options,
                        raise_exceptions=False,
                    )
                finally:
                    # The session closes its write stream when it ends; make
                    # sure, so forward_out flushes what is left and returns.
                    await session_out.aclose()
                    reading.cancel()
    finally:
        await lifecycle.shutdown(timeout=shutdown_timeout)


async def _in_scope(scope: Any, func: Callable[..., Any], *args: Any) -> None:
    """Run ``func(*args)`` under *scope*, so the caller can cancel just this task."""
    with scope:
        await func(*args)


# =====================================================================
# Shared HTTP app assembly (Streamable HTTP and SSE)
# =====================================================================

HEALTH_PATH = "/health"
"""Liveness route: ``200`` while the process serves HTTP."""

READINESS_PATH = "/health/ready"
"""Readiness route: ``200`` when every required ``HealthCheck`` passes, else ``503``."""


def _health_routes(health: Any) -> list[Any]:
    """Plain HTTP probe routes for containers and Kubernetes.

    A probe cannot speak MCP (a bare ``GET /mcp`` is answered ``406``), so
    liveness and readiness are served as ordinary JSON routes.  They skip
    the transport auth gate (probes carry no credentials) and never include
    a failing check's exception text.

    Args:
        health: The server's :class:`~promptise.mcp.server.HealthCheck`,
            or ``None`` (always alive and ready).
    """
    from starlette.requests import Request
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    no_store = {"cache-control": "no-store"}

    async def liveness(_request: Request) -> JSONResponse:
        body = health.liveness_report() if health is not None else {"status": "alive"}
        return JSONResponse(body, headers=no_store)

    async def readiness(_request: Request) -> JSONResponse:
        if health is None:
            body: dict[str, Any] = {"status": "ready", "checks": {}}
        else:
            body = await health.readiness_report(include_errors=False)
        status = 200 if body["status"] == "ready" else 503
        return JSONResponse(body, status_code=status, headers=no_store)

    return [
        Route(HEALTH_PATH, liveness, methods=["GET"]),
        Route(READINESS_PATH, readiness, methods=["GET"]),
    ]


def _token_route(token_endpoint: Any) -> Any:
    """Route for the built-in token endpoint (dev/testing auth)."""
    from starlette.routing import Route

    from ._token_endpoint import handle_token_request

    class _TokenEndpointASGI:
        """ASGI wrapper for the token endpoint."""

        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            await handle_token_request(scope, receive, send, token_endpoint)

    logger.info("Token endpoint enabled at %s", token_endpoint.path)
    return Route(token_endpoint.path, endpoint=_TokenEndpointASGI(), methods=["POST"])


def _wrap_app(
    app: Any,
    *,
    cors: CORSConfig | None,
    auth_gate: Callable[[str], Any] | None,
    token_endpoint: Any,
) -> Any:
    """Apply the transport auth gate and CORS around the Starlette app.

    CORS is the outermost layer: a browser's preflight never carries
    credentials, so it must be answered before the auth gate, and a ``401``
    from the gate needs CORS headers for the page to read it.  The gate
    skips the token endpoint (it *issues* credentials) and the health
    routes (probes carry none).
    """
    if auth_gate is not None:
        skip_paths = {HEALTH_PATH, READINESS_PATH}
        if token_endpoint is not None:
            skip_paths.add(token_endpoint.path)
        app = _AuthGateASGI(app, auth_gate, skip_paths=skip_paths)
    if cors is not None:
        from starlette.middleware.cors import CORSMiddleware

        app = CORSMiddleware(
            app,
            allow_origins=cors.allow_origins,
            allow_methods=cors.allow_methods,
            allow_headers=cors.allow_headers,
            expose_headers=cors.expose_headers,
            allow_credentials=cors.allow_credentials,
            max_age=cors.max_age,
        )
    return app


async def _serve_uvicorn(app: Any, host: str, port: int, *, dashboard: bool, label: str) -> None:
    import uvicorn

    log_level = "critical" if dashboard else "info"
    config = uvicorn.Config(app, host=host, port=port, log_level=log_level)
    uv_server = uvicorn.Server(config)
    logger.info("MCP server running on http://%s:%d%s", host, port, label)
    await uv_server.serve()


# =====================================================================
# Streamable HTTP transport
# =====================================================================


def build_http_app(
    server: LowLevelServer,
    lifecycle: LifecycleManager,
    *,
    shutdown_timeout: float | None = None,
    auth_gate: Callable[[str], Any] | None = None,
    token_endpoint: Any = None,
    cors: CORSConfig | None = None,
    security_settings: TransportSecuritySettings | None = None,
    health: Any = None,
    stateless: bool = False,
) -> Any:
    """Build the Streamable HTTP ASGI application (``/mcp`` plus health routes).

    Uses the MCP SDK's ``StreamableHTTPSessionManager``, which handles
    session tracking, transport creation and ``connect()`` lifecycle.  The
    app's lifespan runs the server's startup/shutdown hooks and the session
    manager, so the ASGI server must run lifespan events.

    Args:
        auth_gate: Optional callable ``(token_or_key) → bool`` for
            transport-level authentication.  Rejects HTTP requests that
            lack a valid ``Authorization: Bearer <token>`` header or
            ``x-api-key`` header.  Bearer tokens are checked first; if
            absent, the ``x-api-key`` header is tried.
        security_settings: Host/Origin validation policy from
            :func:`build_transport_security`; ``None`` leaves it off.
        health: ``HealthCheck`` behind ``GET /health/ready``.
        stateless: Serve every request without a session (no
            ``mcp-session-id``), so any worker or replica can answer it.
    """
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from starlette.applications import Starlette
    from starlette.routing import Route

    session_manager = StreamableHTTPSessionManager(
        app=server,
        event_store=None,
        json_response=False,
        stateless=stateless,
        security_settings=security_settings,
    )

    # Starlette Route wraps functions/methods in request_response(),
    # but we need raw ASGI (scope, receive, send).  A callable class
    # instance passes Starlette's isfunction/ismethod check and is
    # treated as an ASGI app directly.
    class _AsgiEndpoint:
        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            # Bridge HTTP headers into a contextvar so that call_tool
            # can populate RequestContext.meta (the MCP SDK does not
            # pass transport-level headers to protocol-level handlers).
            from ._context import set_request_client_info, set_request_headers

            if scope["type"] in ("http", "websocket"):
                raw_headers = scope.get("headers", [])
                headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in raw_headers}
                set_request_headers(headers)
                # Bridge ASGI client info (IP, port)
                client = scope.get("client")
                if client:
                    set_request_client_info(tuple(client))

            await session_manager.handle_request(scope, receive, send)

    @contextlib.asynccontextmanager
    async def lifespan(_app: Any) -> AsyncIterator[None]:
        await lifecycle.startup()
        try:
            async with session_manager.run():
                yield
        finally:
            await lifecycle.shutdown(timeout=shutdown_timeout)

    routes = [
        Route("/mcp", endpoint=_AsgiEndpoint(), methods=["GET", "POST", "DELETE"]),
        *_health_routes(health),
    ]
    if token_endpoint is not None:
        routes.append(_token_route(token_endpoint))

    app = Starlette(routes=routes, lifespan=lifespan)
    return _wrap_app(app, cors=cors, auth_gate=auth_gate, token_endpoint=token_endpoint)


async def run_http(
    server: LowLevelServer,
    init_options: Any,
    lifecycle: LifecycleManager,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    shutdown_timeout: float | None = None,
    dashboard: bool = False,
    auth_gate: Callable[[str], Any] | None = None,
    token_endpoint: Any = None,
    cors: CORSConfig | None = None,
    security_settings: TransportSecuritySettings | None = None,
    health: Any = None,
) -> None:
    """Run the server over Streamable HTTP, served by uvicorn.

    See :func:`build_http_app` for the application and its arguments.

    Args:
        dashboard: When True, suppress uvicorn access logs (the live
            dashboard captures request data via middleware instead).
    """
    _log_transport_security(security_settings, host)
    app = build_http_app(
        server,
        lifecycle,
        shutdown_timeout=shutdown_timeout,
        auth_gate=auth_gate,
        token_endpoint=token_endpoint,
        cors=cors,
        security_settings=security_settings,
        health=health,
    )
    await _serve_uvicorn(app, host, port, dashboard=dashboard, label="/mcp")


# =====================================================================
# SSE transport (legacy)
# =====================================================================


def build_sse_app(
    server: LowLevelServer,
    init_options: Any,
    lifecycle: LifecycleManager,
    *,
    shutdown_timeout: float | None = None,
    auth_gate: Callable[[str], Any] | None = None,
    token_endpoint: Any = None,
    cors: CORSConfig | None = None,
    security_settings: TransportSecuritySettings | None = None,
    health: Any = None,
) -> Any:
    """Build the legacy SSE ASGI application (``/sse``, ``/messages/``, health routes).

    Uses the MCP SDK's ``SseServerTransport``.

    Args:
        security_settings: Host/Origin validation policy from
            :func:`build_transport_security`; ``None`` leaves it off.  It
            is enforced on the ``/sse`` stream and on every ``/messages/``
            POST.
        health: ``HealthCheck`` behind ``GET /health/ready``.
    """
    from mcp.server.sse import SseServerTransport
    from mcp.server.transport_security import TransportSecurityMiddleware
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.routing import Mount, Route

    sse = SseServerTransport("/messages/", security_settings=security_settings)
    stream_security = TransportSecurityMiddleware(security_settings)

    # Raw ASGI endpoint (a callable instance bypasses Starlette's
    # request_response wrapper): the SSE stream is the whole response, so
    # there is nothing to return once it ends.
    class _SseEndpoint:
        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            # Validate Host/Origin before opening the stream: ``connect_sse``
            # answers a failing request itself and then raises, which would
            # surface as a spurious application error after the response.
            refused = await stream_security.validate_request(Request(scope, receive), is_post=False)
            if refused is not None:
                await refused(scope, receive, send)
                return

            # Bridge HTTP headers and client info for SSE connection
            from ._context import set_request_client_info, set_request_headers

            raw_headers = scope.get("headers", [])
            headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in raw_headers}
            set_request_headers(headers)
            client = scope.get("client")
            if client:
                set_request_client_info(tuple(client))

            async with sse.connect_sse(scope, receive, send) as streams:
                await server.run(streams[0], streams[1], init_options, raise_exceptions=False)

    async def handle_messages(scope: Any, receive: Any, send: Any) -> None:
        # Bridge HTTP headers and client info for message POST requests
        from ._context import set_request_client_info, set_request_headers

        raw_headers = scope.get("headers", [])
        headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in raw_headers}
        set_request_headers(headers)
        client = scope.get("client")
        if client:
            set_request_client_info(tuple(client))

        await sse.handle_post_message(scope, receive, send)

    @contextlib.asynccontextmanager
    async def lifespan(_app: Any) -> AsyncIterator[None]:
        await lifecycle.startup()
        try:
            yield
        finally:
            await lifecycle.shutdown(timeout=shutdown_timeout)

    routes = [
        Route("/sse", endpoint=_SseEndpoint(), methods=["GET"]),
        Mount("/messages/", app=handle_messages),
        *_health_routes(health),
    ]
    if token_endpoint is not None:
        routes.append(_token_route(token_endpoint))

    app = Starlette(routes=routes, lifespan=lifespan)
    return _wrap_app(app, cors=cors, auth_gate=auth_gate, token_endpoint=token_endpoint)


async def run_sse(
    server: LowLevelServer,
    init_options: Any,
    lifecycle: LifecycleManager,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    shutdown_timeout: float | None = None,
    dashboard: bool = False,
    auth_gate: Callable[[str], Any] | None = None,
    token_endpoint: Any = None,
    cors: CORSConfig | None = None,
    security_settings: TransportSecuritySettings | None = None,
    health: Any = None,
) -> None:
    """Run the server over Server-Sent Events (legacy transport), served by uvicorn.

    See :func:`build_sse_app` for the application and its arguments.
    """
    _log_transport_security(security_settings, host)
    app = build_sse_app(
        server,
        init_options,
        lifecycle,
        shutdown_timeout=shutdown_timeout,
        auth_gate=auth_gate,
        token_endpoint=token_endpoint,
        cors=cors,
        security_settings=security_settings,
        health=health,
    )
    await _serve_uvicorn(app, host, port, dashboard=dashboard, label="/sse (SSE)")


# =====================================================================
# Dispatcher
# =====================================================================


async def run_transport(
    transport_type: TransportType,
    server: LowLevelServer,
    init_options: Any,
    lifecycle: LifecycleManager,
    **kwargs: Any,
) -> None:
    """Dispatch to the appropriate transport runner."""
    runners: dict[TransportType, Callable[..., Any]] = {
        TransportType.STDIO: run_stdio,
        TransportType.HTTP: run_http,
        TransportType.SSE: run_sse,
    }
    runner = runners.get(transport_type)
    if runner is None:
        raise ValueError(f"Unsupported transport: {transport_type}")

    if transport_type == TransportType.STDIO:
        # Stdio doesn't accept network/dashboard/auth kwargs
        stdio_kwargs = {k: v for k, v in kwargs.items() if k == "shutdown_timeout"}
        await runner(server, init_options, lifecycle, **stdio_kwargs)
    else:
        await runner(server, init_options, lifecycle, **kwargs)
