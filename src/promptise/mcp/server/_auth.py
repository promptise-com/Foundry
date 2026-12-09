"""Authentication providers for MCP server tools.

Provides pluggable auth that integrates as middleware.  After
authentication, the :class:`~._context.ClientContext` on the request
is fully populated with client identity, roles, scopes, standard JWT
claims, IP address, and user-agent.

Example::

    from promptise.mcp.server import MCPServer, JWTAuth

    auth = JWTAuth(secret="my-secret")
    server = MCPServer(name="secure-api", auth=auth)

    @server.tool()
    async def secret_data(ctx: RequestContext) -> str:
        print(ctx.client.client_id)   # "agent-007"
        print(ctx.client.roles)       # {"admin"}
        print(ctx.client.scopes)      # {"read", "write"}
        print(ctx.client.issuer)      # "https://auth.example.com"
        print(ctx.client.ip_address)  # "10.0.0.1"
        return "classified"
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import inspect
import json
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from typing import Any, Protocol, Union, runtime_checkable

from ._context import ClientContext, RequestContext, get_request_client_info
from ._errors import AuthenticationError

logger = logging.getLogger("promptise.server")

# Type alias for the on_authenticate enrichment hook.
OnAuthenticateHook = Callable[[ClientContext, RequestContext], Awaitable[None] | None]


@runtime_checkable
class AuthProvider(Protocol):
    """Protocol for authentication providers.

    A custom provider verifies the request's credential (``ctx.meta`` holds
    the request headers) and returns the client id.  To give the caller
    roles, scopes and a tenant, store the verified claims as a dict in
    ``ctx.state["jwt_payload"]``: ``AuthMiddleware`` builds ``ctx.client``
    from them as it does for a JWT (``roles``, ``scope``, the tenant claim,
    ``iss`` / ``aud`` / ``sub`` / ``iat`` / ``exp``).

    Refuse a request by raising :class:`AuthenticationError`; a return of
    ``None``, a bool or an empty string is refused too.  Either way the
    call ends with ``AUTHENTICATION_ERROR`` before the tool runs.  With
    ``MCPServer(auth=...)`` and no public definition (or with
    ``require_auth=True``) the HTTP auth gate also refuses a bad
    credential with ``401`` before any MCP request, but only for a provider
    that has ``async def averify_token(credential) -> bool`` (or a sync
    ``verify_token``), as the built-in providers do.
    """

    async def authenticate(self, ctx: RequestContext) -> str:
        """Authenticate the request.

        Returns:
            Client identifier string on success.

        Raises:
            AuthenticationError: On authentication failure.
        """
        ...


# =====================================================================
# Token revocation (JWT deny list)
# =====================================================================

#: ``(claims) -> bool`` (sync or async): ``True`` when the verified token
#: with these claims is revoked.  See ``JWTAuth(is_revoked=...)``.
RevocationCheck = Callable[[dict[str, Any]], Union[bool, Awaitable[bool]]]


def _close_unawaited(result: Any) -> None:
    """Close a coroutine a sync caller cannot await (no "never awaited" warning)."""
    close = getattr(result, "close", None)
    if callable(close):
        close()


def _token_subject(payload: Mapping[str, Any]) -> Any:
    """The identity a subject deny-list entry is matched against."""
    return payload.get("sub", payload.get("client_id"))


class _DenyList:
    """Revoked token ids (``jti``) and subjects, checked on every request.

    Entries can carry an ``until`` time (the token's ``exp``) after which
    they are dropped: an expired token is refused anyway, so the list only
    has to remember a ``jti`` for as long as its token is valid.
    """

    def __init__(
        self,
        jtis: Iterable[str] | None,
        subjects: Iterable[str] | None,
        hook: RevocationCheck | None,
        owner: str,
    ) -> None:
        if hook is not None and not callable(hook):
            raise TypeError(f"{owner} is_revoked must be callable, got {type(hook).__name__}")
        if isinstance(jtis, str) or isinstance(subjects, str):
            raise TypeError(f"{owner} revoked_jtis / revoked_subjects take a list, not a str")
        self._jtis: dict[str, float | None] = dict.fromkeys(jtis or (), None)
        self._subjects: dict[str, float | None] = dict.fromkeys(subjects or (), None)
        self._hook = hook
        self._lock = threading.Lock()

    def revoke(self, jti: str | None, subject: str | None, until: float | None) -> None:
        if jti is None and subject is None:
            raise ValueError("revoke() needs a jti, a subject, or both")
        now = time.time()
        with self._lock:
            for store in (self._jtis, self._subjects):
                for key in [k for k, t in store.items() if t is not None and t < now]:
                    del store[key]
            if jti is not None:
                self._jtis[jti] = until
            if subject is not None:
                self._subjects[subject] = until

    def unrevoke(self, jti: str | None, subject: str | None) -> bool:
        with self._lock:
            removed = False
            if jti is not None:
                removed = self._jtis.pop(jti, False) is not False or removed
            if subject is not None:
                removed = self._subjects.pop(subject, False) is not False or removed
            return removed

    @staticmethod
    def _listed_in(store: dict[str, float | None], key: Any, now: float) -> bool:
        if not isinstance(key, str) or key not in store:
            return False
        until = store.get(key)
        return until is None or until >= now

    def _listed(self, payload: Mapping[str, Any]) -> bool:
        now = time.time()
        return self._listed_in(self._jtis, payload.get("jti"), now) or self._listed_in(
            self._subjects, _token_subject(payload), now
        )

    @staticmethod
    def _revoked_error() -> AuthenticationError:
        return AuthenticationError(
            "Token has been revoked",
            suggestion="Request a new authentication token",
        )

    def _hook_result(self, payload: dict[str, Any]) -> Any:
        assert self._hook is not None
        try:
            return self._hook(payload)
        except Exception as exc:  # noqa: BLE001 - fail closed
            logger.warning(
                "Token revocation check raised %s; rejecting the token", type(exc).__name__
            )
            raise AuthenticationError("Could not check whether the token was revoked")

    async def check(self, payload: dict[str, Any]) -> None:
        """Raise ``AuthenticationError`` when the token is revoked."""
        if self._listed(payload):
            raise self._revoked_error()
        if self._hook is None:
            return
        result = self._hook_result(payload)
        if inspect.isawaitable(result):
            try:
                result = await result
            except Exception as exc:  # noqa: BLE001 - fail closed
                logger.warning(
                    "Token revocation check raised %s; rejecting the token", type(exc).__name__
                )
                raise AuthenticationError("Could not check whether the token was revoked")
        if result:
            raise self._revoked_error()

    def check_sync(self, payload: dict[str, Any]) -> None:
        """:meth:`check` for sync callers; an async hook fails closed here."""
        if self._listed(payload):
            raise self._revoked_error()
        if self._hook is None:
            return
        result = self._hook_result(payload)
        if inspect.isawaitable(result):
            _close_unawaited(result)
            logger.warning(
                "verify_token() cannot run an async is_revoked hook; rejecting the "
                "token (use averify_token())"
            )
            raise AuthenticationError("Could not check whether the token was revoked")
        if result:
            raise self._revoked_error()


class _RevocableJWT:
    """``revoke()`` / ``unrevoke()`` for the JWT providers."""

    _deny: _DenyList

    def revoke(
        self,
        jti: str | None = None,
        *,
        subject: str | None = None,
        until: float | None = None,
    ) -> None:
        """Reject tokens with this ``jti``, or every token of this subject.

        Takes effect on the next request, cached tokens included.

        Args:
            jti: The token id (``jti`` claim) to reject.
            subject: Reject every token whose ``sub`` (or ``client_id``, for
                a token without ``sub``) is this.
            until: Unix time after which the entry is dropped, normally the
                token's ``exp``: an expired token is refused anyway.  ``None``
                keeps it until :meth:`unrevoke`.
        """
        self._deny.revoke(jti, subject, until)

    def unrevoke(self, jti: str | None = None, *, subject: str | None = None) -> bool:
        """Remove a ``jti`` and/or subject from the deny list; ``True`` if one was listed."""
        return self._deny.unrevoke(jti, subject)


# =====================================================================
# Token verification cache
# =====================================================================


class _TokenCache:
    """LRU cache for verified JWT payloads with TTL expiry.

    Avoids re-computing HMAC-SHA256 + base64 decoding on every request
    when the same token is reused (which is the common case for agents).

    Thread-safe for use in multi-worker uvicorn deployments.

    Args:
        max_size: Maximum cached tokens.  Oldest entries evicted first.
    """

    def __init__(self, max_size: int = 256) -> None:
        self._store: OrderedDict[str, tuple[dict[str, Any], float]] = OrderedDict()
        self._max_size = max_size
        self._lock = threading.Lock()

    def get(self, token: str) -> dict[str, Any] | None:
        """Return cached payload if valid, else ``None``.

        The read path is lock-free for performance under high concurrency.
        Python's GIL guarantees ``dict.get()`` atomicity.  Best-effort
        LRU reordering and expiry eviction are wrapped in try/except to
        tolerate benign races with concurrent ``put()`` calls.
        """
        entry = self._store.get(token)
        if entry is None:
            return None
        payload, cached_at = entry
        # Honour JWT expiry — evict if token has since expired
        exp = payload.get("exp")
        if exp is not None and exp < time.time():
            try:
                del self._store[token]
            except KeyError:
                pass  # Concurrent eviction — benign
            return None
        # Best-effort LRU reordering (race with put is harmless)
        try:
            self._store.move_to_end(token)
        except KeyError:
            pass  # Concurrent eviction — benign
        return payload

    def put(self, token: str, payload: dict[str, Any]) -> None:
        """Cache a verified payload."""
        with self._lock:
            if token in self._store:
                self._store.move_to_end(token)
                self._store[token] = (payload, time.time())
                return
            if len(self._store) >= self._max_size:
                self._store.popitem(last=False)  # evict oldest
            self._store[token] = (payload, time.time())

    def invalidate(self, token: str) -> None:
        """Remove a specific token from the cache."""
        with self._lock:
            self._store.pop(token, None)

    def clear(self) -> None:
        """Remove all cached tokens."""
        with self._lock:
            self._store.clear()

    @property
    def size(self) -> int:
        return len(self._store)


def _normalise_audiences(audience: str | Sequence[str] | None, owner: str) -> tuple[str, ...]:
    """Validate the ``audience`` argument and return it as a tuple."""
    if audience is None:
        return ()
    audiences = (audience,) if isinstance(audience, str) else tuple(audience)
    if not audiences or not all(isinstance(a, str) and a for a in audiences):
        raise ValueError(f"{owner} audience must be a non-empty string or list of strings.")
    return audiences


def _check_audience_and_issuer(
    payload: dict[str, Any], audiences: tuple[str, ...], issuer: str | None
) -> None:
    """Enforce the expected ``aud`` (any match) and ``iss`` (exact) claims."""
    if audiences:
        aud = payload.get("aud")
        token_audiences = [aud] if isinstance(aud, str) else aud if isinstance(aud, list) else []
        if not any(isinstance(a, str) and a in audiences for a in token_audiences):
            raise AuthenticationError(
                "Token was not issued for this server (audience mismatch)",
                suggestion=f"Request a token whose 'aud' claim includes {audiences[0]!r}.",
            )
    if issuer is not None and payload.get("iss") != issuer:
        raise AuthenticationError(
            "Token was not issued by the expected issuer",
            suggestion=f"Request a token from {issuer!r}.",
        )


class JWTAuth(_RevocableJWT):
    """JWT-based authentication provider.

    Validates JWT tokens from the request metadata using HMAC-SHA256.
    Verified tokens are cached in an LRU to avoid repeated crypto
    operations on the hot path.

    Args:
        secret: Shared secret for HS256 signature verification.
        audience: Expected ``aud`` claim — a string, or a list of accepted
            values.  When set, a token is accepted only if its ``aud`` (a
            string or a list) contains one of them; a token without ``aud``
            is rejected.  Set it whenever the secret is shared by more than
            one service, so a token minted for one is refused by the others.
        issuer: Expected ``iss`` claim.  When set, a token from any other
            issuer, or without ``iss``, is rejected.
        meta_key: Key in ``ctx.meta`` where the token is expected.
        cache_size: Max number of verified tokens to cache (0 to disable).
        revoked_jtis: Token ids (``jti`` claims) to reject from the start.
            Add more at runtime with :meth:`revoke`.
        revoked_subjects: Subjects (``sub``, or ``client_id`` for a token
            without ``sub``) whose tokens are all rejected.
        is_revoked: Optional ``(claims) -> bool`` (sync or async) asked on
            every request after the signature and claims check: return
            ``True`` to reject the token.  Use it to read an external deny
            list (Redis, a database).  If it raises, the token is rejected.

    The deny list is checked on every request, including tokens served
    from the verification cache, so :meth:`revoke` takes effect on the next
    request.  To revoke single tokens, issue them with a ``jti`` claim
    (``create_token({"sub": ..., "jti": secrets.token_hex(16)})``); tokens
    without one can be revoked by subject.

    Example::

        auth = JWTAuth(
            secret=os.environ["JWT_SECRET"],
            audience="crm-mcp",
            issuer="https://auth.example.com",
        )
        auth.revoke(jti="2f6c...", until=token_exp)  # this token only
        auth.revoke(subject="agent-007")             # every token of agent-007
    """

    def __init__(
        self,
        secret: str,
        *,
        audience: str | Sequence[str] | None = None,
        issuer: str | None = None,
        meta_key: str = "authorization",
        cache_size: int = 256,
        revoked_jtis: Iterable[str] | None = None,
        revoked_subjects: Iterable[str] | None = None,
        is_revoked: RevocationCheck | None = None,
    ) -> None:
        self._secret = secret.encode()
        self._audiences = _normalise_audiences(audience, "JWTAuth")
        if issuer is not None and not issuer:
            raise ValueError("JWTAuth issuer must be a non-empty string.")
        self._issuer = issuer
        self._meta_key = meta_key
        self._cache = _TokenCache(max_size=cache_size) if cache_size > 0 else None
        self._deny = _DenyList(revoked_jtis, revoked_subjects, is_revoked, "JWTAuth")

    async def authenticate(self, ctx: RequestContext) -> str:
        token = ctx.meta.get(self._meta_key, "")
        if token.startswith("Bearer "):
            token = token[7:]
        if not token:
            raise AuthenticationError("Missing authentication token")

        # Fast path: return cached payload without crypto
        if self._cache is not None:
            cached_payload = self._cache.get(token)
            if cached_payload is not None:
                await self._deny.check(cached_payload)
                ctx.state["_jwt_payload"] = cached_payload
                return _subject(cached_payload)

        payload = self._verify_token(token)
        await self._deny.check(payload)

        # Cache the verified payload
        if self._cache is not None:
            self._cache.put(token, payload)

        # Store full payload for downstream use (e.g. role extraction)
        ctx.state["_jwt_payload"] = payload
        return _subject(payload)

    def _verify_token(self, token: str) -> dict[str, Any]:
        """Verify and decode a HS256 JWT token."""
        parts = token.split(".")
        if len(parts) != 3:
            raise AuthenticationError("Malformed JWT token")

        header_b64, payload_b64, signature_b64 = parts

        # Validate header algorithm — reject tokens that claim anything other
        # than HS256 to prevent algorithm confusion attacks.
        try:
            header_json = base64.urlsafe_b64decode(header_b64 + "==")
            header = json.loads(header_json)
        except Exception:
            raise AuthenticationError("Invalid JWT header")

        if not isinstance(header, dict) or header.get("alg") != "HS256":
            alg = header.get("alg") if isinstance(header, dict) else None
            raise AuthenticationError(
                f"Unsupported JWT algorithm: {alg!r}. Only HS256 is accepted."
            )

        # Verify signature
        signing_input = f"{header_b64}.{payload_b64}".encode()
        expected_sig = hmac.new(self._secret, signing_input, hashlib.sha256).digest()

        try:
            actual_sig = base64.urlsafe_b64decode(signature_b64 + "==")
        except Exception:
            raise AuthenticationError("Invalid JWT signature encoding")

        if not hmac.compare_digest(expected_sig, actual_sig):
            raise AuthenticationError("Invalid JWT signature")

        # Decode payload
        try:
            payload_json = base64.urlsafe_b64decode(payload_b64 + "==")
            payload = json.loads(payload_json)
        except Exception:
            raise AuthenticationError("Invalid JWT payload")
        if not isinstance(payload, dict):
            raise AuthenticationError("Invalid JWT payload")

        # Check expiry — require exp claim to prevent indefinite tokens
        now = time.time()
        if "exp" not in payload:
            raise AuthenticationError(
                "Token missing 'exp' (expiry) claim. Tokens without expiry are not accepted.",
                suggestion="Include an 'exp' claim when generating JWT tokens.",
            )
        exp = payload["exp"]
        if isinstance(exp, bool) or not isinstance(exp, (int, float)):
            raise AuthenticationError("Token 'exp' claim must be a number")
        if exp < now:
            raise AuthenticationError(
                "Token expired",
                suggestion="Request a new authentication token",
            )

        # Check not-before
        nbf = payload.get("nbf")
        if nbf is not None and (isinstance(nbf, bool) or not isinstance(nbf, (int, float))):
            raise AuthenticationError("Token 'nbf' claim must be a number")
        if nbf is not None and nbf > now:
            raise AuthenticationError("Token not yet valid")

        _check_audience_and_issuer(payload, self._audiences, self._issuer)
        return payload

    def verify_token(self, token: str) -> bool:
        """Check if a token is valid without requiring a request context.

        Useful for transport-level auth gating.  Checks the deny list; an
        async ``is_revoked`` hook cannot run here, so the token is rejected
        (use :meth:`averify_token`).
        """
        try:
            self._deny.check_sync(self._verify_token(token))
            return True
        except AuthenticationError:
            return False

    async def averify_token(self, token: str) -> bool:
        """:meth:`verify_token` that also runs an async ``is_revoked`` hook.

        The HTTP auth gate uses this.
        """
        try:
            await self._deny.check(self._verify_token(token))
            return True
        except AuthenticationError:
            return False

    def create_token(self, payload: dict[str, Any], *, expires_in: int = 3600) -> str:
        """Create a signed JWT token (utility for testing).

        When this provider has an ``audience`` or ``issuer`` and *payload*
        does not set ``aud`` / ``iss``, the token gets the (first) expected
        audience and the issuer, so it verifies against this provider.

        Args:
            payload: Claims to include in the token.
            expires_in: Token lifetime in seconds.
        """
        header = (
            base64.urlsafe_b64encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
            .rstrip(b"=")
            .decode()
        )

        defaults: dict[str, Any] = {}
        if self._audiences:
            defaults["aud"] = self._audiences[0]
        if self._issuer is not None:
            defaults["iss"] = self._issuer
        full_payload = {**defaults, **payload, "exp": int(time.time()) + expires_in}
        payload_b64 = (
            base64.urlsafe_b64encode(json.dumps(full_payload).encode()).rstrip(b"=").decode()
        )

        signing_input = f"{header}.{payload_b64}".encode()
        signature = hmac.new(self._secret, signing_input, hashlib.sha256).digest()
        sig_b64 = base64.urlsafe_b64encode(signature).rstrip(b"=").decode()

        return f"{header}.{payload_b64}.{sig_b64}"


class AsymmetricJWTAuth(_RevocableJWT):
    """JWT authentication using asymmetric algorithms (RS256, ES256).

    Validates JWT tokens signed with RSA or ECDSA keys.  Requires the
    ``PyJWT`` and ``cryptography`` packages (optional dependencies).

    Args:
        public_key: PEM-encoded public key string, or path to a PEM
            file.  Used for signature verification.
        algorithm: JWT algorithm (``"RS256"`` or ``"ES256"``).
        audience: Expected ``aud`` claim (a string or list of accepted
            values).  When unset, tokens that carry an ``aud`` claim are
            rejected (PyJWT's default), so set it for IdP-issued tokens.
        issuer: Expected ``iss`` claim.  When set, tokens from any other
            issuer are rejected.
        meta_key: Key in ``ctx.meta`` where the token is expected.
        cache_size: Max cached tokens (0 to disable).
        revoked_jtis: Token ids (``jti`` claims) to reject from the start.
            Add more at runtime with :meth:`revoke`.
        revoked_subjects: Subjects (``sub``, or ``client_id`` for a token
            without ``sub``) whose tokens are all rejected.
        is_revoked: Optional ``(claims) -> bool`` (sync or async) asked on
            every request after the signature and claims check: return
            ``True`` to reject the token.  Use it to read an external deny
            list (Redis, a database).  If it raises, the token is rejected.

    The deny list is checked on every request, cached tokens included
    (see :meth:`revoke`).

    Example::

        auth = AsymmetricJWTAuth(
            public_key=open("public.pem").read(),
            algorithm="RS256",
        )
        server.add_middleware(AuthMiddleware(auth))
    """

    def __init__(
        self,
        public_key: str,
        *,
        algorithm: str = "RS256",
        audience: str | Sequence[str] | None = None,
        issuer: str | None = None,
        meta_key: str = "authorization",
        cache_size: int = 256,
        revoked_jtis: Iterable[str] | None = None,
        revoked_subjects: Iterable[str] | None = None,
        is_revoked: RevocationCheck | None = None,
    ) -> None:
        if algorithm not in ("RS256", "ES256"):
            raise ValueError(f"Unsupported algorithm: {algorithm}. Use RS256 or ES256.")
        if issuer is not None and not issuer:
            raise ValueError("AsymmetricJWTAuth issuer must be a non-empty string.")

        self._algorithm = algorithm
        self._audiences = _normalise_audiences(audience, "AsymmetricJWTAuth")
        self._issuer = issuer
        self._meta_key = meta_key
        self._cache = _TokenCache(max_size=cache_size) if cache_size > 0 else None
        self._deny = _DenyList(revoked_jtis, revoked_subjects, is_revoked, "AsymmetricJWTAuth")

        # Load public key
        import pathlib

        key_str = public_key.strip()
        if not key_str.startswith("-----"):
            path = pathlib.Path(key_str)
            if path.exists():
                key_str = path.read_text().strip()

        self._public_key_pem = key_str

    async def authenticate(self, ctx: RequestContext) -> str:
        """Authenticate using an asymmetric JWT token."""
        token = ctx.meta.get(self._meta_key, "")
        if token.startswith("Bearer "):
            token = token[7:]
        if not token:
            raise AuthenticationError("Missing authentication token")

        if self._cache is not None:
            cached_payload = self._cache.get(token)
            if cached_payload is not None:
                await self._deny.check(cached_payload)
                ctx.state["_jwt_payload"] = cached_payload
                return _subject(cached_payload)

        payload = self._verify_token(token)
        await self._deny.check(payload)

        if self._cache is not None:
            self._cache.put(token, payload)

        ctx.state["_jwt_payload"] = payload
        return _subject(payload)

    def _verify_token(self, token: str) -> dict[str, Any]:
        """Verify and decode a JWT using PyJWT."""
        try:
            import jwt as pyjwt
        except ImportError:
            raise ImportError(
                "PyJWT and cryptography are required for asymmetric JWT. "
                "Install with: pip install PyJWT cryptography"
            )

        # PyJWT checks exp only when present; require it like JWTAuth does.
        kwargs: dict[str, Any] = {"algorithms": [self._algorithm], "options": {"require": ["exp"]}}
        if self._audiences:
            kwargs["audience"] = list(self._audiences)
        if self._issuer is not None:
            kwargs["issuer"] = self._issuer
        try:
            payload: dict[str, Any] = pyjwt.decode(token, self._public_key_pem, **kwargs)
            return payload
        except pyjwt.ExpiredSignatureError:
            raise AuthenticationError(
                "Token expired",
                suggestion="Request a new authentication token",
            )
        except pyjwt.InvalidTokenError as e:
            raise AuthenticationError(f"Invalid JWT: {e}")

    def verify_token(self, token: str) -> bool:
        """Check if a token is valid without requiring a request context.

        Checks the deny list; an async ``is_revoked`` hook cannot run here,
        so the token is rejected (use :meth:`averify_token`).
        """
        try:
            self._deny.check_sync(self._verify_token(token))
            return True
        except (AuthenticationError, ImportError):
            return False

    async def averify_token(self, token: str) -> bool:
        """:meth:`verify_token` that also runs an async ``is_revoked`` hook."""
        try:
            await self._deny.check(self._verify_token(token))
            return True
        except (AuthenticationError, ImportError):
            return False


class _JwksKeySet:
    """An IdP's signing keys, fetched from its JWKS endpoint and cached.

    The whole set is re-fetched once it is ``lifespan`` seconds old.  A
    token whose ``kid`` is not in the cached set is most likely signed with
    a key the IdP has just rotated in, so the set is re-fetched right away
    rather than refusing the token until the cache expires.  To keep a
    stream of made-up ``kid`` values from turning every request into a
    JWKS fetch, that re-fetch happens at most once per ``kid`` every
    ``unknown_kid_cooldown`` seconds, and at most once every
    ``min_refetch_interval`` seconds across all unknown ``kid`` values.
    """

    #: Unknown ``kid`` values remembered for the per-kid rate limit.
    _MAX_TRACKED_KIDS = 1024

    def __init__(
        self,
        url: str,
        *,
        timeout: float,
        lifespan: float = 300.0,
        unknown_kid_cooldown: float = 60.0,
        min_refetch_interval: float = 1.0,
    ) -> None:
        self.url = url
        self._timeout = timeout
        self._lifespan = lifespan
        self._unknown_kid_cooldown = unknown_kid_cooldown
        self._min_refetch_interval = min_refetch_interval
        self._keys: dict[str, Any] = {}
        self._fetched_at: float | None = None
        self._last_kid_refetch: float | None = None
        self._kid_refetched_at: OrderedDict[str, float] = OrderedDict()
        self._lock = threading.Lock()

    def get_signing_key_from_jwt(self, token: str) -> Any:
        """Return the cached key (a ``jwt.PyJWK``) matching the token's ``kid``."""
        import jwt as pyjwt

        kid = pyjwt.get_unverified_header(token).get("kid")
        if not isinstance(kid, str) or not kid:
            raise LookupError("the token has no 'kid' header")
        return self.get_signing_key(kid)

    def get_signing_key(self, kid: str) -> Any:
        """Return the key for *kid*, re-fetching the set if it is unknown."""
        with self._lock:
            now = time.monotonic()
            if self._fetched_at is None or now - self._fetched_at >= self._lifespan:
                self._refresh(now)
            key = self._keys.get(kid)
            if key is not None:
                return key
            last = self._kid_refetched_at.get(kid)
            if (last is None or now - last >= self._unknown_kid_cooldown) and (
                self._last_kid_refetch is None
                or now - self._last_kid_refetch >= self._min_refetch_interval
            ):
                self._last_kid_refetch = now
                self._kid_refetched_at[kid] = now
                self._kid_refetched_at.move_to_end(kid)
                while len(self._kid_refetched_at) > self._MAX_TRACKED_KIDS:
                    self._kid_refetched_at.popitem(last=False)
                logger.info("JWKS has no key %r; re-fetching %s", kid, self.url)
                self._fetch(now)
                key = self._keys.get(kid)
                if key is not None:
                    return key
            raise LookupError(f"no signing key with kid {kid!r} is published")

    def _refresh(self, now: float) -> None:
        """Re-fetch an expired set, keeping the old keys if the IdP is down."""
        try:
            self._fetch(now)
        except Exception as exc:
            if not self._keys:
                raise
            # Keep verifying with the keys we have and retry in a while,
            # rather than failing every caller while the IdP is unreachable.
            assert self._fetched_at is not None
            self._fetched_at = now - self._lifespan + min(30.0, self._lifespan)
            logger.warning(
                "Could not refresh the JWKS at %s (%s: %s); using the cached keys",
                self.url,
                type(exc).__name__,
                exc,
            )

    def _fetch(self, now: float) -> None:
        import httpx
        import jwt as pyjwt

        response = httpx.get(self.url, timeout=self._timeout)
        if response.status_code != 200:
            raise LookupError(f"the JWKS endpoint answered HTTP {response.status_code}")
        keys: dict[str, Any] = {}
        for key in pyjwt.PyJWKSet.from_dict(response.json()).keys:
            if key.public_key_use in ("sig", None) and key.key_id:
                keys[key.key_id] = key
        self._keys = keys
        self._fetched_at = now


class JwksAuth(_RevocableJWT):
    """JWT authentication against an identity provider's JWKS endpoint.

    Verifies tokens issued by an external identity provider — Microsoft
    Entra, an OIDC provider, an internal IdP — by fetching the provider's
    public keys from its JWKS URL and selecting the one matching the
    token's ``kid``. Keys are fetched on demand and cached, so issuer key
    rotation is handled without reconfiguration.

    This is the server-side counterpart to ``promptise.identity``: an
    agent presents an IdP-issued identity credential, this provider
    verifies it, and the validated ``sub`` / claims are surfaced on
    ``ctx.client`` so guards (``RequireClientId``, ``HasRole``) and
    audit logs can see *which agent* called.

    Requires the ``PyJWT`` and ``cryptography`` packages.

    Args:
        jwks_url: The IdP's JWKS endpoint (for Entra, e.g.
            ``https://login.microsoftonline.com/<tenant>/discovery/v2.0/keys``).
        audience: Expected ``aud`` claim — **required**. Set it to the
            resource the agents target (e.g. the App ID URI of this
            server). It is verified on every token, which is what prevents
            an agent from replaying a token it was issued for a *different*
            resource of the same IdP (token substitution).
        issuer: Expected ``iss`` claim. Strongly recommended: when set,
            tokens from any other issuer are rejected (defence in depth on
            top of the JWKS key set and audience check).
        algorithms: Accepted signing algorithms. Asymmetric only, so a
            token claiming ``HS256`` (algorithm-confusion) is rejected.
        meta_key: Key in ``ctx.meta`` holding the bearer token.
        leeway: Seconds of clock skew tolerated when checking ``exp``,
            ``nbf`` and ``iat``.
        revoked_jtis: Token ids (``jti`` claims) to reject from the start.
            Add more at runtime with :meth:`revoke`.
        revoked_subjects: Subjects (``sub``, or ``client_id`` for a token
            without ``sub``) whose tokens are all rejected.
        is_revoked: Optional ``(claims) -> bool`` (sync or async) asked on
            every request after the signature and claims check: return
            ``True`` to reject the token.  Use it to read an external deny
            list (Redis, a database).  If it raises, the token is rejected.

    Keys are cached for five minutes.  A token signed with a key that is
    not in the cache (the IdP rotated its keys) makes the server re-fetch
    the JWKS immediately, at most once per key id per minute, so a
    rotated key is accepted on its first use.

    Example::

        auth = JwksAuth(
            jwks_url="https://idp.example.com/.well-known/jwks.json",
            audience="api://my-mcp-server",
            issuer="https://idp.example.com",
        )
        server.add_middleware(AuthMiddleware(auth))

    Or let the JWKS endpoint be discovered from the issuer's OIDC
    ``.well-known/openid-configuration`` (see :meth:`from_discovery`)::

        auth = JwksAuth.from_discovery(
            issuer="https://login.microsoftonline.com/<tenant>/v2.0",
            audience="api://my-mcp-server",
        )
    """

    def __init__(
        self,
        *,
        jwks_url: str,
        audience: str,
        issuer: str | None = None,
        algorithms: tuple[str, ...] = ("RS256", "ES256"),
        meta_key: str = "authorization",
        leeway: float = 60.0,
        revoked_jtis: Iterable[str] | None = None,
        revoked_subjects: Iterable[str] | None = None,
        is_revoked: RevocationCheck | None = None,
    ) -> None:
        if not audience:
            raise ValueError(
                "JwksAuth requires a non-empty audience: the resource this "
                "server represents. Verifying only the signature would accept "
                "any token from this IdP, including ones minted for other "
                "resources (token substitution)."
            )
        self._jwks_url = jwks_url
        self._issuer = issuer
        self._audience = audience
        self._algorithms = list(algorithms)
        self._meta_key = meta_key
        # Tolerate small NTP clock differences between the IdP and this server
        # when checking exp/nbf/iat, so a token that is valid "now" is not
        # rejected because the two clocks differ by a few seconds.
        self._leeway = leeway
        self._jwk_client: Any = None
        # Discovery mode (set by from_discovery): jwks_url is resolved lazily
        # from the issuer's OIDC discovery document.
        self._discovery_issuer: str | None = None
        self._request_timeout: float = 5.0
        self._deny = _DenyList(revoked_jtis, revoked_subjects, is_revoked, "JwksAuth")

    @classmethod
    def from_discovery(
        cls,
        *,
        issuer: str,
        audience: str,
        algorithms: tuple[str, ...] = ("RS256", "ES256"),
        meta_key: str = "authorization",
        request_timeout: float = 5.0,
        leeway: float = 60.0,
        revoked_jtis: Iterable[str] | None = None,
        revoked_subjects: Iterable[str] | None = None,
        is_revoked: RevocationCheck | None = None,
    ) -> JwksAuth:
        """Build a :class:`JwksAuth` that discovers its JWKS from the issuer.

        Resolves the JWKS endpoint from the IdP's OIDC discovery document at
        ``{issuer}/.well-known/openid-configuration`` instead of taking a
        ``jwks_url`` directly. The document is fetched once (lazily, on the
        first verification) and its ``issuer`` is checked against the
        configured ``issuer`` to prevent a spoofed discovery host. Tokens are
        then verified with their ``iss`` pinned to ``issuer`` (and ``aud`` to
        ``audience``, which is required).

        Args:
            issuer: The OIDC issuer URL (its ``.well-known`` is read).
            audience: Expected ``aud`` claim — required.
            algorithms: Accepted signing algorithms.
            meta_key: Key in ``ctx.meta`` holding the bearer token.
            request_timeout: Seconds to wait for the discovery and JWKS
                fetches.
            leeway: Seconds of clock skew tolerated when checking ``exp``,
                ``nbf`` and ``iat`` (as for the constructor).
            revoked_jtis: As for the constructor.
            revoked_subjects: As for the constructor.
            is_revoked: As for the constructor.
        """
        if not issuer:
            raise ValueError("JwksAuth.from_discovery requires a non-empty issuer.")
        auth = cls(
            jwks_url="",  # resolved lazily from discovery
            audience=audience,
            issuer=issuer,
            algorithms=algorithms,
            meta_key=meta_key,
            leeway=leeway,
            revoked_jtis=revoked_jtis,
            revoked_subjects=revoked_subjects,
            is_revoked=is_revoked,
        )
        auth._discovery_issuer = issuer
        auth._request_timeout = request_timeout
        return auth

    def _discover_jwks_url(self) -> str:
        """Fetch and validate the JWKS URL from the OIDC discovery document."""
        import httpx

        issuer = self._discovery_issuer or ""
        url = issuer.rstrip("/") + "/.well-known/openid-configuration"
        try:
            response = httpx.get(url, timeout=self._request_timeout)
        except httpx.HTTPError as exc:
            raise AuthenticationError(
                f"Could not fetch OIDC discovery document from {url} ({type(exc).__name__}: {exc})."
            )
        if response.status_code != 200:
            raise AuthenticationError(
                f"OIDC discovery at {url} returned HTTP {response.status_code}."
            )
        try:
            doc = response.json()
        except ValueError:
            raise AuthenticationError(f"OIDC discovery at {url} returned a non-JSON body.")
        if doc.get("issuer") != issuer:
            raise AuthenticationError(
                f"OIDC discovery issuer mismatch: document declares "
                f"{doc.get('issuer')!r} but {issuer!r} was configured. "
                f"Refusing to trust a discovery host that claims a different "
                f"issuer."
            )
        jwks_uri = doc.get("jwks_uri")
        if not isinstance(jwks_uri, str) or not jwks_uri:
            raise AuthenticationError(f"OIDC discovery at {url} did not advertise a 'jwks_uri'.")
        return jwks_uri

    def _client(self) -> Any:
        if self._jwk_client is None:
            try:
                import jwt  # noqa: F401
            except ImportError:
                raise ImportError(
                    "PyJWT and cryptography are required for JWKS auth. "
                    "Install with: pip install PyJWT cryptography"
                )
            jwks_url = self._jwks_url
            if self._discovery_issuer is not None:
                jwks_url = self._discover_jwks_url()
                self._jwks_url = jwks_url  # cache for diagnostics
            self._jwk_client = _JwksKeySet(jwks_url, timeout=self._request_timeout)
        return self._jwk_client

    async def authenticate(self, ctx: RequestContext) -> str:
        """Authenticate by verifying a JWT against the IdP's JWKS."""
        token = ctx.meta.get(self._meta_key, "")
        if token.startswith("Bearer "):
            token = token[7:]
        if not token:
            raise AuthenticationError("Missing authentication token")

        payload = self._verify_token(token)
        await self._deny.check(payload)
        ctx.state["_jwt_payload"] = payload
        return _subject(payload)

    def _verify_token(self, token: str) -> dict[str, Any]:
        """Verify a JWT against the JWKS and return its claims."""
        try:
            import jwt as pyjwt
        except ImportError:
            raise ImportError(
                "PyJWT and cryptography are required for JWKS auth. "
                "Install with: pip install PyJWT cryptography"
            )

        # Resolve the JWKS client outside the key-lookup try so discovery /
        # import errors surface with their own clear message.
        client = self._client()
        try:
            signing_key = client.get_signing_key_from_jwt(token)
        except Exception as exc:  # noqa: BLE001 — JWKS fetch / kid mismatch
            raise AuthenticationError(
                f"Could not resolve a signing key from the JWKS at "
                f"{self._jwks_url} ({type(exc).__name__}: {exc}). Most common "
                f"cause: the token's 'kid' is not published there, or the JWKS "
                f"URL is wrong."
            )

        # Audience is required (enforced at construction); issuer is verified
        # when configured. Signature and exp are verified by PyJWT; exp is
        # required, since PyJWT only checks it when the claim is present.
        kwargs: dict[str, Any] = {
            "algorithms": self._algorithms,
            "audience": self._audience,
            "leeway": self._leeway,
            "options": {"require": ["exp"]},
        }
        if self._issuer is not None:
            kwargs["issuer"] = self._issuer

        try:
            payload: dict[str, Any] = pyjwt.decode(token, signing_key.key, **kwargs)
            return payload
        except pyjwt.ExpiredSignatureError:
            raise AuthenticationError(
                "Token expired",
                suggestion="Have the agent acquire a fresh identity credential",
            )
        except pyjwt.InvalidTokenError as exc:
            raise AuthenticationError(f"Invalid JWT: {exc}")

    def verify_token(self, token: str) -> bool:
        """Check if a token is valid without requiring a request context.

        Checks the deny list; an async ``is_revoked`` hook cannot run here,
        so the token is rejected (use :meth:`averify_token`).
        """
        try:
            self._deny.check_sync(self._verify_token(token))
            return True
        except (AuthenticationError, ImportError):
            return False

    async def averify_token(self, token: str) -> bool:
        """:meth:`verify_token` that also runs an async ``is_revoked`` hook."""
        try:
            await self._deny.check(self._verify_token(token))
            return True
        except (AuthenticationError, ImportError):
            return False


#: An API key's configuration: a client id, or a dict with ``client_id``,
#: ``roles`` and ``tenant_id``.
APIKeyConfig = Union[str, Mapping[str, Any]]

#: ``() -> {api_key: config}`` (sync or async): the keys valid right now.
APIKeySource = Callable[
    [], Union[Mapping[str, APIKeyConfig], Awaitable[Mapping[str, APIKeyConfig]]]
]

#: ``(api_key) -> config | None`` (sync or async): the presented key's
#: config, or ``None`` when it is unknown or revoked.
APIKeyLookup = Callable[[str], Union[APIKeyConfig, None, Awaitable[Union[APIKeyConfig, None]]]]


def _subject(payload: Mapping[str, Any]) -> str:
    """The caller a verified token names.

    Its ``sub``, else ``client_id``, ``azp`` or ``appid``.  A token with
    none of them gets an id derived from its own claims (without the
    per-token ones), never one shared id: callers that share an id share
    caches, rate limits and queued jobs.
    """
    for claim in ("sub", "client_id", "azp", "appid"):
        value = payload.get(claim)
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, int) and not isinstance(value, bool):
            return str(value)
    stable = {k: v for k, v in payload.items() if k not in ("iat", "exp", "nbf", "jti")}
    digest = hashlib.sha256(json.dumps(stable, sort_keys=True, default=str).encode("utf-8"))
    return "claims-" + digest.hexdigest()[:16]


def _normalise_key_config(value: Any) -> dict[str, Any] | None:
    """An API key's config in the rich form, or ``None`` when it is not one."""
    if isinstance(value, str):
        return {"client_id": value, "roles": [], "tenant_id": None}
    if isinstance(value, Mapping):
        tenant = value.get("tenant_id")
        return {
            # None: the key's own fingerprint is used (see APIKeyAuth.authenticate)
            "client_id": value.get("client_id") or None,
            "roles": list(value.get("roles", [])),
            "tenant_id": tenant if isinstance(tenant, str) and tenant.strip() else None,
        }
    return None


def _match_key(key: str, keys: Mapping[str, Any]) -> Any:
    """The config of *key* in *keys*, compared in constant time per key."""
    found = None
    for registered_key, registered_entry in keys.items():
        if isinstance(registered_key, str) and hmac.compare_digest(
            key.encode(), registered_key.encode()
        ):
            found = registered_entry
            break
    return found


class APIKeyAuth:
    """API key-based authentication provider.

    Supports two key formats:

    **Simple** — ``{api_key: client_id}``::

        APIKeyAuth(keys={"sk-abc": "agent-1", "sk-xyz": "agent-2"})

    **Rich** — ``{api_key: {"client_id": ..., "roles": [...]}}``::

        APIKeyAuth(keys={
            "sk-abc": {"client_id": "agent-1", "roles": ["admin", "write"]},
            "sk-xyz": {"client_id": "agent-2", "roles": ["read"]},
        })

    Rich keys populate ``ctx.state["roles"]`` so that role-based
    guards (``HasRole``, ``HasAllRoles``) work out of the box.

    Keys can change while the server runs, and a change applies to the
    next request:

    - with a dict, call :meth:`revoke_key` / :meth:`add_key`;
    - pass ``keys=`` a callable (sync or async) that returns the keys valid
      right now, e.g. read from a file or a cache;
    - pass ``lookup=`` a callable (sync or async) that receives the
      presented key and returns its config, or ``None`` for an unknown or
      revoked key, e.g. a database query.

    Args:
        keys: Mapping of ``{api_key: client_id_or_config}``, or a callable
            returning one.
        header: HTTP header name used to transmit the key, matched
            case-insensitively (HTTP header names are; ``"X-API-Key"``
            and ``"x-api-key"`` are the same).  The HTTP auth gate reads
            the same header.
        lookup: Callable ``(api_key) -> config | None`` used instead of
            ``keys``.  It compares keys itself, so store hashes and compare
            in constant time.  If it (or a ``keys`` callable) raises, the
            request is rejected.

    Raises:
        ValueError: Neither or both of ``keys`` and ``lookup`` are given, or
            ``header`` is empty.
    """

    def __init__(
        self,
        keys: Mapping[str, APIKeyConfig] | APIKeySource | None = None,
        *,
        header: str = "x-api-key",
        lookup: APIKeyLookup | None = None,
    ) -> None:
        if (keys is None) == (lookup is None):
            raise ValueError("APIKeyAuth needs keys=... or lookup=..., not both")
        if lookup is not None and not callable(lookup):
            raise TypeError(f"APIKeyAuth lookup must be callable, got {type(lookup).__name__}")
        self._lookup = lookup
        self._source: APIKeySource | None = None
        # Normalise to rich format internally.  Replaced, never mutated, by
        # add_key()/revoke_key(), so a request iterating it is not disturbed.
        self._keys: dict[str, dict[str, Any]] = {}
        if isinstance(keys, Mapping):
            for k, v in keys.items():
                entry = _normalise_key_config(v)
                if entry is None:
                    raise TypeError(
                        f"APIKeyAuth key config must be a str or a dict, got {type(v).__name__}"
                    )
                self._keys[k] = entry
        elif keys is not None:
            if not callable(keys):
                raise TypeError(
                    f"APIKeyAuth keys must be a dict or a callable, got {type(keys).__name__}"
                )
            self._source = keys
        self._keys_lock = threading.Lock()
        if not header or not header.strip():
            raise ValueError("APIKeyAuth header must be a non-empty header name")
        self._meta_key = header.strip().lower()

    @property
    def header(self) -> str:
        """The header the key is read from (lower-cased)."""
        return self._meta_key

    # -- Runtime key changes (dict form) ---------------------------------

    def _require_static(self, method: str) -> None:
        if self._source is not None or self._lookup is not None:
            raise TypeError(
                f"APIKeyAuth.{method}() only works with a keys dict; this provider reads "
                "its keys from a callable, so change them in that store"
            )

    def add_key(self, key: str, config: APIKeyConfig) -> None:
        """Accept *key* from the next request on (or replace its config).

        Args:
            key: The API key.
            config: Its client id, or a dict with ``client_id``, ``roles``
                and ``tenant_id``.
        """
        self._require_static("add_key")
        if not isinstance(key, str) or not key:
            raise ValueError("APIKeyAuth.add_key() needs a non-empty key")
        entry = _normalise_key_config(config)
        if entry is None:
            raise TypeError(
                f"APIKeyAuth key config must be a str or a dict, got {type(config).__name__}"
            )
        with self._keys_lock:
            self._keys = {**self._keys, key: entry}

    def revoke_key(self, key: str) -> bool:
        """Reject *key* from the next request on.

        Returns:
            ``True`` if the key was registered.
        """
        self._require_static("revoke_key")
        with self._keys_lock:
            if _match_key(key, self._keys) is None:
                return False
            self._keys = {k: v for k, v in self._keys.items() if k != key}
        logger.info("APIKeyAuth: revoked an API key")
        return True

    # -- Resolving a presented key ---------------------------------------

    def _store_failed(self, exc: BaseException) -> AuthenticationError:
        logger.warning("APIKeyAuth: the key store raised %s; rejecting the key", type(exc).__name__)
        return AuthenticationError("Could not check the API key")

    def _call_store(self, key: str) -> Any:
        """The raw result of the key store for *key* (may be awaitable)."""
        try:
            if self._lookup is not None:
                return self._lookup(key)
            assert self._source is not None
            return self._source()
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self._store_failed(exc)

    def _entry_from(self, key: str, result: Any) -> dict[str, Any] | None:
        if self._lookup is not None:
            return _normalise_key_config(result) if result else None
        if not isinstance(result, Mapping):
            logger.warning(
                "APIKeyAuth: the keys callable returned %s, not a mapping; rejecting the key",
                type(result).__name__,
            )
            raise AuthenticationError("Could not check the API key")
        return _normalise_key_config(_match_key(key, result))

    async def _resolve(self, key: str) -> dict[str, Any] | None:
        """The rich config of *key*, or ``None`` when it is not valid."""
        if self._source is None and self._lookup is None:
            return _match_key(key, self._keys)
        result = self._call_store(key)
        if inspect.isawaitable(result):
            try:
                result = await result
            except Exception as exc:  # noqa: BLE001 - fail closed
                raise self._store_failed(exc)
        return self._entry_from(key, result)

    def _resolve_sync(self, key: str) -> dict[str, Any] | None:
        """:meth:`_resolve` for sync callers; an async store fails closed."""
        if self._source is None and self._lookup is None:
            return _match_key(key, self._keys)
        result = self._call_store(key)
        if inspect.isawaitable(result):
            _close_unawaited(result)
            logger.warning(
                "APIKeyAuth.verify_token() cannot run an async key store; rejecting the "
                "key (use averify_token())"
            )
            return None
        return self._entry_from(key, result)

    async def authenticate(self, ctx: RequestContext) -> str:
        """Authenticate using an API key from request metadata.

        On success, sets ``ctx.state["roles"]`` if the key config
        includes roles.

        Returns:
            The ``client_id`` associated with the key.

        Raises:
            AuthenticationError: If the key is missing or invalid.
        """
        key = ctx.meta.get(self._meta_key, "")
        if not key:
            # Headers from HTTP arrive lower-cased; meta set by hand (a
            # TestClient, a custom transport) may use any case.
            key = next(
                (
                    v
                    for k, v in ctx.meta.items()
                    if isinstance(k, str) and k.lower() == self._meta_key
                ),
                "",
            )
        if not isinstance(key, str):
            key = ""
        if not key:
            raise AuthenticationError("Missing API key")
        # Timing-safe key comparison against every registered key
        # (hmac.compare_digest) to prevent timing attacks.
        entry = await self._resolve(key)
        if entry is None:
            raise AuthenticationError("Invalid API key")
        # Populate roles for guard compatibility
        if entry["roles"]:
            ctx.state["roles"] = set(entry["roles"])
        # Stash the key's tenant so AuthMiddleware can attach it to
        # ClientContext.tenant_id (there is no JWT claim to read from)
        if entry.get("tenant_id"):
            ctx.state["_api_key_tenant"] = entry["tenant_id"]
        if entry["client_id"] is None:
            # A key with no client_id is its own caller, never a shared one.
            return "key-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        return str(entry["client_id"])

    def verify_token(self, key: str) -> bool:
        """Check if an API key is valid without requiring a context.

        An async ``keys`` or ``lookup`` callable cannot run here, so the key
        is rejected (use :meth:`averify_token`).
        """
        try:
            return self._resolve_sync(key) is not None
        except AuthenticationError:
            return False

    async def averify_token(self, key: str) -> bool:
        """:meth:`verify_token` that also runs an async key store.

        The HTTP auth gate uses this.
        """
        try:
            return await self._resolve(key) is not None
        except AuthenticationError:
            return False


# =====================================================================
# Helper: build ClientContext from JWT payload
# =====================================================================


def _claim_roles(value: Any) -> set[str]:
    """Roles from a JWT ``roles`` claim: a list of strings or one space-separated string."""
    if isinstance(value, str):
        return set(value.split())
    if isinstance(value, (list, tuple, set)):
        return {r for r in value if isinstance(r, str)}
    return set()


def _build_client_context_from_jwt(
    payload: dict[str, Any],
    client_id: str,
    *,
    existing_roles: set[str] | None = None,
    meta: dict[str, Any] | None = None,
    tenant_claim: str = "tenant_id",
) -> ClientContext:
    """Build a :class:`ClientContext` from a verified JWT payload.

    Extracts standard claims (iss, aud, sub, iat, exp) and the
    ``scope`` claim (space-separated string per RFC 8693) into typed
    fields.

    Args:
        payload: Decoded JWT claims dict.
        client_id: Client identifier string (from ``sub`` or provider).
        existing_roles: Roles already extracted by the provider (e.g.
            from API key config).  Merged with JWT ``roles`` claim.
        meta: HTTP headers dict to extract user-agent from.
        tenant_claim: JWT claim carrying the tenant / organisation id.
            Only string claim values are accepted; anything else leaves
            ``tenant_id`` unset (tenant guards then fail closed).
    """
    # Roles: merge JWT "roles" claim with any provider-supplied roles
    jwt_roles = _claim_roles(payload.get("roles"))
    all_roles = (existing_roles or set()) | jwt_roles

    # Scopes: parse space-separated "scope" claim (RFC 8693 / OAuth 2.0)
    scope_claim = payload.get("scope", "")
    scopes: set[str] = set()
    if isinstance(scope_claim, str) and scope_claim.strip():
        scopes = set(scope_claim.split())
    elif isinstance(scope_claim, list):
        scopes = set(scope_claim)

    # IP and User-Agent from transport
    ip_address: str | None = None
    user_agent: str | None = None
    if meta:
        user_agent = meta.get("user-agent")
    client_info = get_request_client_info()
    if client_info:
        ip_address = client_info[0]

    # Tenant: configurable claim; only string values are trusted
    tenant_value = payload.get(tenant_claim)
    tenant_id = tenant_value if isinstance(tenant_value, str) and tenant_value.strip() else None

    return ClientContext(
        client_id=client_id,
        tenant_id=tenant_id,
        roles=all_roles,
        scopes=scopes,
        claims=payload,
        issuer=payload.get("iss"),
        audience=payload.get("aud"),
        subject=payload.get("sub"),
        issued_at=payload.get("iat"),
        expires_at=payload.get("exp"),
        ip_address=ip_address,
        user_agent=user_agent,
    )


def _build_client_context_from_api_key(
    client_id: str,
    roles: set[str],
    *,
    meta: dict[str, Any] | None = None,
    tenant_id: str | None = None,
) -> ClientContext:
    """Build a :class:`ClientContext` for API key auth (no JWT claims)."""
    ip_address: str | None = None
    user_agent: str | None = None
    if meta:
        user_agent = meta.get("user-agent")
    client_info = get_request_client_info()
    if client_info:
        ip_address = client_info[0]

    return ClientContext(
        client_id=client_id,
        tenant_id=tenant_id,
        roles=roles,
        ip_address=ip_address,
        user_agent=user_agent,
    )


# =====================================================================
# AuthMiddleware
# =====================================================================


def chain_with_router_auth(
    middlewares: Sequence[Any], router_middleware: Sequence[Any]
) -> list[Any]:
    """The middleware chain of one definition: the server's, then its router's.

    An ``AuthMiddleware`` that came with the definition (a mounted server's,
    or a router's own) is moved up: directly behind the server's own
    authentication, or else in front of the first cache.  A cache in the
    server's chain can then never answer before that authentication ran.
    """
    from ._cache import CacheMiddleware

    carried = [m for m in router_middleware if isinstance(m, AuthMiddleware)]
    if not carried:
        return [*middlewares, *router_middleware]
    rest = [m for m in router_middleware if not isinstance(m, AuthMiddleware)]
    chain = list(middlewares)
    auth_at = [i for i, m in enumerate(chain) if isinstance(m, AuthMiddleware)]
    cache_at = [i for i, m in enumerate(chain) if isinstance(m, CacheMiddleware)]
    if auth_at:
        index = auth_at[-1] + 1
    elif cache_at:
        index = cache_at[0]
    else:
        index = len(chain)
    return [*chain[:index], *carried, *chain[index:], *rest]


class AuthMiddleware:
    """Middleware that authenticates callers.

    Installed by ``MCPServer(auth=...)``, it authenticates every call
    except those to ``public=True`` definitions.  Added by hand with
    ``server.add_middleware(AuthMiddleware(provider))``, it authenticates
    calls to definitions that need a caller (``auth=True``, ``roles=`` or
    an identity guard).

    After successful authentication, populates ``ctx.client`` with a
    fully structured :class:`ClientContext` containing roles, scopes,
    standard JWT claims, client IP, and user-agent.

    Optionally accepts an ``on_authenticate`` hook for custom
    enrichment (e.g. loading org, tenant, or plan info from a database).

    Args:
        provider: An ``AuthProvider`` implementation.
        on_authenticate: Optional async or sync callable that receives
            ``(client_ctx, request_ctx)`` and can mutate ``client_ctx``
            (e.g. populate ``client_ctx.extra``).
        tenant_claim: JWT claim name carrying the client's tenant /
            organisation id (default ``"tenant_id"``).  The value lands
            on ``ClientContext.tenant_id``, where rate limiting, audit
            entries, and tenant guards read it.  For ``APIKeyAuth``, the
            tenant comes from the key's config dict instead.

    Example::

        async def enrich_client(client: ClientContext, ctx: RequestContext):
            org = await db.get_org_for_client(client.client_id)
            client.extra["org_id"] = org.id
            client.extra["plan"] = org.plan

        server.add_middleware(AuthMiddleware(auth, on_authenticate=enrich_client))
    """

    def __init__(
        self,
        provider: Any,
        *,
        on_authenticate: OnAuthenticateHook | None = None,
        tenant_claim: str = "tenant_id",
    ) -> None:
        self._provider = provider
        self._on_authenticate = on_authenticate
        self._tenant_claim = tenant_claim

    #: Set by ``MCPServer(auth=...)``: authenticate every request except one
    #: for a definition registered with ``public=True``.  A class attribute,
    #: so a subclass with its own ``__init__`` still has it.
    _protect_all: bool = False
    #: The server this middleware was installed on (one server only).
    _installed_on: Any = None

    async def __call__(self, ctx: RequestContext, call_next: Callable[..., Any]) -> Any:
        tool_def = ctx.state.get("tool_def")
        if self._protect_all:
            # Fail closed: a request with no definition, or one whose auth
            # flag was never set, is authenticated too.
            if tool_def is None or getattr(tool_def, "public", False) is not True or tool_def.auth:
                await self.authenticate(ctx)
            else:
                await self._identify_if_possible(ctx)
        elif tool_def and tool_def.auth:
            await self.authenticate(ctx)
        return await call_next(ctx)

    async def _identify_if_possible(self, ctx: RequestContext) -> None:
        """For a ``public=True`` definition: identify the caller when the
        request carries a credential that verifies, and serve it as an
        anonymous call otherwise.

        Access never depends on the outcome.  A verified caller gets their
        own rate-limit bucket, cache entry and audit identity; a request
        with no credential, or with one that does not verify, leaves the
        context exactly as an anonymous call has it.
        """
        before_state = dict(ctx.state)
        before_client, before_client_id = ctx.client, ctx.client_id
        try:
            await self.authenticate(ctx)
        except Exception:
            # Fail to anonymous, never to a half-identified caller: undo
            # everything the provider or the hook may have written.
            logger.debug("Public definition served without a verified caller", exc_info=True)
            ctx.state.clear()
            ctx.state.update(before_state)
            for key in ("roles", "_jwt_payload", "jwt_payload", "_api_key_tenant"):
                ctx.state.pop(key, None)
            ctx.client_id = before_client_id
            ctx.client = before_client

    async def authenticate(self, ctx: RequestContext) -> None:
        """Verify the request's credentials and populate ``ctx.client``.

        Runs the provider and the ``on_authenticate`` hook.  Used for every
        call that needs a verified caller, and for ``tools/list`` when the
        server hides tools the caller may not call.

        Raises:
            AuthenticationError: Missing or invalid credentials, or the
                provider returned no client id (``None``, a bool, ``""`` or
                any other empty value such as ``0`` or ``[]``).
        """
        # This provider alone decides who the caller is.  Drop what another
        # provider on the same request left behind (a mounted server's
        # parent), so its roles, claims and tenant never mix into this one.
        for key in ("roles", "_jwt_payload", "jwt_payload", "_api_key_tenant"):
            ctx.state.pop(key, None)
        client_id = await self._provider.authenticate(ctx)
        if (
            client_id is None
            or isinstance(client_id, bool)
            or not client_id
            or not str(client_id).strip()
        ):
            # Fail closed: a provider that refuses by returning None, False or
            # "" (instead of raising) let the call through unauthenticated.
            logger.warning(
                "Auth provider %s returned %r instead of a client id; request refused. "
                "Raise AuthenticationError to refuse a request.",
                type(self._provider).__name__,
                client_id,
            )
            raise AuthenticationError("Authentication failed")
        ctx.client_id = client_id

        # Build structured ClientContext.  Built-in providers store the
        # verified claims under "_jwt_payload"; a custom provider stores
        # them under the public key "jwt_payload" (see AuthProvider).
        jwt_payload = ctx.state.get("_jwt_payload") or ctx.state.get("jwt_payload") or {}
        existing_roles = ctx.state.get("roles", set())

        if jwt_payload:
            # JWT-based auth — extract standard claims + scopes
            client_ctx = _build_client_context_from_jwt(
                jwt_payload,
                client_id,
                existing_roles=existing_roles,
                meta=ctx.meta,
                tenant_claim=self._tenant_claim,
            )
        else:
            # API key auth — no JWT claims; tenant comes from key config
            client_ctx = _build_client_context_from_api_key(
                client_id,
                existing_roles,
                meta=ctx.meta,
                tenant_id=ctx.state.get("_api_key_tenant"),
            )

        # Merge roles back to ctx.state for backward compatibility
        # with guards that read from ctx.state["roles"]
        jwt_roles = _claim_roles(jwt_payload.get("roles"))
        ctx.state["roles"] = existing_roles | jwt_roles

        # Run enrichment hook if configured
        if self._on_authenticate is not None:
            result = self._on_authenticate(client_ctx, ctx)
            if asyncio.iscoroutine(result):
                await result

        # Attach to request context
        ctx.client = client_ctx

        logger.debug(
            "Authenticated client=%s roles=%s scopes=%s ip=%s",
            client_ctx.client_id,
            client_ctx.roles,
            client_ctx.scopes,
            client_ctx.ip_address,
        )
