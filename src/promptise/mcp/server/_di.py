"""Dependency injection for MCP server handlers.

Provides FastAPI-style ``Depends()`` for injecting shared resources
(database connections, HTTP clients, config) into tool handlers.

Example::

    async def get_db():
        db = await Database.connect()
        try:
            yield db
        finally:
            await db.close()

    @server.tool()
    async def query(sql: str, db: Database = Depends(get_db)) -> list:
        return await db.execute(sql)
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import AsyncGenerator, Generator
from typing import Any

logger = logging.getLogger(__name__)

from ._decorators import _DependsMarker


def Depends(dependency: Any, *, use_cache: bool = True) -> Any:
    """Mark a parameter for dependency injection.

    Args:
        dependency: A callable (sync or async) or generator that provides
            the dependency value.
        use_cache: If ``True``, cache the resolved value per-request so
            the same dependency is only created once.

    Returns:
        A marker that the framework detects at call time.
    """
    return _DependsMarker(dependency, use_cache=use_cache)


class DependencyResolver:
    """Resolve ``Depends()`` markers in a handler's signature at call time.

    Supports:
    - Plain callables (sync/async)
    - Sync generators (``yield`` — cleanup after handler)
    - Async generators (``async yield`` — cleanup after handler)
    - Request-scoped caching (same dep resolved once per request)
    """

    def __init__(self) -> None:
        self._cache: dict[int, Any] = {}
        self._generators: list[Any] = []

    async def resolve(
        self,
        func: Any,
        arguments: dict[str, Any],
        *,
        framework_only: bool = False,
    ) -> dict[str, Any]:
        """Return *arguments* with ``Depends()`` markers resolved to values.

        With ``framework_only``, only Promptise's own request objects
        (``BackgroundTasks``, ``Elicitor``, ...) are resolved: they must be
        bound to the request before the middleware runs, and creating them
        does nothing on its own.  Everything else (a database session, an
        API client) is left for :func:`defer_dependencies`, so it runs only
        once authentication, rate limits and guards have let the call
        through.  A name already in *arguments* is not resolved again.
        """
        sig = inspect.signature(func)
        resolved = dict(arguments)

        for name, param in sig.parameters.items():
            if not isinstance(param.default, _DependsMarker) or name in arguments:
                continue
            marker = param.default
            if framework_only and not _is_framework_object(marker.dependency):
                continue
            value = await self._resolve_one(marker)
            resolved[name] = value

        return resolved

    async def cleanup(self) -> None:
        """Run cleanup for all generator-based dependencies (in reverse order)."""
        for gen in reversed(self._generators):
            try:
                if isinstance(gen, AsyncGenerator):
                    try:
                        await gen.__anext__()
                    except StopAsyncIteration:
                        pass  # the generator finished its teardown, as expected
                elif isinstance(gen, Generator):
                    try:
                        next(gen)
                    except StopIteration:
                        pass
            except Exception:
                logger.debug("Dependency cleanup error", exc_info=True)
        self._generators.clear()
        self._cache.clear()

    async def _resolve_one(self, marker: _DependsMarker) -> Any:
        """Resolve a single dependency."""
        cache_key = id(marker.dependency)
        if marker.use_cache and cache_key in self._cache:
            return self._cache[cache_key]

        dep = marker.dependency
        value: Any

        if inspect.isasyncgenfunction(dep):
            gen = dep()
            value = await gen.__anext__()
            self._generators.append(gen)
        elif inspect.isgeneratorfunction(dep):
            gen = dep()
            value = next(gen)
            self._generators.append(gen)
        elif asyncio.iscoroutinefunction(dep):
            value = await dep()
        elif callable(dep):
            value = dep()
        else:
            value = dep

        if marker.use_cache:
            self._cache[cache_key] = value
        return value


def _is_framework_object(dependency: Any) -> bool:
    """Whether *dependency* is one of Promptise's per-request objects."""
    from ._background import BackgroundTasks
    from ._cancellation import CancellationToken
    from ._elicitation import Elicitor
    from ._logging import ServerLogger
    from ._progress import ProgressReporter
    from ._sampling import Sampler
    from ._session_state import SessionState

    framework = (
        BackgroundTasks,
        CancellationToken,
        Elicitor,
        ServerLogger,
        ProgressReporter,
        Sampler,
        SessionState,
    )
    return isinstance(dependency, type) and issubclass(dependency, framework)


def defer_dependencies(resolver: DependencyResolver, handler: Any) -> Any:
    """*handler* resolving its remaining ``Depends()`` when it is finally called.

    The call reaches it only after the middleware chain and the guards, so a
    dependency provider never runs for a caller that is refused.
    """
    if not any(
        isinstance(p.default, _DependsMarker)
        for p in inspect.signature(handler).parameters.values()
    ):
        return handler

    async def run(**kwargs: Any) -> Any:
        kwargs = await resolver.resolve(handler, kwargs)
        result = handler(**kwargs)
        if inspect.isawaitable(result):
            result = await result
        return result

    return run
