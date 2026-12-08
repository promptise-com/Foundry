"""Server composition — mount sub-servers into a parent server.

Allows composing multiple MCPServer instances into a single server,
each with its own namespace prefix.

Example::

    from promptise.mcp.server import MCPServer, mount

    main_server = MCPServer(name="gateway")
    math_server = MCPServer(name="math")
    db_server = MCPServer(name="database")

    @math_server.tool()
    async def add(a: int, b: int) -> int:
        return a + b

    @db_server.tool()
    async def query(sql: str) -> list:
        return []

    mount(main_server, math_server, prefix="math")
    mount(main_server, db_server, prefix="db")
    # Tools: math_add, db_query

    main_server.run()
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

logger = logging.getLogger("promptise.server")


def mount(
    parent: Any,
    child: Any,
    *,
    prefix: str = "",
    tags: list[str] | None = None,
) -> int:
    """Mount a child server's tools, resources, and prompts into a parent.

    All tool names are prefixed with ``{prefix}_`` if a prefix is given.
    Tags from the parent are merged with child tags.

    Args:
        parent: The parent ``MCPServer`` to mount into.
        child: The child ``MCPServer`` whose registrations will be copied.
        prefix: Namespace prefix for tool names.
        tags: Additional tags applied to all mounted tools.

    Returns:
        Number of tools mounted.
    """
    extra_tags = tags or []
    count = 0

    # The child's own server-wide rules (auth=, require_auth, require_tenant)
    # are normally applied when it is built.  Apply them now, so a tool the
    # child got from a router is copied with its auth flag set.
    apply_child_invariants = getattr(child, "_apply_require_tenant", None)
    if apply_child_invariants is not None:
        apply_child_invariants()

    # The child's AuthMiddleware comes along with its definitions (as router
    # middleware, after the parent's own), so a mounted ``auth=True`` tool is
    # authenticated by the provider it was written for. Without it the tool
    # would be refused on a parent that has no AuthMiddleware of its own.
    from ._auth import AuthMiddleware

    def _with_child_auth(definition: Any) -> list[Any]:
        own = list(definition.router_middleware)
        carried = [
            m
            for m in child._middlewares
            if isinstance(m, AuthMiddleware) and m not in parent._middlewares and m not in own
        ]
        return [*carried, *own]

    parent_providers = [m._provider for m in parent._middlewares if isinstance(m, AuthMiddleware)]
    child_providers = [m._provider for m in child._middlewares if isinstance(m, AuthMiddleware)]
    if parent_providers and any(
        all(p is not own for own in parent_providers) for p in child_providers
    ):
        logger.warning(
            "Mounting '%s' into '%s': both servers have their own auth provider, and both "
            "run on every call to the mounted definitions, reading the same request. A "
            "caller needs a credential that both accept. To let one provider decide, give "
            "both servers the same provider object, or mount a server that has none.",
            child.name,
            parent.name,
        )

    if getattr(child, "_auth_default", False) and not getattr(parent, "_auth_default", False):
        logger.warning(
            "Mounting '%s' (created with auth=) into '%s', which was not: each mounted "
            "definition is still authenticated per call, but '%s' lists them to every "
            "caller and does not refuse unauthenticated connections. Create '%s' with "
            "MCPServer(auth=...) to keep those protections.",
            child.name,
            parent.name,
            parent.name,
            parent.name,
        )

    # Mount tools
    for tdef in child._tool_registry.list_all():
        name = f"{prefix}_{tdef.name}" if prefix else tdef.name
        merged_tags = list(tdef.tags) + extra_tags

        # replace() copies EVERY field and overrides only the prefixed name +
        # merged tags — no ToolDef field (auth, guards, requires_approval, ...)
        # can be silently dropped when mounting one server into another.
        new_def = replace(
            tdef,
            name=name,
            tags=merged_tags,
            guards=list(tdef.guards),
            roles=list(tdef.roles),
            router_middleware=_with_child_auth(tdef),
        )
        parent._tool_registry.register(new_def)

        # Copy input model
        if tdef.name in child._input_models:
            parent._input_models[name] = child._input_models[tdef.name]

        count += 1

    # Mount resources and prompts.  Copies, so that the parent's server-wide
    # invariants (``require_auth`` / ``require_tenant``, applied in place at
    # build time) never alter the child's own definitions.  Each keeps its
    # auth flag, roles and guards.
    def _copy(definition: Any) -> Any:
        return replace(
            definition,
            guards=list(definition.guards),
            roles=list(definition.roles),
            router_middleware=_with_child_auth(definition),
        )

    for rdef in child._resource_registry.list_all():
        if rdef.uri == "docs://manifest":
            continue  # the parent serves its own manifest
        parent._resource_registry.register(_copy(rdef))

    for rdef in child._resource_registry.list_templates():
        parent._resource_registry.register(_copy(rdef))

    for pdef in child._prompt_registry.list_all():
        parent._prompt_registry.register(_copy(pdef))

    # Copy exception handlers
    for exc_type, handler in child._exception_handlers._handlers.items():
        parent._exception_handlers.register(exc_type, handler)

    logger.info(
        "Mounted %d tools from '%s' into '%s' (prefix=%r)",
        count,
        child.name,
        parent.name,
        prefix,
    )
    return count
