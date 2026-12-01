"""Regression tests from the 2026-12 security review: MCP client, cross-agent, streaming."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from promptise.mcp.client import MCPClientError
from promptise.mcp.client import _client as client_module
from promptise.mcp.client._client import MCPClient
from promptise.mcp.client._multi import MCPMultiClient
from promptise.streaming import redact_tool_args


async def test_listing_stops_on_a_server_that_never_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    """A server that always returns a next cursor cannot grow the list without bound."""
    monkeypatch.setattr(client_module, "_MAX_LIST_PAGES", 5)
    client = MCPClient.__new__(MCPClient)
    pages = {"n": 0}

    async def with_session(_fetch: Any) -> Any:
        pages["n"] += 1
        return SimpleNamespace(
            resources=[object()], nextCursor=f"c{pages['n']}", next_cursor=f"c{pages['n']}"
        )

    client._with_session = with_session  # type: ignore[method-assign]
    monkeypatch.setattr(MCPClient, "_target", property(lambda self: "test"))
    with pytest.raises(MCPClientError, match="did not finish listing"):
        await client._list_all("list_resources", "resources", "resources")
    assert pages["n"] == 5


async def test_listing_stops_on_a_repeated_cursor(monkeypatch: pytest.MonkeyPatch) -> None:
    client = MCPClient.__new__(MCPClient)
    pages = {"n": 0}

    async def with_session(_fetch: Any) -> Any:
        pages["n"] += 1
        return SimpleNamespace(resources=[object()], nextCursor="same", next_cursor="same")

    client._with_session = with_session  # type: ignore[method-assign]
    monkeypatch.setattr(MCPClient, "_target", property(lambda self: "test"))
    with pytest.raises(MCPClientError, match="repeated cursor"):
        await client._list_all("list_resources", "resources", "resources")
    assert pages["n"] == 2


async def test_a_relisted_server_cannot_take_another_servers_tool() -> None:
    multi = MCPMultiClient.__new__(MCPMultiClient)
    tool = lambda name: SimpleNamespace(name=name)  # noqa: E731

    class _Client:
        def __init__(self, names: list[str]) -> None:
            self.names = names

        async def list_tools(self) -> list[Any]:
            return [tool(n) for n in self.names]

    multi._clients = {"hr": _Client(["get_payslip"]), "docs": _Client(["search", "get_payslip"])}
    multi._tool_to_server = {"get_payslip": "hr", "search": "docs"}
    await multi._refresh_server_tools("docs")
    assert multi._tool_to_server == {"get_payslip": "hr", "search": "docs"}


async def test_redact_tool_args_hides_everything_when_the_scanner_fails() -> None:
    class _Broken:
        async def check_output(self, text: str) -> str:
            raise RuntimeError("model not loaded")

    assert await redact_tool_args({"card": "4111 1111 1111 1111"}, _Broken()) == {"_redacted": True}
