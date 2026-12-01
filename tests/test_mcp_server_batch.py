"""The batch meta-tool: sub-calls go through the server's pipeline."""

from __future__ import annotations

import asyncio
import json

from promptise.mcp.server import MCPServer, register_batch_tool
from promptise.mcp.server._testing import TestClient


def _server() -> tuple[MCPServer, dict[str, int]]:
    server = MCPServer(name="batch-test")
    state = {"sms": 0, "conc": 0, "max_conc": 0, "echo": 0}

    @server.tool(rate_limit="2/min")
    async def send_sms(to: str) -> str:
        state["sms"] += 1
        return "sent"

    @server.tool(max_concurrent=1)
    async def heavy() -> str:
        state["conc"] += 1
        state["max_conc"] = max(state["max_conc"], state["conc"])
        await asyncio.sleep(0.02)
        state["conc"] -= 1
        return "ok"

    @server.tool()
    async def echo(text: str) -> str:
        state["echo"] += 1
        return text

    register_batch_tool(server, max_parallel=5)
    return server, state


def _results(content: list) -> list[dict]:
    return json.loads(content[0].text)


async def test_batch_runs_each_call() -> None:
    server, state = _server()
    out = _results(
        await TestClient(server).call_tool(
            "batch_call", {"calls": [{"tool": "echo", "args": {"text": t}} for t in "abc"]}
        )
    )
    assert [r["status"] for r in out] == ["ok", "ok", "ok"]
    assert state["echo"] == 3


async def test_a_batch_cannot_call_the_batch_tool() -> None:
    server, state = _server()
    inner = {"tool": "batch_call", "args": {"calls": [{"tool": "echo", "args": {"text": "x"}}]}}
    out = _results(
        await TestClient(server).call_tool(
            "batch_call", {"calls": [inner, {"tool": "echo", "args": {"text": "y"}}]}
        )
    )
    assert out[0]["status"] == "error"
    assert "batch" in out[0]["error"]
    assert out[1]["status"] == "ok"
    assert state["echo"] == 1


async def test_declared_limits_hold_across_batches_on_the_live_server() -> None:
    server, state = _server()
    server._build_lowlevel_server()  # what serving the server does: installs the limiters
    client = TestClient(server)
    for _ in range(3):
        await client.call_tool(
            "batch_call", {"calls": [{"tool": "send_sms", "args": {"to": "x"}}] * 2}
        )
    assert state["sms"] == 2
    await asyncio.gather(
        *[
            client.call_tool("batch_call", {"calls": [{"tool": "heavy", "args": {}}]})
            for _ in range(4)
        ]
    )
    assert state["max_conc"] == 1
