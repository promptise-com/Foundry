"""``promptise run``: only a JSON ``true`` approves a pending tool call.

``ApprovalBridge.handle_command()`` used ``bool(command["approved"])``, so a
custom client that sent ``"false"`` approved the call it meant to deny.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from promptise.run.approvals import ApprovalBridge
from promptise.run.events import EventBus


class _Handler:
    def __init__(self) -> None:
        self.decisions: list[Any] = []

    def submit_decision(self, request_id: str, decision: Any) -> None:
        self.decisions.append(decision)


async def _answer(approved: Any, *, via_command: bool) -> tuple[Any, str]:
    bus, events = EventBus(), []
    bus.subscribe(events.append)
    bridge = ApprovalBridge(bus)
    handler = _Handler()
    bridge._requests["r1"] = (handler, asyncio.get_running_loop())
    if via_command:
        assert bridge.handle_command({"cmd": "approval", "request_id": "r1", "approved": approved})
    else:
        bridge.decide("r1", approved=approved)
    for _ in range(50):
        if handler.decisions:
            break
        await asyncio.sleep(0.01)
    (decision,) = handler.decisions
    (resolved,) = [e for e in events if e["kind"] == "approval.resolved"]
    return decision.approved, resolved["outcome"]


@pytest.mark.asyncio
@pytest.mark.parametrize("via_command", [True, False], ids=["handle_command", "decide"])
@pytest.mark.parametrize("value", ["false", "no", "0", "true", 1, "yes", [True], None, False])
async def test_anything_but_true_is_a_denial(value: Any, via_command: bool) -> None:
    approved, outcome = await _answer(value, via_command=via_command)
    assert approved is False
    assert outcome == "denied"


@pytest.mark.asyncio
@pytest.mark.parametrize("via_command", [True, False], ids=["handle_command", "decide"])
async def test_true_approves(via_command: bool) -> None:
    approved, outcome = await _answer(True, via_command=via_command)
    assert approved is True
    assert outcome == "approved"
