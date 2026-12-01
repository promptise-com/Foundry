"""The code-action bridge survives malformed request files and stops with the run."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from promptise.engine.code_action import _RPC_DIR, CodeActionNode
from promptise.engine.state import GraphState, NodeResult


class _FakeSession:
    """Just enough of a SandboxSession for the bridge and the program run."""

    def __init__(self, request: str, *, program_raises: bool = False, program_secs: float = 0.2):
        self.files = {f"{_RPC_DIR}/req_abc.json": request}
        self.program_raises = program_raises
        self.program_secs = program_secs
        self.list_calls = 0

    async def list_files(self, directory: str) -> list[str]:
        self.list_calls += 1
        return [p.rsplit("/", 1)[1] for p in self.files if p.startswith(directory)]

    async def execute(self, cmd: str, timeout: int | None = None) -> SimpleNamespace:
        if cmd.startswith(("cat ", "head -c ")):
            limit = int(cmd.split()[2]) if cmd.startswith("head") else None
            path = cmd.split()[-1].strip("'")
            return SimpleNamespace(success=True, stdout=self.files.get(path, "")[:limit])
        if cmd.startswith("python3"):
            await asyncio.sleep(self.program_secs)
            if self.program_raises:
                raise RuntimeError("docker exec failed")
            return SimpleNamespace(exit_code=0, stdout="RESULT: x", stderr="", success=True)
        return SimpleNamespace(success=True, stdout="", exit_code=0, stderr="")

    async def write_file(self, path: str, content: str) -> None:
        self.files[path] = content

    async def cleanup(self) -> None:
        pass


def _node(session: _FakeSession) -> CodeActionNode:
    node = CodeActionNode("ca", max_tool_calls=5)

    async def factory() -> _FakeSession:
        return session

    node.sandbox_factory = factory
    return node


def _run(node: CodeActionNode):
    return node._run_program(
        "print(1)", {}, GraphState(), {}, NodeResult(node_name="ca", node_type="code_action")
    )


def _other_tasks() -> list[asyncio.Task]:
    return [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]


@pytest.mark.parametrize(
    "request_body",
    ["[1, 2]", json.dumps({"tool": ["x"], "args": {}}), json.dumps({"tool": "x", "args": [1]})],
)
async def test_malformed_request_is_answered_not_a_crash(request_body: str) -> None:
    session = _FakeSession(request_body)
    result = await _run(_node(session))
    assert result.exit_code == 0
    response = json.loads(session.files[f"{_RPC_DIR}/resp_abc.json"])
    assert response  # the program gets an answer (an unknown-tool error)


async def test_bridge_stops_when_the_program_exec_fails() -> None:
    session = _FakeSession(json.dumps({"tool": "nope", "args": {}}), program_raises=True)
    with pytest.raises(RuntimeError, match="docker exec failed"):
        await _run(_node(session))
    await asyncio.sleep(0.15)
    calls = session.list_calls
    await asyncio.sleep(0.15)
    assert session.list_calls == calls
    assert not _other_tasks()


async def test_bridge_stops_when_the_run_is_cancelled() -> None:
    session = _FakeSession(json.dumps({"tool": "nope", "args": {}}), program_secs=5)
    task = asyncio.create_task(_run(_node(session)))
    await asyncio.sleep(0.1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.15)
    assert not _other_tasks()


async def test_oversized_or_deeply_nested_request_is_answered_once() -> None:
    from promptise.engine import code_action

    for body in ("[" * 100_000 + "]" * 100_000, "x" * (code_action._MAX_REQUEST_BYTES + 10)):
        session = _FakeSession(body)
        reads = {"n": 0}
        real_execute = session.execute

        async def counting(cmd: str, timeout: int | None = None, _real=real_execute, _reads=reads):
            if cmd.startswith("head -c "):
                _reads["n"] += 1
            return await _real(cmd, timeout)

        session.execute = counting  # type: ignore[method-assign]
        result = await _run(_node(session))
        assert result.exit_code == 0
        assert json.loads(session.files[f"{_RPC_DIR}/resp_abc.json"])
        assert reads["n"] == 1  # read once, not every 30 ms
