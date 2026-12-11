"""The final answer of ``ainvoke`` is a string whichever model API served it.

OpenAI's Responses API (needed for tool calls on the GPT-6 models) and
Anthropic with extended thinking return an answer as a list of content blocks.
``result["messages"][-1].content`` must still be the answer's text.
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from promptise import build_agent, tool
from promptise.agent import CONTENT_BLOCKS_KEY, _final_answer_as_text

RESPONSES_BLOCKS: list[dict[str, Any]] = [
    {"type": "reasoning", "id": "rs_1", "summary": []},
    {"type": "text", "text": "Your order is ", "annotations": [], "id": "msg_1"},
    {"type": "text", "text": "in transit.", "annotations": []},
]


class _Scripted(BaseChatModel):
    """Answers call *n* with ``script[n]``."""

    script: list[AIMessage]
    calls: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _Scripted:
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        n = len(self.calls)
        self.calls.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self.script[n])])


class TestFinalAnswerAsText:
    def test_blocks_become_their_text(self):
        answer = AIMessage(content=list(RESPONSES_BLOCKS), response_metadata={"id": "resp_1"})
        out = _final_answer_as_text({"messages": [HumanMessage("hi"), answer]})
        last = out["messages"][-1]
        assert last.content == "Your order is in transit."
        assert last.response_metadata[CONTENT_BLOCKS_KEY] == RESPONSES_BLOCKS
        assert last.response_metadata["id"] == "resp_1"

    def test_the_original_message_and_output_are_not_mutated(self):
        answer = AIMessage(content=list(RESPONSES_BLOCKS))
        output = {"messages": [HumanMessage("hi"), answer], "other": 1}
        out = _final_answer_as_text(output)
        assert answer.content == RESPONSES_BLOCKS
        assert output["messages"][-1] is answer
        assert out is not output and out["other"] == 1

    def test_string_content_is_returned_unchanged(self):
        output = {"messages": [HumanMessage("hi"), AIMessage(content="plain")]}
        assert _final_answer_as_text(output) is output

    def test_a_tool_calling_message_keeps_its_blocks(self):
        call = AIMessage(
            content=list(RESPONSES_BLOCKS),
            tool_calls=[{"name": "lookup", "args": {}, "id": "call_1"}],
        )
        output = {"messages": [HumanMessage("hi"), call]}
        assert _final_answer_as_text(output) is output

    def test_earlier_messages_keep_their_blocks(self):
        earlier = AIMessage(content=list(RESPONSES_BLOCKS))
        output = {
            "messages": [
                earlier,
                HumanMessage("more"),
                AIMessage(content=[{"type": "text", "text": "ok"}]),
            ]
        }
        out = _final_answer_as_text(output)
        assert out["messages"][0] is earlier and earlier.content == RESPONSES_BLOCKS
        assert out["messages"][-1].content == "ok"

    def test_blocks_without_text_are_left_alone(self):
        output = {
            "messages": [AIMessage(content=[{"type": "reasoning", "id": "rs_1", "summary": []}])]
        }
        assert _final_answer_as_text(output) is output

    @pytest.mark.parametrize(
        "output",
        ["text", None, {}, {"messages": []}, {"messages": [HumanMessage("hi")]}, {"output": "x"}],
    )
    def test_other_shapes_pass_through(self, output):
        assert _final_answer_as_text(output) is output

    def test_a_last_tool_message_is_left_alone(self):
        output = {
            "messages": [ToolMessage(content=[{"type": "text", "text": "x"}], tool_call_id="c")]
        }
        assert _final_answer_as_text(output) is output


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order by its ID."""
    return "in transit"


class TestAinvoke:
    @pytest.mark.asyncio
    async def test_answer_after_a_tool_call_is_a_string(self):
        model = _Scripted(
            script=[
                AIMessage(
                    content=[{"type": "reasoning", "id": "rs_0", "summary": []}],
                    tool_calls=[
                        {"name": "lookup_order", "args": {"order_id": "A1"}, "id": "call_1"}
                    ],
                ),
                AIMessage(content=list(RESPONSES_BLOCKS)),
            ]
        )
        agent = await build_agent(model=model, extra_tools=[lookup_order])
        try:
            result = await agent.ainvoke(
                {"messages": [{"role": "user", "content": "Where is A1?"}]}
            )
        finally:
            await agent.shutdown()
        messages = result["messages"]
        assert messages[-1].content == "Your order is in transit."
        assert messages[-1].response_metadata[CONTENT_BLOCKS_KEY] == RESPONSES_BLOCKS
        # The tool-calling turn is replayed to the provider as it was sent.
        calling = next(m for m in messages if getattr(m, "tool_calls", None))
        assert isinstance(calling.content, list)

    @pytest.mark.asyncio
    async def test_the_flattened_answer_can_be_sent_back_as_history(self):
        model = _Scripted(
            script=[AIMessage(content=list(RESPONSES_BLOCKS)), AIMessage(content="second")]
        )
        agent = await build_agent(model=model)
        try:
            first = await agent.ainvoke({"messages": [{"role": "user", "content": "one"}]})
            second = await agent.ainvoke(
                {"messages": [*first["messages"], {"role": "user", "content": "two"}]}
            )
        finally:
            await agent.shutdown()
        assert second["messages"][-1].content == "second"
        replayed = [m for m in model.calls[1] if m.type == "ai"]
        assert replayed and replayed[-1].content == "Your order is in transit."


class TestPrompt:
    @pytest.mark.asyncio
    async def test_prompt_reads_content_blocks_as_text(self):
        from unittest.mock import AsyncMock, MagicMock, patch

        from promptise.prompts import prompt

        llm = MagicMock()
        llm.ainvoke = AsyncMock(return_value=AIMessage(content=list(RESPONSES_BLOCKS)))

        @prompt(model="openai:gpt-6.1-terra")
        async def status(order: str) -> str:
            """Where is order {order}?"""

        with patch("promptise.prompts.core.init_chat_model", return_value=llm):
            assert await status("A1") == "Your order is in transit."
