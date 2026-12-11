from __future__ import annotations

from typing import Any

import pytest

from jarvis.memory.store import MemoryStore
from jarvis.providers.base import LLMProvider, LLMResponse, ToolResult, ToolSpec


class FakeLLM(LLMProvider):
    """Scripted LLM: returns queued LLMResponses and records every call."""

    def __init__(self, responses: list[LLMResponse] | None = None):
        self.responses = list(responses or [])
        self.calls: list[dict[str, Any]] = []

    def queue(self, *responses: LLMResponse) -> "FakeLLM":
        self.responses.extend(responses)
        return self

    def generate(self, system, messages, tools: list[ToolSpec]) -> LLMResponse:
        self.calls.append({"system": system, "messages": list(messages), "tools": tools})
        if not self.responses:
            return reply("(no more scripted responses)")
        return self.responses.pop(0)

    def user_message(self, text):
        return {"role": "user", "content": text}

    def assistant_text_message(self, text):
        return {"role": "assistant", "content": text}

    def tool_results_message(self, results: list[ToolResult]):
        return {"role": "user", "content": [r.__dict__ for r in results]}


def reply(text: str, stop_reason: str = "end_turn") -> LLMResponse:
    return LLMResponse(text=text, stop_reason=stop_reason,
                       native_message={"role": "assistant", "content": text})


def tool_call(name: str, args: dict, call_id: str = "t1", text: str = "") -> LLMResponse:
    from jarvis.providers.base import ToolCall

    return LLMResponse(
        text=text,
        tool_calls=[ToolCall(call_id, name, args)],
        stop_reason="tool_use",
        native_message={"role": "assistant", "content": [{"tool_use": name}]},
    )


@pytest.fixture
def memory():
    store = MemoryStore(":memory:")
    yield store
    store.close()


@pytest.fixture
def fake_llm():
    return FakeLLM()
