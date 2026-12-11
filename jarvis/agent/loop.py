"""The agent loop: user text -> LLM -> (tools -> LLM)* -> reply text."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable

from jarvis.agent.prompts import SYSTEM_PROMPT, memory_preamble
from jarvis.memory.store import MemoryStore
from jarvis.providers.base import LLMProvider, ToolCall, ToolResult
from jarvis.tools.base import ToolRegistry

log = logging.getLogger(__name__)

ConfirmFn = Callable[[str], bool]

DECLINED = "The user declined this action. Do not retry it unless they ask again."


def deny_all(_summary: str) -> bool:
    return False


@dataclass
class ToolEvent:
    name: str
    input: dict[str, Any]
    output: str
    is_error: bool = False
    confirmed: bool | None = None  # None = no confirmation needed


@dataclass
class AgentReply:
    text: str
    tool_events: list[ToolEvent] = field(default_factory=list)
    stop_reason: str = "end_turn"


class Agent:
    def __init__(
        self,
        llm: LLMProvider,
        tools: ToolRegistry,
        memory: MemoryStore | None = None,
        confirm: ConfirmFn = deny_all,
        system_prompt: str = SYSTEM_PROMPT,
        max_steps: int = 8,
        history_turns: int = 10,
    ):
        self.llm = llm
        self.tools = tools
        self.memory = memory
        self.confirm = confirm
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.history: list[Any] = []
        self.conversation_id: int | None = None
        self._preamble = ""
        if memory is not None:
            facts = [f.text for f in memory.list_facts()]
            recent = memory.recent_messages(limit=history_turns * 2)
            self._preamble = memory_preamble(facts, recent)
            self.conversation_id = memory.new_conversation()

    # ------------------------------------------------------------ public
    def chat(self, user_text: str, on_text: Callable[[str], None] | None = None) -> AgentReply:
        """Run one user turn. With ``on_text``, reply text is streamed to it as it is
        generated (used to start speaking before the reply is complete)."""
        user_text = user_text.strip()
        if not user_text:
            return AgentReply(text="", stop_reason="empty")
        first = not self.history
        content = (self._preamble + user_text) if first else user_text
        self.history.append(self.llm.user_message(content))

        events: list[ToolEvent] = []
        reply_text = ""
        stop_reason = "max_steps"
        for _ in range(self.max_steps):
            if on_text is None:
                resp = self.llm.generate(self.system_prompt, self.history, self.tools.specs())
            else:
                resp = self.llm.generate_stream(
                    self.system_prompt, self.history, self.tools.specs(), on_text
                )
                on_text("\n\n")  # sentence boundary between steps
            if resp.text:
                reply_text = resp.text
            if resp.stop_reason == "refusal" or resp.native_message is None:
                if on_text is not None and resp.text:
                    on_text(resp.text)
                self.history.append(self.llm.assistant_text_message(resp.text))
                stop_reason = resp.stop_reason
                break
            self.history.append(resp.native_message)
            if resp.stop_reason == "pause_turn":  # server tool (web search) paused; resume
                continue
            if resp.tool_calls and resp.stop_reason == "tool_use":
                results = [self._run_tool(call, events) for call in resp.tool_calls]
                self.history.append(self.llm.tool_results_message(results))
                continue
            stop_reason = resp.stop_reason
            break
        else:
            if not reply_text:
                reply_text = "I'm afraid that took too many steps. Could you narrow it down?"
                if on_text is not None:
                    on_text(reply_text)
            self.history.append(self.llm.assistant_text_message(reply_text))

        if self.memory is not None and self.conversation_id is not None:
            self.memory.add_message(self.conversation_id, "user", user_text)
            if reply_text:
                self.memory.add_message(self.conversation_id, "assistant", reply_text)
        return AgentReply(text=reply_text, tool_events=events, stop_reason=stop_reason)

    # ------------------------------------------------------------ tools
    def _run_tool(self, call: ToolCall, events: list[ToolEvent]) -> ToolResult:
        tool = self.tools.get(call.name)
        if tool is None:
            out = f"Unknown tool '{call.name}'."
            events.append(ToolEvent(call.name, call.input, out, is_error=True))
            return ToolResult(call.id, out, is_error=True)

        confirmed: bool | None = None
        if tool.requires_confirmation:
            confirmed = bool(self.confirm(tool.summary(call.input)))
            if not confirmed:
                events.append(ToolEvent(call.name, call.input, DECLINED, True, confirmed))
                return ToolResult(call.id, DECLINED, is_error=True)
        try:
            out = str(tool.handler(**call.input))
            is_error = False
        except Exception as exc:  # tool errors go back to the model, not up the stack
            log.warning("tool %s failed: %s", call.name, exc)
            out, is_error = f"Error: {exc}", True
        events.append(ToolEvent(call.name, call.input, out, is_error, confirmed))
        return ToolResult(call.id, out, is_error=is_error)
