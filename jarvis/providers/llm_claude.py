"""Claude (Anthropic API) implementation of LLMProvider."""

from __future__ import annotations

from typing import Any, Callable

import anthropic

from jarvis.providers.base import LLMProvider, LLMResponse, ToolCall, ToolResult, ToolSpec

FALLBACK_BETA = "server-side-fallback-2026-07-01"
WEB_SEARCH_TOOL = {"type": "web_search_20260318", "name": "web_search", "max_uses": 3}

REFUSAL_TEXT = "I'm sorry, but I can't help with that one."


class ClaudeProvider(LLMProvider):
    def __init__(
        self,
        model: str = "claude-opus-5-5",
        effort: str = "low",
        max_tokens: int = 4096,
        fallbacks: bool = True,
        web_search: bool = True,
        client: Any | None = None,
    ) -> None:
        # Zero-arg client reads ANTHROPIC_API_KEY or an `ant auth login` profile.
        self.client = client or anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.fallbacks = fallbacks
        self.web_search = web_search

    # ------------------------------------------------------------ message helpers
    def user_message(self, text: str) -> dict:
        return {"role": "user", "content": text}

    def assistant_text_message(self, text: str) -> dict:
        return {"role": "assistant", "content": text}

    def tool_results_message(self, results: list[ToolResult]) -> dict:
        # All results for one assistant turn go back in a single user message.
        return {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": r.tool_call_id,
                    "content": r.content,
                    **({"is_error": True} if r.is_error else {}),
                }
                for r in results
            ],
        }

    # ------------------------------------------------------------ request
    def build_request(self, system: str, messages: list[Any], tools: list[ToolSpec]) -> dict:
        api_tools: list[dict] = [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in tools
        ]
        if self.web_search:
            api_tools.append(dict(WEB_SEARCH_TOOL))
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            # Stable system prompt first, cached; volatile data lives in messages.
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": messages,
            "output_config": {"effort": self.effort},
        }
        if api_tools:
            request["tools"] = api_tools
        if self.fallbacks:
            request["betas"] = [FALLBACK_BETA]
            request["fallbacks"] = "default"
        return request

    def generate(self, system: str, messages: list[Any], tools: list[ToolSpec]) -> LLMResponse:
        response = self.client.beta.messages.create(**self.build_request(system, messages, tools))
        return self.parse_response(response)

    def generate_stream(
        self,
        system: str,
        messages: list[Any],
        tools: list[ToolSpec],
        on_text: Callable[[str], None],
    ) -> LLMResponse:
        request = self.build_request(system, messages, tools)
        with self.client.beta.messages.stream(**request) as stream:
            for event in stream:
                if event.type == "content_block_delta" and getattr(event.delta, "type", "") == "text_delta":
                    on_text(event.delta.text)
            final = stream.get_final_message()
        return self.parse_response(final)

    @staticmethod
    def parse_response(response: Any) -> LLMResponse:
        native = {"role": "assistant", "content": response.content}
        if response.stop_reason == "refusal":
            return LLMResponse(text=REFUSAL_TEXT, stop_reason="refusal", native_message=None)
        texts: list[str] = []
        calls: list[ToolCall] = []
        for block in response.content:
            if block.type == "text":
                texts.append(block.text)
            elif block.type == "tool_use":
                calls.append(ToolCall(id=block.id, name=block.name, input=dict(block.input or {})))
            # thinking / server_tool_use / web_search_tool_result / fallback blocks
            # are kept in `native` and sent back unchanged.
        return LLMResponse(
            text="".join(texts).strip(),
            tool_calls=calls,
            stop_reason=response.stop_reason or "end_turn",
            native_message=native,
        )
