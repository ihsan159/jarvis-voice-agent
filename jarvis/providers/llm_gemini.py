"""Google Gemini implementation of LLMProvider (google-genai SDK).
Useful as a free-tier alternative brain: get a key at https://aistudio.google.com/apikey."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

from jarvis.providers.base import LLMProvider, LLMResponse, ToolCall, ToolResult, ToolSpec

BLOCKED_TEXT = "I'm sorry, but I can't help with that one."
RETRYABLE = {429, 500, 502, 503, 504}  # busy / rate limited / temporarily unavailable
SKIP_MODEL = {404}  # model name not available for this key or region

log = logging.getLogger(__name__)


class GeminiProvider(LLMProvider):
    def __init__(
        self,
        model: str = "gemini-flash-latest",
        api_key: str | None = None,
        max_tokens: int = 4096,
        client: Any | None = None,
        fallback_models: list[str] | None = None,
        retries: int = 2,
        retry_delay: float = 1.5,
    ) -> None:
        from google.genai import types

        self.types = types
        if client is None:
            from google import genai

            # Reads GEMINI_API_KEY / GOOGLE_API_KEY from the environment when api_key is None.
            client = genai.Client(api_key=api_key) if api_key else genai.Client()
        self.client = client
        self.model = model
        self.max_tokens = max_tokens
        self.fallback_models = [m for m in (fallback_models or []) if m and m != model]
        self.retries = retries
        self.retry_delay = retry_delay
        self._call_names: dict[str, str] = {}  # Gemini function responses need the tool name
        self._counter = 0

    # ------------------------------------------------------------ message helpers
    def user_message(self, text: str):
        return self.types.Content(role="user", parts=[self.types.Part.from_text(text=text)])

    def assistant_text_message(self, text: str):
        return self.types.Content(role="model", parts=[self.types.Part.from_text(text=text or "...")])

    def tool_results_message(self, results: list[ToolResult]):
        # Build FunctionResponse directly: older google-genai releases don't accept
        # `id` in Part.from_function_response().
        t = self.types
        parts = [
            t.Part(
                function_response=t.FunctionResponse(
                    id=r.tool_call_id,
                    name=self._call_names.get(r.tool_call_id, "unknown"),
                    response={"error": r.content} if r.is_error else {"result": r.content},
                )
            )
            for r in results
        ]
        return self.types.Content(role="user", parts=parts)

    # ------------------------------------------------------------ request
    def build_config(self, system: str, tools: list[ToolSpec]):
        t = self.types
        kwargs: dict[str, Any] = {
            "system_instruction": system,
            "max_output_tokens": self.max_tokens,
            # JARVIS runs its own tool loop (with confirmations), so Gemini must not auto-call.
            "automatic_function_calling": t.AutomaticFunctionCallingConfig(disable=True),
        }
        if tools:
            kwargs["tools"] = [
                t.Tool(
                    function_declarations=[
                        t.FunctionDeclaration(
                            name=s.name, description=s.description, parameters_json_schema=s.input_schema
                        )
                        for s in tools
                    ]
                )
            ]
        return t.GenerateContentConfig(**kwargs)

    def generate(self, system: str, messages: list[Any], tools: list[ToolSpec]) -> LLMResponse:
        config = self.build_config(system, tools)
        last_exc: Exception | None = None
        # Free-tier models are often busy ("503 UNAVAILABLE"): retry, then try backup models.
        for model in [self.model, *self.fallback_models]:
            for attempt in range(self.retries + 1):
                try:
                    resp = self.client.models.generate_content(
                        model=model, contents=messages, config=config
                    )
                    return self.parse_response(resp)
                except Exception as exc:
                    code = getattr(exc, "code", None)
                    if code not in RETRYABLE and code not in SKIP_MODEL:
                        raise
                    last_exc = exc
                    log.warning("Gemini %s failed (%s), attempt %d", model, code, attempt + 1)
                    if code in SKIP_MODEL:
                        break
                    if attempt < self.retries:
                        time.sleep(self.retry_delay * (attempt + 1))
        raise RuntimeError(
            "Gemini is busy or unavailable right now. Please try again in a minute."
        ) from last_exc

    def generate_stream(
        self,
        system: str,
        messages: list[Any],
        tools: list[ToolSpec],
        on_text: Callable[[str], None],
    ) -> LLMResponse:
        """Stream text as Gemini writes it. If the main model is busy before any text
        arrives, fall back to generate() (retries + backup models)."""
        config = self.build_config(system, tools)
        parts: list[Any] = []
        finish = None
        try:
            for chunk in self.client.models.generate_content_stream(
                model=self.model, contents=messages, config=config
            ):
                cands = getattr(chunk, "candidates", None) or []
                if not cands:
                    continue
                finish = getattr(cands[0], "finish_reason", None) or finish
                content = cands[0].content
                for part in (content.parts if content and content.parts else []):
                    parts.append(part)
                    if (getattr(part, "text", None) and not getattr(part, "thought", False)
                            and not getattr(part, "function_call", None)):
                        on_text(part.text)
        except Exception as exc:
            code = getattr(exc, "code", None)
            if code not in RETRYABLE and code not in SKIP_MODEL:
                raise
            spoken = "".join(
                p.text for p in parts
                if getattr(p, "text", None) and not getattr(p, "thought", False)
            )
            log.warning("Gemini stream failed (%s) after %d chars; retrying", code, len(spoken))
            resp = self.generate(system, messages, tools)
            if resp.text and resp.stop_reason != "refusal":
                on_text(_unspoken_part(resp.text, spoken))
            return resp
        merged = self.types.Content(role="model", parts=_merge_text_parts(parts, self.types))
        from types import SimpleNamespace

        return self.parse_response(
            SimpleNamespace(candidates=[SimpleNamespace(content=merged, finish_reason=finish)])
        )

    def parse_response(self, resp: Any) -> LLMResponse:
        candidates = getattr(resp, "candidates", None) or []
        if not candidates or candidates[0].content is None or not candidates[0].content.parts:
            return LLMResponse(text=BLOCKED_TEXT, stop_reason="refusal", native_message=None)
        content = candidates[0].content
        texts: list[str] = []
        calls: list[ToolCall] = []
        for part in content.parts:
            if getattr(part, "function_call", None):
                fc = part.function_call
                self._counter += 1
                call_id = fc.id or f"gemini_call_{self._counter}"
                self._call_names[call_id] = fc.name
                calls.append(ToolCall(id=call_id, name=fc.name, input=dict(fc.args or {})))
            elif getattr(part, "text", None) and not getattr(part, "thought", False):
                texts.append(part.text)
        finish = str(getattr(candidates[0], "finish_reason", "") or "")
        if calls:
            stop = "tool_use"
        elif "MAX_TOKENS" in finish:
            stop = "max_tokens"
        else:
            stop = "end_turn"
        # The model's Content (including thought signatures) goes back unchanged.
        return LLMResponse(text="".join(texts).strip(), tool_calls=calls, stop_reason=stop,
                           native_message=content)


def _merge_text_parts(parts: list[Any], types: Any) -> list[Any]:
    """Join consecutive plain-text chunks into one part. Parts that carry a thought
    signature, a function call or a thought are kept exactly as received."""
    merged: list[Any] = []
    for part in parts:
        plain = (
            getattr(part, "text", None) is not None
            and not getattr(part, "thought", False)
            and not getattr(part, "function_call", None)
            and not getattr(part, "thought_signature", None)
        )
        prev = merged[-1] if merged else None
        prev_plain = (
            prev is not None
            and getattr(prev, "text", None) is not None
            and not getattr(prev, "thought", False)
            and not getattr(prev, "function_call", None)
            and not getattr(prev, "thought_signature", None)
        )
        if plain and prev_plain:
            merged[-1] = types.Part.from_text(text=prev.text + part.text)
        else:
            merged.append(part)
    return merged


def _unspoken_part(full: str, spoken: str) -> str:
    """After a retry, speak only what wasn't said yet. If the new answer starts
    differently, start a fresh sentence with the whole of it."""
    if not spoken.strip():
        return full
    if full.startswith(spoken):
        return full[len(spoken):]
    return " ... " + full
