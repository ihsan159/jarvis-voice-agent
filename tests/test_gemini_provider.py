from types import SimpleNamespace as NS

import pytest

pytest.importorskip("google.genai")
from google.genai import types  # noqa: E402

from jarvis.agent.loop import Agent  # noqa: E402
from jarvis.providers.base import ToolResult, ToolSpec  # noqa: E402
from jarvis.providers.llm_gemini import BLOCKED_TEXT, GeminiProvider  # noqa: E402
from jarvis.tools.base import Tool, ToolRegistry, schema  # noqa: E402


class FakeModels:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": list(contents), "config": config})
        return self.responses.pop(0)


def resp(*parts, finish="STOP"):
    return NS(candidates=[NS(content=types.Content(role="model", parts=list(parts)), finish_reason=finish)])


def make(*responses):
    models = FakeModels(responses)
    return GeminiProvider(model="gemini-test", client=NS(models=models)), models


SPEC = ToolSpec("get_datetime", "time", schema({}))


def test_config_disables_auto_calling_and_declares_tools():
    p, _ = make()
    cfg = p.build_config("sys", [SPEC])
    assert cfg.system_instruction == "sys"
    assert cfg.automatic_function_calling.disable is True
    assert cfg.tools[0].function_declarations[0].name == "get_datetime"
    assert "tools" not in p.build_config("sys", []).model_dump(exclude_none=True)


def test_parse_text_skips_thoughts():
    p, _ = make()
    out = p.parse_response(resp(types.Part(text="thinking...", thought=True), types.Part.from_text(text="Hello.")))
    assert out.text == "Hello." and out.stop_reason == "end_turn"
    assert out.native_message.role == "model"


def test_blocked_response():
    p, _ = make()
    out = p.parse_response(NS(candidates=[]))
    assert out.stop_reason == "refusal" and out.text == BLOCKED_TEXT and out.native_message is None


def test_tool_round_trip_through_agent():
    fc = types.Part(function_call=types.FunctionCall(name="get_datetime", args={}))
    p, models = make(resp(fc), resp(types.Part.from_text(text="It is noon.")))
    tools = ToolRegistry([Tool("get_datetime", "time", schema({}), lambda: "12:00")])
    out = Agent(p, tools).chat("time?")
    assert out.text == "It is noon."
    tool_msg = models.calls[1]["contents"][-1]
    fr = tool_msg.parts[0].function_response
    assert fr.name == "get_datetime" and fr.response == {"result": "12:00"}


def test_error_results_and_max_tokens():
    p, _ = make()
    p._call_names["x"] = "read_pdf"
    msg = p.tool_results_message([ToolResult("x", "boom", is_error=True)])
    assert msg.parts[0].function_response.response == {"error": "boom"}
    assert p.parse_response(resp(types.Part.from_text(text="cut"), finish="MAX_TOKENS")).stop_reason == "max_tokens"


def test_registry_selects_gemini(monkeypatch):
    from jarvis.config import Settings
    from jarvis.providers import registry

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    llm = registry.create_llm(Settings(llm_provider="gemini", gemini_model="gemini-x"))
    assert isinstance(llm, GeminiProvider) and llm.model == "gemini-x"
