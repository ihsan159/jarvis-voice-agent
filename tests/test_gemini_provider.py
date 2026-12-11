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


class Busy(Exception):
    def __init__(self, code):
        super().__init__(f"{code} UNAVAILABLE")
        self.code = code


class FlakyModels:
    def __init__(self, fail_codes_by_model, ok):
        self.fail, self.ok, self.models_tried = fail_codes_by_model, ok, []

    def generate_content(self, model, contents, config):
        self.models_tried.append(model)
        codes = self.fail.get(model, [])
        if codes:
            raise Busy(codes.pop(0))
        return self.ok


def flaky(fail, fallbacks):
    models = FlakyModels(fail, resp(types.Part.from_text(text="ok")))
    p = GeminiProvider(model="main", client=NS(models=models), fallback_models=fallbacks, retry_delay=0)
    return p, models


def test_retries_then_succeeds():
    p, m = flaky({"main": [503]}, [])
    assert p.generate("s", [], []).text == "ok"
    assert m.models_tried == ["main", "main"]


def test_falls_back_to_backup_model():
    p, m = flaky({"main": [503, 503, 503], "gone": [404]}, ["gone", "backup"])
    assert p.generate("s", [], []).text == "ok"
    assert m.models_tried == ["main"] * 3 + ["gone", "backup"]


def test_all_busy_gives_friendly_error_and_other_errors_raise():
    p, _ = flaky({"main": [503] * 3}, [])
    with pytest.raises(RuntimeError, match="busy"):
        p.generate("s", [], [])
    p, _ = flaky({"main": [400]}, ["backup"])
    with pytest.raises(Busy):
        p.generate("s", [], [])


class StreamModels(FakeModels):
    def __init__(self, chunks, fallback=None, error=None):
        super().__init__([fallback] if fallback else [])
        self.chunks, self.error = chunks, error

    def generate_content_stream(self, model, contents, config):
        if self.error:
            raise self.error
        yield from self.chunks


def test_stream_emits_text_and_merges_parts():
    chunks = [resp(types.Part.from_text(text="Good ")), resp(types.Part.from_text(text="evening, sir."))]
    p = GeminiProvider(model="m", client=NS(models=StreamModels(chunks)))
    seen = []
    out = p.generate_stream("s", [], [], seen.append)
    assert seen == ["Good ", "evening, sir."]
    assert out.text == "Good evening, sir."
    assert len(out.native_message.parts) == 1


def test_stream_keeps_function_calls():
    fc = types.Part(function_call=types.FunctionCall(name="get_datetime", args={}))
    p = GeminiProvider(model="m", client=NS(models=StreamModels([resp(fc)])))
    out = p.generate_stream("s", [], [SPEC], lambda t: None)
    assert out.stop_reason == "tool_use" and out.tool_calls[0].name == "get_datetime"


def test_stream_busy_falls_back_to_generate():
    p = GeminiProvider(model="m", retry_delay=0,
                       client=NS(models=StreamModels([], fallback=resp(types.Part.from_text(text="ok")), error=Busy(503))))
    seen = []
    assert p.generate_stream("s", [], [], seen.append).text == "ok"
    assert seen == ["ok"]


class MidStreamFail(StreamModels):
    def generate_content_stream(self, model, contents, config):
        yield resp(types.Part.from_text(text="Paris is the "))
        raise Busy(503)


def test_stream_failure_midway_retries_and_speaks_only_the_rest():
    full = resp(types.Part.from_text(text="Paris is the capital of France."))
    p = GeminiProvider(model="m", retry_delay=0, client=NS(models=MidStreamFail([], fallback=full)))
    seen = []
    out = p.generate_stream("s", [], [], seen.append)
    assert out.text == "Paris is the capital of France."
    assert "".join(seen) == "Paris is the capital of France."


def test_unspoken_part_when_retry_differs():
    from jarvis.providers.llm_gemini import _unspoken_part

    assert _unspoken_part("Hello there.", "") == "Hello there."
    assert _unspoken_part("Hello there.", "Hello ") == "there."
    assert _unspoken_part("Hi. Different.", "Hello ").endswith("Hi. Different.")
