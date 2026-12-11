from types import SimpleNamespace as NS

from jarvis.providers.base import ToolResult, ToolSpec
from jarvis.providers.llm_claude import FALLBACK_BETA, REFUSAL_TEXT, ClaudeProvider


class FakeMessages:
    def __init__(self, response):
        self.response, self.kwargs = response, None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def make(response=None, **kw):
    msgs = FakeMessages(response)
    client = NS(beta=NS(messages=msgs))
    return ClaudeProvider(client=client, **kw), msgs


SPEC = ToolSpec("get_datetime", "time", {"type": "object", "properties": {}})


def test_build_request_defaults():
    p, _ = make(model="claude-opus-5-5", effort="low")
    req = p.build_request("sys", [{"role": "user", "content": "hi"}], [SPEC])
    assert req["model"] == "claude-opus-5-5"
    assert req["output_config"] == {"effort": "low"}
    assert req["betas"] == [FALLBACK_BETA] and req["fallbacks"] == "default"
    assert req["system"][0]["cache_control"] == {"type": "ephemeral"}
    names = [t["name"] for t in req["tools"]]
    assert names == ["get_datetime", "web_search"]
    assert "thinking" not in req and "tool_choice" not in req


def test_build_request_toggles():
    p, _ = make(fallbacks=False, web_search=False)
    req = p.build_request("sys", [], [])
    assert "betas" not in req and "fallbacks" not in req and "tools" not in req


def test_generate_parses_text_and_tools():
    content = [
        NS(type="thinking", thinking=""),
        NS(type="text", text="Checking. "),
        NS(type="tool_use", id="tu_1", name="get_datetime", input={}),
    ]
    p, msgs = make(NS(content=content, stop_reason="tool_use"))
    out = p.generate("sys", [{"role": "user", "content": "time?"}], [SPEC])
    assert out.text == "Checking."
    assert out.tool_calls[0].id == "tu_1"
    assert out.native_message == {"role": "assistant", "content": content}
    assert msgs.kwargs["messages"][0]["content"] == "time?"


def test_refusal():
    p, _ = make(NS(content=[], stop_reason="refusal"))
    out = p.generate("sys", [], [])
    assert out.stop_reason == "refusal" and out.text == REFUSAL_TEXT and out.native_message is None


def test_tool_results_message():
    p, _ = make()
    msg = p.tool_results_message([ToolResult("a", "ok"), ToolResult("b", "bad", is_error=True)])
    assert msg["role"] == "user"
    assert msg["content"][0] == {"type": "tool_result", "tool_use_id": "a", "content": "ok"}
    assert msg["content"][1]["is_error"] is True
