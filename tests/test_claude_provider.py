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


class FakeStream:
    def __init__(self, events, final):
        self.events, self.final = events, final

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        return iter(self.events)

    def get_final_message(self):
        return self.final


def test_generate_stream_emits_text_deltas():
    events = [
        NS(type="content_block_start"),
        NS(type="content_block_delta", delta=NS(type="thinking_delta", thinking="")),
        NS(type="content_block_delta", delta=NS(type="text_delta", text="Good ")),
        NS(type="content_block_delta", delta=NS(type="text_delta", text="evening.")),
    ]
    final = NS(content=[NS(type="text", text="Good evening.")], stop_reason="end_turn")
    captured = {}

    def stream(**kw):
        captured.update(kw)
        return FakeStream(events, final)

    p = ClaudeProvider(client=NS(beta=NS(messages=NS(stream=stream))))
    chunks = []
    out = p.generate_stream("sys", [{"role": "user", "content": "hi"}], [], chunks.append)
    assert chunks == ["Good ", "evening."]
    assert out.text == "Good evening." and captured["fallbacks"] == "default"


def test_agent_streaming_with_default_provider_stream():
    from jarvis.agent.loop import Agent
    from jarvis.tools.base import ToolRegistry
    from tests.conftest import FakeLLM, reply

    chunks = []
    out = Agent(FakeLLM([reply("Hello there.")]), ToolRegistry()).chat("hi", on_text=chunks.append)
    assert out.text == "Hello there."
    assert "".join(chunks).strip() == "Hello there."
