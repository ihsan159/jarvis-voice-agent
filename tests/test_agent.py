from jarvis.agent.loop import DECLINED, Agent
from jarvis.providers.base import LLMResponse
from jarvis.tools.base import Tool, ToolRegistry, schema
from tests.conftest import FakeLLM, reply, tool_call


def make_registry(calls: list):
    def safe(x: str) -> str:
        calls.append(("safe", x))
        return f"safe:{x}"

    def risky(x: str) -> str:
        calls.append(("risky", x))
        return f"risky:{x}"

    def broken() -> str:
        raise RuntimeError("boom")

    return ToolRegistry([
        Tool("safe", "safe tool", schema({"x": {"type": "string"}}), safe),
        Tool("risky", "needs confirmation", schema({"x": {"type": "string"}}), risky,
             requires_confirmation=True, describe=lambda a: f"do risky {a['x']}"),
        Tool("broken", "always fails", schema({}), broken),
    ])


def test_plain_reply():
    llm = FakeLLM([reply("Hello, sir.")])
    agent = Agent(llm, ToolRegistry())
    out = agent.chat("hi")
    assert out.text == "Hello, sir."
    assert agent.history == [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello, sir."}]


def test_empty_input_skips_llm():
    llm = FakeLLM()
    assert Agent(llm, ToolRegistry()).chat("   ").stop_reason == "empty"
    assert llm.calls == []


def test_tool_call_then_answer():
    calls = []
    llm = FakeLLM([tool_call("safe", {"x": "a"}), reply("done")])
    agent = Agent(llm, make_registry(calls))
    out = agent.chat("go")
    assert out.text == "done"
    assert calls == [("safe", "a")]
    assert out.tool_events[0].output == "safe:a"
    # history: user, assistant(tool_use), user(tool_result), assistant
    assert agent.history[2]["content"][0]["content"] == "safe:a"
    assert len(llm.calls) == 2


def test_confirmation_declined_does_not_run():
    calls, asked = [], []
    llm = FakeLLM([tool_call("risky", {"x": "rm"}), reply("Understood.")])
    agent = Agent(llm, make_registry(calls), confirm=lambda s: asked.append(s) or False)
    out = agent.chat("do it")
    assert calls == []
    assert asked == ["do risky rm"]
    assert out.tool_events[0].confirmed is False
    result = agent.history[2]["content"][0]
    assert result["content"] == DECLINED and result["is_error"] is True


def test_confirmation_accepted_runs():
    calls = []
    llm = FakeLLM([tool_call("risky", {"x": "ok"}), reply("Done.")])
    out = Agent(llm, make_registry(calls), confirm=lambda s: True).chat("do it")
    assert calls == [("risky", "ok")]
    assert out.tool_events[0].confirmed is True


def test_default_confirm_denies():
    calls = []
    llm = FakeLLM([tool_call("risky", {"x": "ok"}), reply("ok")])
    Agent(llm, make_registry(calls)).chat("do it")
    assert calls == []


def test_tool_error_and_unknown_tool_reported_to_model():
    llm = FakeLLM([tool_call("broken", {}), tool_call("nope", {}, call_id="t2"), reply("sorry")])
    agent = Agent(llm, make_registry([]))
    out = agent.chat("x")
    assert out.text == "sorry"
    assert [e.is_error for e in out.tool_events] == [True, True]
    assert "boom" in out.tool_events[0].output


def test_pause_turn_resumes():
    llm = FakeLLM([reply("", stop_reason="pause_turn"), reply("Search says 42.")])
    agent = Agent(llm, ToolRegistry())
    assert agent.chat("search").text == "Search says 42."
    assert len(llm.calls) == 2


def test_refusal_keeps_history_valid():
    refusal = LLMResponse(text="I can't help.", stop_reason="refusal", native_message=None)
    llm = FakeLLM([refusal])
    agent = Agent(llm, ToolRegistry())
    out = agent.chat("bad")
    assert out.stop_reason == "refusal"
    assert agent.history[-1] == {"role": "assistant", "content": "I can't help."}


def test_max_steps_guard():
    llm = FakeLLM([tool_call("safe", {"x": str(i)}, call_id=f"t{i}") for i in range(5)])
    agent = Agent(llm, make_registry([]), max_steps=3)
    out = agent.chat("loop")
    assert out.stop_reason == "max_steps"
    assert len(llm.calls) == 3
    assert agent.history[-1]["role"] == "assistant"


def test_memory_preamble_and_persistence(memory):
    memory.add_fact("User's name is Jafry")
    old = memory.new_conversation()
    memory.add_message(old, "user", "my favourite colour is red")
    llm = FakeLLM([reply("Hi Jafry."), reply("Red.")])
    agent = Agent(llm, ToolRegistry(), memory=memory)
    agent.chat("hello")
    first = llm.calls[0]["messages"][0]["content"]
    assert "<memory>" in first and "Jafry" in first and "favourite colour" in first
    agent.chat("what colour?")
    assert "<memory>" not in llm.calls[1]["messages"][-1]["content"]
    saved = memory.recent_messages(10)
    assert [m["content"] for m in saved[-4:]] == ["hello", "Hi Jafry.", "what colour?", "Red."]
