import threading
import time

import numpy as np

from jarvis.agent.loop import Agent
from jarvis.audio.vad import EnergyVAD, UtteranceSegmenter, rms
from jarvis.providers.base import SpeechAudio, STTProvider, TTSProvider
from jarvis.tools.base import ToolRegistry
from jarvis.voice.session import VoiceOptions, VoiceSession
from jarvis.voice.speaker import SentenceSpeaker, clean_for_speech, split_sentences
from jarvis.voice.wake import FrameWakeDetector, strip_wake_word
from tests.conftest import FakeLLM, reply

FRAME = 480  # 30 ms at 16 kHz


def silence(ms):
    return [np.random.default_rng(0).normal(0, 0.001, FRAME).astype(np.float32) for _ in range(ms // 30)]


def speech(ms, amp=0.2):
    t = np.arange(FRAME) / 16000
    return [(amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32) for _ in range(ms // 30)]


# ---------------------------------------------------------------- VAD
def test_rms_handles_int16_and_float():
    assert abs(rms(np.full(100, 0.5, dtype=np.float32)) - 0.5) < 1e-6
    assert abs(rms(np.full(100, 16384, dtype=np.int16)) - 0.5) < 1e-3
    assert rms(np.zeros(0)) == 0.0


def test_segmenter_finds_one_utterance():
    seg = UtteranceSegmenter(EnergyVAD(), silence_ms=300)
    out = [seg.feed(f) for f in silence(600) + speech(900) + silence(600)]
    found = [o for o in out if o is not None]
    assert len(found) == 1
    # ~900 ms speech + preroll + trailing silence
    assert 0.9 * 16000 < found[0].size < 1.7 * 16000


def test_segmenter_ignores_short_clicks_and_caps_length():
    seg = UtteranceSegmenter(EnergyVAD(), silence_ms=300, max_ms=1500)
    assert all(seg.feed(f) is None for f in silence(300) + speech(60) + silence(600))
    out = [seg.feed(f) for f in speech(3000)]
    assert any(o is not None for o in out)


def test_noise_floor_adapts_to_loud_room():
    vad = EnergyVAD(factor=3.0, min_rms=0.001)
    noisy = [np.random.default_rng(1).normal(0, 0.02, FRAME).astype(np.float32) for _ in range(200)]
    flags = [vad.is_speech(f) for f in noisy]
    assert not any(flags[-50:])  # steady noise stops counting as speech


# ---------------------------------------------------------------- wake word
def test_strip_wake_word():
    assert strip_wake_word("Hey Jarvis, what time is it?") == "what time is it"
    assert strip_wake_word("Jarvis.") == ""
    assert strip_wake_word("what's the weather, jarvis?") == "what's the weather"
    assert strip_wake_word("okay Jervis open notepad") == "open notepad"
    assert strip_wake_word("what time is it") is None
    assert strip_wake_word("hey friday", "friday") == ""


# ---------------------------------------------------------------- speaker
def test_split_sentences_keeps_partial():
    done, rest = split_sentences("Hello sir. It is 3.5 degrees outside! And then")
    assert done == ["Hello sir.", "It is 3.5 degrees outside!"]
    assert rest == "And then"


def test_clean_for_speech():
    assert clean_for_speech("**Bold** see https://x.com/a now") == "Bold see the link now"


class RecTTS(TTSProvider):
    def __init__(self):
        self.texts = []

    def synthesize(self, text):
        self.texts.append(text)
        return SpeechAudio(np.zeros(10, dtype=np.int16), 16000)


def test_speaker_streams_sentences_in_order():
    tts, played = RecTTS(), []
    sp = SentenceSpeaker(tts, play=played.append, min_chars=1)
    for chunk in ["Good even", "ing, sir. The time ", "is nine. Anything", " else?"]:
        sp.feed(chunk)
    assert sp.wait(1)  # first two sentences already spoken before the reply ended
    assert tts.texts == ["Good evening, sir.", "The time is nine."]
    sp.flush()
    assert sp.wait(1)
    assert tts.texts[-1] == "Anything else?" and len(played) == 3


def test_speaker_merges_short_sentences():
    tts = RecTTS()
    sp = SentenceSpeaker(tts, play=lambda a: None, min_chars=20)
    sp.say("Right. Done. That is all for today.")
    sp.wait(1)
    assert tts.texts == ["Right. Done. That is all for today."]


def test_speaker_stop_drops_queue():
    gate = threading.Event()
    tts = RecTTS()
    stopped = []

    def slow_play(_):
        gate.wait(1)

    sp = SentenceSpeaker(tts, play=slow_play, stop_playback=lambda: stopped.append(1), min_chars=1)
    sp.feed("One. Two. Three. Four. ")
    time.sleep(0.05)
    sp.stop()
    gate.set()
    assert sp.wait(1)
    assert stopped and len(tts.texts) <= 2 and sp.interrupted
    sp.feed("Ignored after stop. ")
    sp.begin_reply()
    sp.say("Back again.")
    sp.wait(1)
    assert tts.texts[-1] == "Back again."


# ---------------------------------------------------------------- session
class FakeMic:
    """Replays frames; a None entry means 'no audio for a moment'. When the script
    runs out it stops the session so loops can't hang."""

    def __init__(self, frames, session=None):
        self.frames = list(frames)
        self.cleared = 0
        self.session = session

    def read(self, timeout=0.5):
        if self.frames:
            f = self.frames.pop(0)
            if f is None:
                time.sleep(0.05)
            return f
        if self.session is not None:
            self.session.running = False
        time.sleep(0.01)
        return None

    def clear(self):
        self.cleared += 1


class ScriptSTT(STTProvider):
    def __init__(self, texts):
        self.texts = list(texts)

    def transcribe(self, audio, sample_rate):
        return self.texts.pop(0) if self.texts else ""


class OnceWake(FrameWakeDetector):
    def __init__(self, after):
        self.n, self.after = 0, after

    def process(self, frame):
        self.n += 1
        return self.n == self.after

    def reset(self):
        self.n = 0


def session(stt_texts, frames, mode="wake", wake=None, llm=None, **opts):
    tts = RecTTS()
    sp = SentenceSpeaker(tts, play=lambda a: None, min_chars=1)
    llm = llm or FakeLLM([reply("It is noon."), reply("You're welcome.")])
    s = VoiceSession(Agent(llm, ToolRegistry()), ScriptSTT(stt_texts), sp, mic=FakeMic(frames),
                     options=VoiceOptions(mode=mode, silence_ms=300, followup_s=0.2, command_timeout_s=0.2, **opts),
                     wake_detector=wake, output=lambda *_: None)
    s.mic.session = s
    return s, tts, llm


UTTER = silence(300) + speech(600) + silence(600)


def test_keyword_wake_with_command_in_same_breath():
    s, tts, llm = session(["Jarvis, what time is it?"], UTTER)
    assert s.next_command() == "what time is it"


def test_keyword_wake_ignores_other_speech():
    s, _, _ = session(["just chatting with a friend"], UTTER)
    assert s.next_command() == ""


def test_keyword_wake_alone_asks_yes_then_listens():
    s, tts, _ = session(["Hey Jarvis.", "open notepad"], UTTER + UTTER)
    assert s.next_command() == "open notepad"
    assert "Yes?" in tts.texts


def test_frame_wake_word_then_command():
    s, tts, _ = session(["what time is it"], silence(90) + silence(900) + UTTER, wake=OnceWake(after=2))
    assert s.next_command() == "what time is it"
    assert "Yes?" in tts.texts


def test_respond_streams_speech_and_enables_followup():
    s, tts, llm = session([], [])
    s.respond("what time is it")
    s.speaker.wait(1)
    assert tts.texts == ["It is noon."]
    assert s.in_followup is True
    # follow-up needs no wake word
    s.stt = ScriptSTT(["thanks"])
    s.mic = FakeMic(UTTER, s)
    assert s.next_command() == "thanks"


def test_followup_timeout_falls_back_to_wake_word():
    s, _, _ = session(["not a command"], [None] * 8 + UTTER)
    s.in_followup = True
    assert s.next_command() == ""  # follow-up window passed; then speech without wake word
    assert s.in_followup is False


def test_vad_mode_every_utterance_is_a_command():
    s, _, _ = session(["what's the weather"], UTTER, mode="vad")
    assert s.next_command() == "what's the weather"


def test_run_exits_on_goodbye():
    s, tts, _ = session(["Jarvis, what time is it?", "goodbye"], UTTER + UTTER, mode="wake")
    s.opt.mode = "vad"  # simplest: every utterance is a command
    s.stt = ScriptSTT(["what time is it", "goodbye"])
    s.run(greeting=None)
    s.speaker.wait(1)
    assert tts.texts == ["It is noon.", "Goodbye."]


def test_llm_error_is_spoken_not_raised():
    class Boom(FakeLLM):
        def generate(self, *a, **k):
            raise RuntimeError("503 busy")

    s, tts, _ = session([], [], llm=Boom())
    s.respond("hi")
    s.speaker.wait(1)
    assert any("problem" in t for t in tts.texts)


def test_barge_in_stops_speaking():
    gate = threading.Event()
    tts = RecTTS()
    sp = SentenceSpeaker(tts, play=lambda a: gate.wait(2), stop_playback=gate.set, min_chars=1)
    long_reply = reply("Sentence one. Sentence two. Sentence three. Sentence four.")
    mic = FakeMic([None] * 2 + speech(600, amp=0.3))
    s = VoiceSession(Agent(FakeLLM([long_reply]), ToolRegistry()), ScriptSTT([]), sp, mic=mic,
                     options=VoiceOptions(mode="vad", barge_in=True, barge_in_ms=150), output=lambda *_: None)
    s.respond("tell me a story")
    assert sp.interrupted
    assert len(tts.texts) < 4


def test_frame_wake_word_and_command_in_one_breath():
    # "Hey Jarvis, what is the capital of France?" with no pause after the wake word
    s, tts, _ = session(["Jarvis, what is the capital of France?"], silence(60) + speech(900) + silence(900),
                        wake=OnceWake(after=2))
    assert s.next_command() == "what is the capital of France"
    assert "Yes?" not in tts.texts


# ---------------------------------------------------------------- spoken confirmation
def test_parse_yes_no():
    from jarvis.voice.session import parse_yes_no

    assert parse_yes_no("Yes, please.") is True
    assert parse_yes_no("yeah go ahead") is True
    assert parse_yes_no("No.") is False
    assert parse_yes_no("don't do that") is False
    assert parse_yes_no("yes... no wait") is False  # hesitation never counts as permission
    assert parse_yes_no("what's the weather") is None
    assert parse_yes_no("") is None


def test_voice_confirm_yes_runs_tool():
    from jarvis.tools.base import Tool, schema
    from tests.conftest import tool_call

    launched = []
    tools = ToolRegistry([Tool("open_application", "open", schema({"name": {"type": "string"}}),
                               lambda name: launched.append(name) or "Launched.",
                               requires_confirmation=True, describe=lambda a: f"launch {a['name']}")])
    tts = RecTTS()
    sp = SentenceSpeaker(tts, play=lambda a: None, min_chars=1)
    agent = Agent(FakeLLM([tool_call("open_application", {"name": "notepad"}), reply("Notepad is open.")]), tools)
    s = VoiceSession(agent, ScriptSTT(["Yes please."]), sp, mic=FakeMic(UTTER),
                     options=VoiceOptions(mode="wake", silence_ms=300), output=lambda *_: None)
    s.mic.session = s
    agent.confirm = s.voice_confirm
    s.respond("open notepad")
    sp.wait(1)
    assert launched == ["notepad"]
    assert any("Shall I launch notepad" in t for t in tts.texts)
    assert tts.texts[-1] == "Notepad is open."


def test_voice_confirm_no_and_unclear():
    tts = RecTTS()
    sp = SentenceSpeaker(tts, play=lambda a: None, min_chars=1)
    s = VoiceSession(Agent(FakeLLM(), ToolRegistry()), ScriptSTT(["No thanks."]), sp, mic=FakeMic(UTTER),
                     options=VoiceOptions(mode="vad", silence_ms=300), output=lambda *_: None)
    s.mic.session = s
    assert s.voice_confirm("launch notepad") is False

    s.stt = ScriptSTT(["banana", "hmm"])
    s.mic = FakeMic(UTTER + UTTER, s)
    s.running = True
    assert s.voice_confirm("launch notepad") is False
    assert any("yes or a no" in t for t in tts.texts)


def test_always_on_goodbye_keeps_listening_until_shutdown():
    s, tts, _ = session(["what time is it", "goodbye", "shut down"], UTTER * 3, mode="vad", always_on=True)
    s.run(greeting=None)
    s.speaker.wait(1)
    assert any("Hey Jarvis when you need me" in t for t in tts.texts)
    assert tts.texts[-1].startswith("Shutting down") or "Goodbye" in tts.texts[-1]
