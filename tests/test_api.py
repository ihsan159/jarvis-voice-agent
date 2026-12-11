import numpy as np
from fastapi.testclient import TestClient

from jarvis.api.server import create_app, read_wav, wav_bytes
from jarvis.config import Settings
from jarvis.providers.base import SpeechAudio, STTProvider, TTSProvider
from tests.conftest import FakeLLM, reply, tool_call


class FakeTTS(TTSProvider):
    def synthesize(self, text):
        return SpeechAudio(np.zeros(1600, dtype=np.int16), 16000)


class FakeSTT(STTProvider):
    def transcribe(self, audio, sample_rate):
        return f"{len(audio)}@{sample_rate}"


def client(memory, llm, tmp_path):
    s = Settings(docs_dir=tmp_path, app_allowlist={"notepad": "notepad.exe"})
    return TestClient(create_app(s, llm=llm, memory=memory, stt=FakeSTT(), tts=FakeTTS()))


def test_chat_session_flow(memory, tmp_path):
    llm = FakeLLM([reply("Hello."), reply("Again.")])
    c = client(memory, llm, tmp_path)
    r = c.post("/chat", json={"text": "hi"}).json()
    assert r["text"] == "Hello."
    r2 = c.post("/chat", json={"text": "again", "session_id": r["session_id"]}).json()
    assert r2["session_id"] == r["session_id"]
    assert len(llm.calls[1]["messages"]) == 3


def test_computer_tools_denied_over_api(memory, tmp_path):
    llm = FakeLLM([tool_call("open_application", {"name": "notepad"}), reply("Declined.")])
    r = client(memory, llm, tmp_path).post("/chat", json={"text": "open notepad"}).json()
    ev = r["tool_events"][0]
    assert ev["confirmed"] is False and ev["is_error"] is True


def test_memory_endpoints(memory, tmp_path):
    c = client(memory, FakeLLM(), tmp_path)
    fid = c.post("/memory/facts", json={"text": "likes tea"}).json()["id"]
    assert c.get("/memory/facts").json()[0]["text"] == "likes tea"
    assert c.post("/memory/facts", json={"text": " "}).status_code == 400
    assert c.delete(f"/memory/facts/{fid}").status_code == 200
    assert c.delete(f"/memory/facts/{fid}").status_code == 404


def test_speak_and_transcribe(memory, tmp_path):
    c = client(memory, FakeLLM(), tmp_path)
    wav = c.post("/speak", json={"text": "hi"})
    assert wav.headers["content-type"] == "audio/wav"
    r = c.post("/transcribe", files={"file": ("a.wav", wav.content, "audio/wav")})
    assert r.json()["text"] == "1600@16000"
    assert c.post("/transcribe", files={"file": ("a.wav", b"junk", "audio/wav")}).status_code == 400


def test_wav_roundtrip():
    samples = (np.sin(np.linspace(0, 20, 800)) * 10000).astype(np.int16)
    audio, rate = read_wav(wav_bytes(samples, 22050))
    assert rate == 22050 and audio.shape == (800,) and audio.dtype == np.float32
