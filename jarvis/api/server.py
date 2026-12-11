"""FastAPI backend.

    uvicorn jarvis.api.server:app --reload

Computer-control tools are denied over the API (no way to confirm safely yet);
use the CLI for those. See docs/ARCHITECTURE.md, phase 3.
"""

from __future__ import annotations

import io
import threading
import uuid
import wave
from dataclasses import asdict

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

from jarvis.agent.loop import Agent, deny_all
from jarvis.app import build_tools
from jarvis.config import Settings
from jarvis.memory.store import MemoryStore
from jarvis.providers.base import LLMProvider, STTProvider, TTSProvider
from jarvis.providers.registry import create_llm, create_stt, create_tts


class ChatIn(BaseModel):
    text: str
    session_id: str | None = None


class FactIn(BaseModel):
    text: str


class SpeakIn(BaseModel):
    text: str


def wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(np.asarray(samples, dtype=np.int16).tobytes())
    return buf.getvalue()


def read_wav(data: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data), "rb") as w:
        rate, width, channels = w.getframerate(), w.getsampwidth(), w.getnchannels()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError("expected 16-bit PCM WAV")
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, rate


def create_app(
    settings: Settings | None = None,
    llm: LLMProvider | None = None,
    memory: MemoryStore | None = None,
    stt: STTProvider | None = None,
    tts: TTSProvider | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    memory = memory or MemoryStore(settings.db_path)
    state: dict = {"llm": llm, "stt": stt, "tts": tts}
    sessions: dict[str, Agent] = {}
    lock = threading.Lock()
    app = FastAPI(title="JARVIS API", version="0.1.0")

    def get(kind: str, factory):
        with lock:
            if state[kind] is None:
                state[kind] = factory(settings)
            return state[kind]

    def session(session_id: str | None) -> tuple[str, Agent]:
        with lock:
            sid = session_id or uuid.uuid4().hex
            if sid not in sessions:
                sessions[sid] = Agent(
                    llm=state["llm"] or create_llm(settings),
                    tools=build_tools(settings, memory),
                    memory=memory,
                    confirm=deny_all,
                    history_turns=settings.history_turns,
                )
                state["llm"] = sessions[sid].llm
            return sid, sessions[sid]

    @app.get("/health")
    def health():
        return {"status": "ok", "model": settings.llm_model}

    @app.post("/chat")
    def chat(body: ChatIn):
        sid, agent = session(body.session_id)
        try:
            reply = agent.chat(body.text)
        except Exception as exc:
            raise HTTPException(502, f"LLM error: {exc}") from exc
        return {
            "session_id": sid,
            "text": reply.text,
            "stop_reason": reply.stop_reason,
            "tool_events": [asdict(e) for e in reply.tool_events],
        }

    @app.get("/memory/facts")
    def facts():
        return [asdict(f) for f in memory.list_facts()]

    @app.post("/memory/facts")
    def add_fact(body: FactIn):
        try:
            return {"id": memory.add_fact(body.text)}
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.delete("/memory/facts/{fact_id}")
    def delete_fact(fact_id: int):
        if not memory.delete_fact(fact_id):
            raise HTTPException(404, "fact not found")
        return {"deleted": fact_id}

    @app.post("/transcribe")
    async def transcribe(file: UploadFile = File(...)):
        try:
            audio, rate = read_wav(await file.read())
        except Exception as exc:
            raise HTTPException(400, f"invalid WAV: {exc}") from exc
        return {"text": get("stt", create_stt).transcribe(audio, rate)}

    @app.post("/speak")
    def speak(body: SpeakIn):
        out = get("tts", create_tts).synthesize(body.text)
        return Response(wav_bytes(out.samples, out.sample_rate), media_type="audio/wav")

    return app


def __getattr__(name: str):  # lazy `app` so importing this module has no side effects
    if name == "app":
        return create_app()
    raise AttributeError(name)
